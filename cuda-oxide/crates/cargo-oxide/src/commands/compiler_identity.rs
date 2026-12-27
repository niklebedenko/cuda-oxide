/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Resolve the compiler and tool selection once for all device owners.
use super::fingerprint::{
    backend_artifact_digest, finish_codegen_fingerprint, update_codegen_fingerprint_hash,
};
use reserved_oxide_symbols::{
    BACKEND_PATH_ENV, BACKEND_PROVENANCE_ENV, COMPILER_COMPONENTS_ENV, COMPILER_PROVENANCE_ENV,
    DEVICE_ARTIFACT_CACHE_DIR_ENV, LLVM_LINK_DISABLED_ENV, LLVM_TOOLCHAIN_COMPONENTS_ENV,
    LLVM_TOOLCHAIN_PROVENANCE_ENV,
};
use sha2::Digest as _;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

pub(super) fn configure(
    cmd: &mut Command,
    backend: &Path,
    digest: &str,
    fingerprint: &str,
) -> Result<Option<(String, String)>, String> {
    for name in [
        BACKEND_PATH_ENV,
        BACKEND_PROVENANCE_ENV,
        COMPILER_COMPONENTS_ENV,
        COMPILER_PROVENANCE_ENV,
        LLVM_TOOLCHAIN_COMPONENTS_ENV,
        LLVM_TOOLCHAIN_PROVENANCE_ENV,
        LLVM_LINK_DISABLED_ENV,
    ] {
        cmd.env_remove(name);
    }
    if backend == Path::new("llvm")
        || !cmd
            .get_envs()
            .find(|(k, _)| *k == DEVICE_ARTIFACT_CACHE_DIR_ENV)
            .map_or_else(
                || std::env::var_os(DEVICE_ARTIFACT_CACHE_DIR_ENV).is_some(),
                |(_, v)| v.is_some(),
            )
    {
        return Ok(None);
    }
    let context = effective_command_process_context(cmd)?;
    let compiler = active_compiler_provenance(&context)?;
    let llvm = resolved_llvm_toolchain_provenance(&context)?;
    let path = backend
        .canonicalize()
        .map_err(|e| format!("cannot resolve backend {}: {e}", backend.display()))?;
    cmd.env(BACKEND_PATH_ENV, path)
        .env(BACKEND_PROVENANCE_ENV, digest)
        .env(COMPILER_COMPONENTS_ENV, compiler.component_manifest()?)
        .env(COMPILER_PROVENANCE_ENV, &compiler.digest)
        .env(
            LLVM_TOOLCHAIN_COMPONENTS_ENV,
            llvm.provenance.component_manifest()?,
        )
        .env(LLVM_TOOLCHAIN_PROVENANCE_ENV, &llvm.provenance.digest)
        .env("CUDA_OXIDE_LLC", &llvm.selection.llc_path);
    if let Some(opt) = &llvm.selection.opt {
        cmd.env("CUDA_OXIDE_OPT", &opt.path)
            .env_remove("CUDA_OXIDE_NO_OPT");
    } else {
        cmd.env_remove("CUDA_OXIDE_OPT")
            .env("CUDA_OXIDE_NO_OPT", "1");
    }
    if let Some(link) = &llvm.selection.llvm_link {
        cmd.env("CUDA_OXIDE_LLVM_LINK", &link.path);
    } else {
        cmd.env_remove("CUDA_OXIDE_LLVM_LINK")
            .env(LLVM_LINK_DISABLED_ENV, "1");
    }
    Ok(Some((
        compiler.digest,
        fingerprint_with_llvm_toolchain(fingerprint, &llvm.provenance.digest),
    )))
}

/// Content identity of the compiler implementation which will load the
/// backend. `rustc -vV` names the release, commit, host, and LLVM version; the
/// binary digests additionally cover local/rebuilt compilers which retain the
/// same version text.
#[derive(Debug)]
struct CompilerProvenance {
    digest: String,
    components: Vec<CompilerComponent>,
}

#[derive(Debug)]
struct CompilerComponent {
    label: String,
    digest: String,
    path: PathBuf,
}

#[derive(Debug)]
struct ResolvedLlvmToolchainProvenance {
    selection: cuda_artifact_finalizer::LlvmToolchain,
    provenance: CompilerProvenance,
}

impl CompilerProvenance {
    fn component_manifest(&self) -> Result<String, String> {
        let mut manifest = String::new();
        for component in &self.components {
            let path = component.path.to_str().ok_or_else(|| {
                format!(
                    "compiler component path {} is not valid Unicode",
                    component.path.display()
                )
            })?;
            if component.label.chars().any(char::is_control) || path.chars().any(char::is_control) {
                return Err("compiler component manifest contains a control character".to_string());
            }
            use std::fmt::Write as _;
            writeln!(
                &mut manifest,
                "{}\t{}\t{}",
                component.label, component.digest, path
            )
            .expect("writing to String cannot fail");
        }
        Ok(manifest)
    }
}

fn active_compiler_provenance(
    process_context: &cuda_artifact_finalizer::ToolchainProcessContext,
) -> Result<CompilerProvenance, String> {
    let rustc_program = process_context
        .var_os("RUSTC")
        .unwrap_or_else(|| std::ffi::OsStr::new("rustc"));
    let verbose_version = rustc_output(process_context, rustc_program, &["-vV"], "version")?;
    let sysroot_output = rustc_output(
        process_context,
        rustc_program,
        &["--print", "sysroot"],
        "sysroot",
    )?;
    let sysroot = std::str::from_utf8(&sysroot_output)
        .map_err(|_| "active rustc returned a non-UTF-8 sysroot".to_string())?;
    let sysroot = PathBuf::from(sysroot.trim());

    let mut artifacts = Vec::<(String, PathBuf)>::new();
    artifacts.push(("rustc".to_string(), sysroot.join("bin/rustc")));
    if let Some(launcher) = process_context.resolve_executable(rustc_program) {
        artifacts.push(("rustc-launcher".to_string(), launcher));
    }
    for (variable, label) in [
        ("RUSTC_WRAPPER", "rustc-wrapper"),
        ("RUSTC_WORKSPACE_WRAPPER", "rustc-workspace-wrapper"),
    ] {
        if let Some(wrapper) = process_context
            .var_os(variable)
            .filter(|value| !value.is_empty())
        {
            let wrapper = process_context.resolve_executable(wrapper).ok_or_else(|| {
                format!(
                    "could not resolve {variable}={} for compiler fingerprinting",
                    Path::new(&wrapper).display()
                )
            })?;
            artifacts.push((label.to_string(), wrapper));
        }
    }

    let compiler_lib = sysroot.join("lib");
    let mut driver_count = 0;
    let mut llvm_count = 0;
    let entries = std::fs::read_dir(&compiler_lib).map_err(|error| {
        format!(
            "could not inspect compiler libraries in {}: {error}",
            compiler_lib.display()
        )
    })?;
    for entry in entries {
        let entry = entry.map_err(|error| {
            format!(
                "could not inspect compiler library in {}: {error}",
                compiler_lib.display()
            )
        })?;
        let name = entry.file_name();
        let name_bytes = name.as_encoded_bytes();
        let category = if name_bytes.starts_with(b"librustc_driver") {
            driver_count += 1;
            "rustc-driver"
        } else if name_bytes.starts_with(b"libLLVM") {
            llvm_count += 1;
            "llvm"
        } else {
            continue;
        };
        artifacts.push((
            format!("{category}:{}", name.to_string_lossy()),
            entry.path(),
        ));
    }
    if driver_count == 0 || llvm_count == 0 {
        return Err(format!(
            "active compiler sysroot {} does not expose both rustc-driver and LLVM artifacts",
            sysroot.display()
        ));
    }

    compiler_provenance_from_files(&verbose_version, &mut artifacts)
}

fn resolved_llvm_toolchain_provenance(
    process_context: &cuda_artifact_finalizer::ToolchainProcessContext,
) -> Result<ResolvedLlvmToolchainProvenance, String> {
    let options = cuda_artifact_finalizer::LlvmToolchainOptions {
        no_opt: process_context.var_os("CUDA_OXIDE_NO_OPT").is_some(),
        llc_override: process_context.var_os("CUDA_OXIDE_LLC").map(PathBuf::from),
        opt_override: process_context.var_os("CUDA_OXIDE_OPT").map(PathBuf::from),
        llvm_link_override: process_context
            .var_os("CUDA_OXIDE_LLVM_LINK")
            .map(PathBuf::from),
        llvm_link_disabled: false,
    };
    let selection =
        cuda_artifact_finalizer::LlvmToolchain::resolve_with_context(&options, process_context)
            .ok_or_else(|| {
                "device artifact caching requires a runnable LLVM `llc` toolchain".to_string()
            })?;
    let mut components = vec![("llc".to_string(), PathBuf::from(&selection.llc_path))];
    if let Some(opt) = &selection.opt {
        components.push(("opt".to_string(), PathBuf::from(&opt.path)));
    }
    if let Some(llvm_link) = &selection.llvm_link {
        components.push(("llvm-link".to_string(), PathBuf::from(&llvm_link.path)));
    }
    let mut provenance =
        compiler_provenance_from_files(b"cuda-oxide-selected-llvm-toolchain-v1", &mut components)?;
    let component_manifest = provenance.component_manifest()?;
    let mut identity = sha2::Sha256::new();
    update_codegen_fingerprint_hash(
        &mut identity,
        b"cuda-oxide-selected-llvm-toolchain-paths-v1",
    );
    update_codegen_fingerprint_hash(&mut identity, provenance.digest.as_bytes());
    update_codegen_fingerprint_hash(&mut identity, component_manifest.as_bytes());
    provenance.digest = finish_codegen_fingerprint(identity);
    Ok(ResolvedLlvmToolchainProvenance {
        selection,
        provenance,
    })
}

fn fingerprint_with_llvm_toolchain(base: &str, provenance: &str) -> String {
    let mut hash = sha2::Sha256::new();
    for bytes in [
        b"cuda-oxide-codegen-with-llvm-toolchain-v1".as_slice(),
        base.as_bytes(),
        provenance.as_bytes(),
    ] {
        update_codegen_fingerprint_hash(&mut hash, bytes);
    }
    finish_codegen_fingerprint(hash)
}

fn effective_command_process_context(
    command: &Command,
) -> Result<cuda_artifact_finalizer::ToolchainProcessContext, String> {
    let mut environment = std::env::vars_os().collect::<BTreeMap<_, _>>();
    for (key, value) in command.get_envs() {
        if let Some(value) = value {
            environment.insert(key.to_os_string(), value.to_os_string());
        } else {
            environment.remove(key);
        }
    }
    let ambient_dir = std::env::current_dir()
        .map_err(|error| format!("could not resolve the current directory: {error}"))?;
    let configured_dir = command
        .get_current_dir()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| ambient_dir.clone());
    let configured_dir = if configured_dir.is_absolute() {
        configured_dir
    } else {
        ambient_dir.join(configured_dir)
    };
    let current_dir = configured_dir.canonicalize().map_err(|error| {
        format!(
            "could not resolve child working directory {}: {error}",
            configured_dir.display()
        )
    })?;
    Ok(cuda_artifact_finalizer::ToolchainProcessContext::new(
        current_dir,
        environment,
    ))
}

fn rustc_output(
    process_context: &cuda_artifact_finalizer::ToolchainProcessContext,
    program: &std::ffi::OsStr,
    arguments: &[&str],
    description: &str,
) -> Result<Vec<u8>, String> {
    let output = process_context
        .output(program, arguments)
        .ok_or_else(|| format!("could not query rustc {description}"))?;
    if !output.status.success() {
        return Err(format!(
            "rustc {description} query failed with {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    if output.stdout.is_empty() {
        return Err(format!("rustc {description} query returned no output"));
    }
    Ok(output.stdout)
}

fn compiler_provenance_from_files(
    verbose_version: &[u8],
    artifacts: &mut [(String, PathBuf)],
) -> Result<CompilerProvenance, String> {
    use sha2::{Digest, Sha256};

    artifacts.sort_by(|left, right| left.0.cmp(&right.0));
    let mut hasher = Sha256::new();
    update_codegen_fingerprint_hash(&mut hasher, b"cuda-oxide-compiler-provenance-v1");
    update_codegen_fingerprint_hash(&mut hasher, verbose_version);
    update_codegen_fingerprint_hash(&mut hasher, &(artifacts.len() as u64).to_le_bytes());
    let mut components = Vec::with_capacity(artifacts.len());
    for (label, path) in artifacts {
        update_codegen_fingerprint_hash(&mut hasher, label.as_bytes());
        let canonical = path.canonicalize().map_err(|error| {
            format!(
                "could not resolve compiler artifact {}: {error}",
                path.display()
            )
        })?;
        let digest = backend_artifact_digest(&canonical)?;
        update_codegen_fingerprint_hash(&mut hasher, digest.as_bytes());
        components.push(CompilerComponent {
            label: label.clone(),
            digest,
            path: canonical,
        });
    }
    Ok(CompilerProvenance {
        digest: finish_codegen_fingerprint(hasher),
        components,
    })
}

#[test]
fn compiler_provenance_tracks_same_path_rustc_and_llvm_rebuilds() {
    let root =
        std::env::temp_dir().join(format!("oxide-compiler-provenance-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let rustc_driver = root.join("librustc_driver.so");
    let llvm = root.join("libLLVM.so");
    std::fs::write(&rustc_driver, b"driver-a").unwrap();
    std::fs::write(&llvm, b"llvm-a").unwrap();
    let modified = std::fs::metadata(&rustc_driver)
        .unwrap()
        .modified()
        .unwrap();

    let fingerprint = |version: &[u8]| {
        compiler_provenance_from_files(
            version,
            &mut [
                ("rustc-driver".to_string(), rustc_driver.clone()),
                ("llvm".to_string(), llvm.clone()),
            ],
        )
        .unwrap()
        .digest
    };
    let base = fingerprint(b"rustc 1.0\nLLVM version: 1\n");

    std::fs::write(&rustc_driver, b"driver-b").unwrap();
    std::fs::File::options()
        .write(true)
        .open(&rustc_driver)
        .unwrap()
        .set_times(std::fs::FileTimes::new().set_modified(modified))
        .unwrap();
    let rebuilt_rustc = fingerprint(b"rustc 1.0\nLLVM version: 1\n");
    assert_ne!(base, rebuilt_rustc);

    std::fs::write(&llvm, b"llvm-b").unwrap();
    let rebuilt_llvm = fingerprint(b"rustc 1.0\nLLVM version: 1\n");
    assert_ne!(rebuilt_rustc, rebuilt_llvm);
    assert_ne!(rebuilt_llvm, fingerprint(b"rustc 1.1\nLLVM version: 2\n"));

    std::fs::remove_file(&llvm).unwrap();
    assert!(
        compiler_provenance_from_files(b"rustc 1.0\n", &mut [("llvm".to_string(), llvm)],).is_err(),
        "unreadable compiler components must fail closed"
    );
    std::fs::remove_dir_all(root).unwrap();
}
