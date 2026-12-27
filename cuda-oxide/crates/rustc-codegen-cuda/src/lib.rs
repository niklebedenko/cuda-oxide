/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! # rustc_codegen_cuda: Unified Host/Device Compilation Backend
//!
//! A custom rustc codegen backend that enables single-source CUDA compilation for Rust,
//! similar to NVIDIA's nvc++ compiler for C++. This backend intercepts rustc's code
//! generation phase to extract device code and compile it to PTX while delegating
//! host code compilation to the standard LLVM backend.
//!
//! ## Overview
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────────────────────────┐
//! │                              RUSTC COMPILATION                                  │
//! │                                                                                 │
//! │   Source Code (.rs)                                                             │
//! │         │                                                                       │
//! │         ▼                                                                       │
//! │   ┌───────────────────────────────────────────────────────────────────────┐     │
//! │   │                         RUSTC FRONTEND                                │     │
//! │   │                                                                       │     │
//! │   │   Parsing ──▶ HIR ──▶ Type Check ──▶ MIR Generation ──▶ MIR Passes    │     │
//! │   │                                                                       │     │
//! │   │   Outputs: Fully monomorphized, OPTIMIZED MIR                         │     │
//! │   │            (affected by -C opt-level, -Z mir-enable-passes)           │     │
//! │   └───────────────────────────────────────────────────────────────────────┘     │
//! │         │                                                                       │
//! │         │  MIR passes have ALREADY run by this point                            │
//! │         │  (including JumpThreading unless disabled)                            │
//! │         ▼                                                                       │
//! │   ┌───────────────────────────────────────────────────────────────────────┐     │
//! │   │                    rustc_codegen_cuda (THIS BACKEND)                  │     │
//! │   │                                                                       │     │
//! │   │   Entry: codegen_crate(TyCtxt) called by rustc                        │     │
//! │   │                                                                       │     │
//! │   │   ┌─────────────────────────────────────────────────────────────┐     │     │
//! │   │   │  1. KERNEL DETECTION                                        │     │     │
//! │   │   │     - Scan CGUs for functions in the reserved namespace     │     │     │
//! │   │   │       `cuda_oxide_kernel_<hash>_*` (set by #[kernel] macro) │     │     │
//! │   │   └─────────────────────────────────────────────────────────────┘     │     │
//! │   │                          │                                            │     │
//! │   │                          ▼                                            │     │
//! │   │   ┌─────────────────────────────────────────────────────────────┐     │     │
//! │   │   │  2. DEVICE FUNCTION COLLECTION (collector.rs)               │     │     │
//! │   │   │     - Start from kernel entry points                        │     │     │
//! │   │   │     - Walk MIR call graph transitively                      │     │     │
//! │   │   │     - Collect all reachable functions from:                 │     │     │
//! │   │   │       • Local crate                                         │     │     │
//! │   │   │       • cuda_device (intrinsics)                            │     │     │
//! │   │   │       • core (iterators, Option, etc.)                      │     │     │
//! │   │   │     - Filter out: fmt::*, panicking::*, intrinsic stubs     │     │     │
//! │   │   └─────────────────────────────────────────────────────────────┘     │     │
//! │   │                          │                                            │     │
//! │   │          ┌───────────────┴───────────────┐                            │     │
//! │   │          ▼                               ▼                            │     │
//! │   │   ┌─────────────────┐           ┌─────────────────────────┐           │     │
//! │   │   │  DEVICE PATH    │           │      HOST PATH          │           │     │
//! │   │   │                 │           │                         │           │     │
//! │   │   │  3. Bridge to   │           │  4. Delegate to         │           │     │
//! │   │   │     stable_mir  │           │     rustc_codegen_llvm  │           │     │
//! │   │   │                 │           │                         │           │     │
//! │   │   │  device_codegen │           │  Standard LLVM backend  │           │     │
//! │   │   │  .rs handles    │           │  handles all host code  │           │     │
//! │   │   └────────┬────────┘           └────────────┬────────────┘           │     │
//! │   │            │                                 │                        │     │
//! │   │            ▼                                 ▼                        │     │
//! │   │   ┌─────────────────┐           ┌─────────────────────────┐           │     │
//! │   │   │ cuda-oxide      │           │  Host Object Files      │           │     │
//! │   │   │ Pipeline:       │           │  (.o / .rlib)           │           │     │
//! │   │   │                 │           │                         │           │     │
//! │   │   │ dialect-mir     │           │  Standard x86_64 code   │           │     │
//! │   │   │     ▼ (mem2reg) │           │                         │           │     │
//! │   │   │ LLVM dialect    │           │                         │           │     │
//! │   │   │     ▼           │           │                         │           │     │
//! │   │   │ LLVM IR (.ll)   │           │                         │           │     │
//! │   │   │     ▼ (llc)     │           │                         │           │     │
//! │   │   │ PTX (.ptx)      │           │                         │           │     │
//! │   │   └─────────────────┘           └─────────────────────────┘           │     │
//! │   │                                                                       │     │
//! │   └───────────────────────────────────────────────────────────────────────┘     │
//! │                                                                                 │
//! └─────────────────────────────────────────────────────────────────────────────────┘
//! ```
//!
//! ## How MIR is Obtained
//!
//! When `codegen_crate()` is called, rustc has ALREADY:
//!
//! 1. **Parsed** the source code
//! 2. **Type checked** everything
//! 3. **Generated MIR** for all functions
//! 4. **Run MIR optimization passes** based on `-C opt-level` and `-Z mir-enable-passes`
//!
//! We receive a `TyCtxt` containing **optimized MIR**. The MIR we get depends entirely
//! on what flags were passed to rustc:
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────────────────────────┐
//! │                           MIR OPTIMIZATION PASSES                               │
//! │                                                                                 │
//! │   User runs:  rustc -C opt-level=3 -Z mir-enable-passes=-JumpThreading ...      │
//! │                         │                        │                              │
//! │                         ▼                        ▼                              │
//! │              ┌──────────────────┐    ┌──────────────────────────┐               │
//! │              │ Enable passes:   │    │ Disable passes:          │               │
//! │              │ - Inlining       │    │ - JumpThreading (MUST!)  │               │
//! │              │ - ConstProp      │    │                          │               │
//! │              │ - GVN            │    │                          │               │
//! │              │ - DeadCode       │    │                          │               │
//! │              │ - etc.           │    │                          │               │
//! │              └──────────────────┘    └──────────────────────────┘               │
//! │                                                                                 │
//! │   Result: We get MIR that has been through these passes                         │
//! │           This affects BOTH host and device code (same MIR for both)            │
//! │                                                                                 │
//! └─────────────────────────────────────────────────────────────────────────────────┘
//! ```
//!
//! ## Required Compiler Flags
//!
//! The following flags MUST be passed to rustc when using this backend:
//!
//! | Flag                                  | Purpose                | Why Required                                                                                               |
//! |---------------------------------------|------------------------|------------------------------------------------------------------------------------------------------------|
//! | `-Z mir-enable-passes=-JumpThreading` | Disable JumpThreading  | **CRITICAL**: JumpThreading duplicates barrier calls into branches, breaking GPU synchronization semantics |
//! | `-Z always-encode-mir`                | Encode cross-crate MIR | Device codegen is whole-program: without it, a dependency function that is neither `#[inline]` nor generic (canonically a recursive one) is *called* by the emitted IR but never *defined*, failing with "Symbol not found" |
//!
//! Recommended for production:
//!
//! | Flag                       | Purpose                  | Why Recommended                                              |
//! |----------------------------|--------------------------|--------------------------------------------------------------|
//! | `-C opt-level=3`           | Maximum MIR optimization | Better inlining, smaller device code                         |
//! | `-C debug-assertions=off`  | Remove debug checks      | `debug_assert!` pulls in fmt code that can't compile for GPU |
//!
//! **Note:** `panic=abort` is **NOT required**. The codegen backend treats all unwind
//! paths as unreachable since the CUDA toolchain does not support unwinding today. This means standard library code
//! compiled without `panic=abort` works fine -- unwind edges are simply ignored.
//!
//! ### Why JumpThreading Must Be Disabled
//!
//! JumpThreading is a MIR optimization that duplicates code to eliminate jumps.
//! This is problematic for GPU code because it can duplicate barrier calls:
//!
//! ```text
//! BEFORE JumpThreading:              AFTER JumpThreading (BROKEN!):
//! ┌─────────────────────────┐        ┌─────────────────────────────────────┐
//! │ bb0:                    │        │ bb0:                                │
//! │   if cond -> bb1, bb2   │        │   if cond -> bb1, bb2               │
//! │                         │        │                                     │
//! │ bb1:                    │        │ bb1:                                │
//! │   a()                   │        │   a()                               │
//! │   goto bb3              │        │   __syncthreads()  ◄─── Thread 0-15 │
//! │                         │        │   c()                               │
//! │ bb2:                    │        │   return                            │
//! │   goto bb3              │        │                                     │
//! │                         │        │ bb2:                                │
//! │ bb3:                    │        │   __syncthreads()  ◄─── Thread 16-31│
//! │   __syncthreads()       │        │   c()                               │
//! │   c()                   │        │   return                            │
//! │   return                │        │                                     │
//! └─────────────────────────┘        └─────────────────────────────────────┘
//!
//! Different threads execute DIFFERENT barrier instances = DEADLOCK!
//! ```
//!
//! ## `no_std` Requirement
//!
//! Kernel crates MUST use `#![no_std]`. The collector enforces this with a
//! single hard rule: **the `std` crate itself is forbidden, every other
//! crate is allowed** (provided it's reachable from a kernel and itself
//! avoids `std`). The check is on the *originating crate*
//! (`tcx.crate_name(def_id.krate)`), not on display paths -- which matters,
//! because rustc's MIR pretty-printer routinely emits `std::*` for items
//! that are merely re-exported from `core`.
//!
//! See `DeviceCollector::should_collect_from_crate` in `collector` for the
//! exact policy.
//!
//! ### Why `std::*` shows up in MIR dumps (and isn't a problem)
//!
//! Run `cargo oxide pipeline vecadd` (or `atomics`, or most other examples)
//! and the rustc MIR section will be peppered with paths like:
//!
//! ```text
//! _4 = std::option::Option::<&mut f32>::Some(copy _21)
//! _4 = const std::option::Option::<&mut f32>::None
//! _3 = copy _14 as *const std::sync::atomic::Atomic<u32> (PtrToPtr)
//! _4 = std::intrinsics::atomic_xadd::<u32, u32, ...>(move _15, ...) -> ...
//! ```
//!
//! These are **`core` items shown under their `std::` re-export path**.
//! `def_path_str` chooses the most user-visible path, which is usually the
//! `std::*` form. The actual `DefId` lives in `core` (or `core::sync::atomic`,
//! `core::intrinsics`, ...), so the collector's
//! `crate_name(def_id.krate) == "std"` check is `false` and they're collected
//! normally. Treat `std::*` in MIR output as cosmetic; only a hard collector
//! error means actual `std` was reached.
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────────────────────────┐
//! │                        CRATE FILTERING FOR DEVICE CODE                          │
//! │                                                                                 │
//! │   Allowed (originating crate, i.e. DefId.krate):                                │
//! │   ┌──────────────────────────────────────────────────────────────────────┐      │
//! │   │ local crate (your kernel code)                                       │      │
//! │   │ cuda_device  (GPU intrinsics)                                        │      │
//! │   │ core         (Option, Result, UnsafeCell, sync::atomic, intrinsics)  │      │
//! │   │ alloc        (Vec / Box, only if you wired up a GPU allocator)       │      │
//! │   │ any other no_std crate, if transitively reachable from a kernel      │      │
//! │   │   (libm, num-traits, your own helper crates, ...)                    │      │
//! │   └──────────────────────────────────────────────────────────────────────┘      │
//! │                                                                                 │
//! │   Forbidden (hard error at collection time):                                    │
//! │   ┌──────────────────────────────────────────────────────────────────────┐      │
//! │   │ std -- only when the *originating* crate is std (not just a display  │      │
//! │   │        re-export). Example: an actual call into std::thread,         │      │
//! │   │        std::fs, std::io, std::sync::Mutex, etc.                      │      │
//! │   └──────────────────────────────────────────────────────────────────────┘      │
//! │                                                                                 │
//! │   When that genuine std call is reached, the collector emits a                  │
//! │   CollectDecision::Forbidden, and process_call_operand aborts compilation       │
//! │   with a formatted error box naming the function -- no silent skip, no          │
//! │   cryptic PTX "undefined symbol" later in the pipeline.                         │
//! │                                                                                 │
//! │   Intentionally skipped (no error, just dropped): `core::fmt::*`,               │
//! │   `core::panicking::*`, and `*::precondition_check`. These are reached          │
//! │   by panic/UB-check paths that can't actually fire at runtime under             │
//! │   panic=abort + `-C debug-assertions=off`.                                      │
//! │                                                                                 │
//! └─────────────────────────────────────────────────────────────────────────────────┘
//! ```
//!
//! ## Compilation Model
//!
//! **Unified single-source** compilation is fully supported. Device code is marked
//! with `#[kernel]` and the backend automatically splits based on kernel reachability
//! -- no `#[cfg(cuda_device)]` needed.
//!
//! ```rust,ignore
//! use cuda_device::{kernel, thread, DisjointSlice};
//! use cuda_host::cuda_launch;
//!
//! #[kernel]
//! pub fn vecadd(a: &[f32], b: &[f32], mut c: DisjointSlice<f32>) {
//!     let idx = thread::index_1d();
//!     let i = idx.get();
//!     if let Some(c_elem) = c.get_mut(idx) {
//!         *c_elem = a[i] + b[i];
//!     }
//! }
//!
//! fn main() {
//!     // Host code -- compiled to native x86_64 by LLVM
//!     // Kernel is compiled to PTX by cuda-oxide
//! }
//! ```
//!
//! See `examples/` for working examples.
//!
//! ## Example Usage
//!
//! ```bash
//! # Build the backend
//! cd crates/rustc-codegen-cuda
//! cargo build
//!
//! # Compile a kernel crate with the backend
//! CUDA_OXIDE_VERBOSE=1 rustc \
//!     --edition 2021 \
//!     -C opt-level=3 \
//!     -C debug-assertions=off \
//!     -Z mir-enable-passes=-JumpThreading \
//!     -Z always-encode-mir \
//!     -Z codegen-backend=./target/debug/librustc_codegen_cuda.so \
//!     my_kernel.rs
//! ```
//!
//! ## Environment Variables
//!
//! | Variable                          | Effect                               |
//! |-----------------------------------|--------------------------------------|
//! | `CUDA_OXIDE_VERBOSE`              | Print detailed compilation progress  |
//! | `CUDA_OXIDE_DUMP_MIR`             | Dump the `dialect-mir` module        |
//! | `CUDA_OXIDE_DUMP_LLVM`            | Dump the LLVM dialect module         |
//! | `CUDA_OXIDE_PTX_DIR`              | Override PTX output directory        |
//! | `CUDA_OXIDE_MLIR_OUTPUT`           | Write prepared CUTLASS MLIR          |
//! | `CUDA_OXIDE_DEVICE_BACKEND`        | Select `native` or `cutlass-mlir`    |
//! | `CUDA_OXIDE_CUTLASS_OPT_LEVEL`     | Official compiler level 2 or 3 (default 3) |
//! | `CUDA_OXIDE_TARGET`               | Override GPU target (e.g., `sm_90a`) |
//! | `CUDA_OXIDE_DEVICE_CODEGEN_CRATE` | Filter device owner crate names      |
//! | `CUDA_OXIDE_DEVICE_CODEGEN_ROOTS` | Select exact exports within owners   |
//! | `CUDA_OXIDE_DEVICE_CODEGEN_ROOT_DESCRIPTORS` | Select semantic roots    |
//! | `CUDA_OXIDE_MONOLITHIC_DEVICE_CODEGEN` | Disable owner partitioning     |
//!
//! ## Module Structure
//!
//! These are private implementation modules, so they are named rather than
//! linked: rustdoc rejects a link from public crate documentation to a private
//! item.
//!
//! - `collector`: Device function collection via MIR call graph traversal
//! - `device_codegen`: Bridge to the cuda-oxide pipeline (MIR → PTX)
//! - `generated_intrinsics`: Generated intrinsic definitions and dispatch
//! - `materialize`: Strict, opt-in build-time finalization of embedded device
//!   artifacts

#![feature(rustc_private)]

// Import rustc internal crates
extern crate rustc_abi;
extern crate rustc_ast;
extern crate rustc_attr_ir;
extern crate rustc_codegen_ssa;
extern crate rustc_data_structures;
extern crate rustc_driver;
extern crate rustc_errors;
extern crate rustc_hir;
extern crate rustc_index;
extern crate rustc_interface;
extern crate rustc_metadata;
extern crate rustc_middle;
extern crate rustc_session;
extern crate rustc_span;
extern crate rustc_target;

// rustc_public (stable MIR) and its bridge - for calling mir-importer
extern crate rustc_public;
extern crate rustc_public_bridge;

// The standard LLVM backend - we delegate host codegen to this
extern crate rustc_codegen_llvm;

mod collector;
mod device_artifact_cache;
mod device_codegen;
mod device_semantic_fingerprint;
mod generated_intrinsics;
mod materialize;

use rustc_codegen_ssa::traits::CodegenBackend;
use rustc_codegen_ssa::{CompiledModule, CompiledModules, CrateInfo, ModuleKind};
use rustc_metadata::EncodedMetadata;
use rustc_middle::dep_graph::WorkProductMap;
use rustc_middle::ty::TyCtxt;
use rustc_middle::ty::print::with_no_trimmed_paths;
use rustc_session::config::OutputFilenames;
use rustc_session::{IncrCompSession, Session};
use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// The CUDA codegen backend.
///
/// This backend wraps `rustc_codegen_llvm` for host code while adding
/// device code compilation via cuda-oxide. It implements the [`CodegenBackend`]
/// trait which rustc uses to delegate code generation.
///
/// ## Delegation Strategy
///
/// Rather than reimplementing all of LLVM codegen, we:
/// 1. Intercept `codegen_crate()` to extract and compile device code
/// 2. Delegate ALL other methods to `rustc_codegen_llvm`
///
/// This means host code gets the full, battle-tested LLVM backend while
/// device code goes through our specialized cuda-oxide pipeline.
pub struct CudaCodegenBackend {
    config: CudaCodegenConfig,
    /// The underlying LLVM backend for host code generation
    llvm_backend: Box<dyn CodegenBackend>,
}

struct CudaOngoingCodegen {
    host: Box<dyn Any>,
    artifact_objects: Vec<ArtifactObject>,
}

struct ArtifactObject {
    path: PathBuf,
    audit_path: Option<PathBuf>,
    retain_in_host_cgus: bool,
}

struct PreparedDeviceArtifactCache {
    cache: device_artifact_cache::DeviceArtifactObjectCache,
    key: String,
    expected: device_artifact_cache::ExpectedArtifactObject,
    retain_in_host_cgus: bool,
    backend_path: PathBuf,
    backend_provenance: String,
    compiler_components: Vec<CompilerComponentProvenance>,
    llvm_toolchain_components: Vec<CompilerComponentProvenance>,
    materialization_request: materialize::MaterializationRequest,
}

struct CompilerComponentProvenance {
    label: String,
    path: PathBuf,
    digest: String,
}

impl PreparedDeviceArtifactCache {
    fn verify_backend_provenance(&self) -> Result<(), String> {
        let actual = device_artifact_cache::file_sha256(&self.backend_path)?;
        if actual == self.backend_provenance {
            Ok(())
        } else {
            Err(format!(
                "codegen backend {} changed during this build (expected {}, found {actual})",
                self.backend_path.display(),
                self.backend_provenance
            ))
        }
    }

    fn verify_compiler_provenance(&self) -> Result<(), String> {
        verify_compiler_components(&self.compiler_components)?;
        verify_running_compiler_components(&self.compiler_components)
    }

    fn verify_llvm_toolchain_provenance(&self) -> Result<(), String> {
        verify_compiler_components(&self.llvm_toolchain_components)?;
        verify_selected_llvm_toolchain(&self.llvm_toolchain_components)
    }

    fn verify_implementation_provenance(&self) -> Result<(), String> {
        self.verify_backend_provenance()?;
        self.verify_compiler_provenance()?;
        self.verify_llvm_toolchain_provenance()?;
        materialize::validate_provenance(self.materialization_request)
            .map_err(|error| format!("CUDA materializer provenance changed: {error}"))
    }

    fn load(
        &self,
        output_dir: &Path,
        output_name: &str,
        host_target: &str,
    ) -> Result<Option<ArtifactObject>, Box<dyn std::error::Error>> {
        if let Err(error) = self.verify_implementation_provenance() {
            device_artifact_cache::trace("rejected-compiler-provenance", &self.key);
            eprintln!("[rustc_codegen_cuda] Device artifact cache disabled: {error}");
            return Ok(None);
        }
        let cached = match self.cache.load(&self.key) {
            device_artifact_cache::CacheRead::Miss => {
                device_artifact_cache::trace("miss", &self.key);
                return Ok(None);
            }
            device_artifact_cache::CacheRead::Corrupt(error) => {
                device_artifact_cache::trace("rejected-corrupt", &self.key);
                eprintln!(
                    "[rustc_codegen_cuda] Ignoring corrupt device artifact cache entry {}: {error}",
                    self.key
                );
                return Ok(None);
            }
            device_artifact_cache::CacheRead::Hit(cached) => cached,
        };
        if let Err(error) =
            device_artifact_cache::validate_artifact_object(&cached.object, &self.expected)
        {
            device_artifact_cache::trace("rejected-identity", &self.key);
            eprintln!(
                "[rustc_codegen_cuda] Ignoring invalid device artifact cache entry {}: {error}",
                self.key
            );
            return Ok(None);
        }
        let audit_path = cached
            .audit
            .map(|audit| -> Result<PathBuf, Box<dyn std::error::Error>> {
                std::fs::create_dir_all(output_dir)?;
                let suffix = match audit.kind {
                    device_artifact_cache::AuditArtifactKind::Ptx => "ptx",
                    device_artifact_cache::AuditArtifactKind::PtxBundle => "ptx.bundle",
                };
                let path = output_dir.join(format!("{output_name}.{suffix}"));
                std::fs::write(&path, audit.bytes)?;
                Ok(path)
            })
            .transpose()?;
        let path = write_artifact_object(
            output_dir,
            output_name,
            host_target,
            &cached.object,
            "cache",
        )?;
        device_artifact_cache::trace("hit", &self.key);
        Ok(Some(ArtifactObject {
            path,
            audit_path,
            retain_in_host_cgus: self.retain_in_host_cgus,
        }))
    }

    fn publish(&self, artifact: &ArtifactObject) {
        if let Err(error) = self.verify_implementation_provenance() {
            device_artifact_cache::trace("rejected-compiler-provenance", &self.key);
            eprintln!("[rustc_codegen_cuda] Device artifact cache publication skipped: {error}");
            return;
        }
        let object = std::fs::read(&artifact.path).map_err(|error| error.to_string());
        let audit = artifact
            .audit_path
            .as_ref()
            .map(|path| {
                let name = path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or_default();
                let kind = if name.ends_with(".ptx.bundle") {
                    device_artifact_cache::AuditArtifactKind::PtxBundle
                } else if name.ends_with(".ptx") {
                    device_artifact_cache::AuditArtifactKind::Ptx
                } else {
                    return Err(format!(
                        "unsupported materialized audit artifact {}",
                        path.display()
                    ));
                };
                std::fs::read(path)
                    .map(|bytes| (kind, bytes))
                    .map_err(|error| error.to_string())
            })
            .transpose();
        match object
            .and_then(|object| {
                audit.and_then(|audit| {
                    self.cache.publish_validated_artifact(
                        &self.key,
                        &object,
                        audit
                            .as_ref()
                            .map(|(kind, bytes)| (*kind, bytes.as_slice())),
                        &self.expected,
                    )
                })
            })
            .and_then(|()| self.cache.reclaim(&self.key))
        {
            Ok(()) => device_artifact_cache::trace("published", &self.key),
            Err(error) => eprintln!(
                "[rustc_codegen_cuda] Device artifact cache publication failed for {}: {error}",
                self.key
            ),
        }
    }
}

static ARTIFACT_OBJECT_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Configuration for the CUDA codegen backend.
///
/// All configuration is read from environment variables at backend load time.
/// This avoids the need to thread configuration through rustc's argument parsing.
#[derive(Clone)]
pub struct CudaCodegenConfig {
    /// Print detailed compilation progress to stderr.
    pub verbose: bool,
    /// Dump raw rustc MIR before translation (requires --verbose flag).
    pub dump_rustc_mir: bool,
    /// Dump the `dialect-mir` module during device compilation.
    pub dump_mir_dialect: bool,
    /// Dump the LLVM dialect module during device compilation.
    pub dump_llvm_dialect: bool,
    /// Override PTX output directory (defaults to current directory).
    pub ptx_output_dir: Option<std::path::PathBuf>,
    /// Exact output path for the optional prepared CUTLASS MLIR module.
    pub mlir_output: Option<std::path::PathBuf>,
    /// Optional explicit MLIR export profile (`CUDA_OXIDE_MLIR_PROFILE`) used when dumping MLIR on the native backend.
    pub mlir_profile: Option<String>,
    /// Parsed device backend selection, or the configuration error to report.
    pub device_backend: Result<mir_importer::DeviceBackend, String>,
    /// When set, emit device code only for these normalized local crate names.
    /// Host code still goes through the wrapped LLVM backend for every crate.
    pub device_codegen_crates: Option<BTreeSet<String>>,
    /// Owner-scoped exported roots retained for device codegen.
    pub device_codegen_roots: Option<BTreeMap<String, BTreeSet<String>>>,
    /// Owner-scoped semantic root descriptors retained for device codegen.
    pub device_codegen_root_descriptors: Option<BTreeMap<String, BTreeSet<String>>>,
    /// Fail-closed parse error retained until rustc's diagnostic context exists.
    pub device_codegen_roots_error: Option<String>,
    /// Keep a materialized device owner in the LLVM O3 single-module path.
    pub monolithic_device_codegen: bool,
}

impl CudaCodegenConfig {
    /// Load configuration from environment variables.
    ///
    /// | Variable                             | Config Field             |
    /// |--------------------------------------|--------------------------|
    /// | `CUDA_OXIDE_VERBOSE`                 | `verbose`                |
    /// | `CUDA_OXIDE_SHOW_RUSTC_MIR`          | `dump_rustc_mir`         |
    /// | `CUDA_OXIDE_DUMP_MIR`                | `dump_mir_dialect`       |
    /// | `CUDA_OXIDE_DUMP_LLVM`               | `dump_llvm_dialect`      |
    /// | `CUDA_OXIDE_PTX_DIR`                 | `ptx_output_dir`         |
    /// | `CUDA_OXIDE_MLIR_OUTPUT`             | `mlir_output`            |
    /// | `CUDA_OXIDE_DEVICE_BACKEND`          | `device_backend`         |
    /// | `CUDA_OXIDE_CUTLASS_COMPILER`        | `device_backend`         |
    /// | `CUDA_OXIDE_MLIR_PROFILE`            | `device_backend`         |
    /// | `CUDA_OXIDE_DEVICE_CODEGEN_CRATE`    | `device_codegen_crates`  |
    pub fn from_env() -> Self {
        let device_codegen_crates = parse_device_codegen_crates(
            std::env::var(reserved_oxide_symbols::DEVICE_CODEGEN_CRATE_ENV)
                .ok()
                .as_deref(),
        );
        let parsed_roots = match std::env::var_os(reserved_oxide_symbols::DEVICE_CODEGEN_ROOTS_ENV)
        {
            None => Ok(None),
            Some(raw) => raw.to_str().map_or_else(
                || {
                    Err(format!(
                        "{} is not valid Unicode",
                        reserved_oxide_symbols::DEVICE_CODEGEN_ROOTS_ENV
                    ))
                },
                |raw| parse_device_codegen_roots(Some(raw)),
            ),
        };
        let parsed_roots = parsed_roots.and_then(|filters| {
            validate_device_codegen_root_owners(filters, device_codegen_crates.as_ref())
        });
        let parsed_descriptors =
            match std::env::var_os(reserved_oxide_symbols::DEVICE_CODEGEN_ROOT_DESCRIPTORS_ENV) {
                None => Ok(None),
                Some(raw) => raw.to_str().map_or_else(
                    || {
                        Err(format!(
                            "{} is not valid Unicode",
                            reserved_oxide_symbols::DEVICE_CODEGEN_ROOT_DESCRIPTORS_ENV
                        ))
                    },
                    |raw| parse_device_codegen_root_descriptors(Some(raw)),
                ),
            };
        let parsed_descriptors = parsed_descriptors.and_then(|filters| {
            validate_device_codegen_root_descriptor_owners(filters, device_codegen_crates.as_ref())
        });
        let (device_codegen_roots, device_codegen_root_descriptors, mut device_codegen_roots_error) =
            match (parsed_roots, parsed_descriptors) {
                (Ok(roots), Ok(descriptors)) => {
                    match validate_device_codegen_selector_exclusivity(
                        roots.is_some(),
                        descriptors.is_some(),
                    ) {
                        Ok(()) => (roots, descriptors, None),
                        Err(error) => (None, None, Some(error)),
                    }
                }
                (Err(error), _) | (_, Err(error)) => (None, None, Some(error)),
            };
        let has_exact_roots =
            device_codegen_roots.is_some() || device_codegen_root_descriptors.is_some();
        let monolithic_device_codegen =
            std::env::var_os("CUDA_OXIDE_MONOLITHIC_DEVICE_CODEGEN").is_some();
        if device_codegen_roots_error.is_none() {
            device_codegen_roots_error =
                validate_monolithic_device_codegen(monolithic_device_codegen, has_exact_roots)
                    .err();
        }
        Self {
            verbose: std::env::var("CUDA_OXIDE_VERBOSE").is_ok(),
            dump_rustc_mir: std::env::var("CUDA_OXIDE_SHOW_RUSTC_MIR").is_ok(),
            dump_mir_dialect: std::env::var("CUDA_OXIDE_DUMP_MIR").is_ok(),
            dump_llvm_dialect: std::env::var("CUDA_OXIDE_DUMP_LLVM").is_ok(),
            ptx_output_dir: std::env::var("CUDA_OXIDE_PTX_DIR")
                .ok()
                .map(std::path::PathBuf::from),
            mlir_output: std::env::var_os("CUDA_OXIDE_MLIR_OUTPUT").map(std::path::PathBuf::from),
            mlir_profile: std::env::var("CUDA_OXIDE_MLIR_PROFILE")
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty()),
            device_backend: device_backend_from_env(),
            device_codegen_crates,
            device_codegen_roots,
            device_codegen_root_descriptors,
            device_codegen_roots_error,
            monolithic_device_codegen,
        }
    }

    fn allows_device_codegen_for(&self, crate_name: &str) -> bool {
        self.device_codegen_crates
            .as_ref()
            .is_none_or(|owners| owners.contains(&normalize_device_crate_name(crate_name)))
    }

    fn device_codegen_root_selectors(&self, crate_name: &str) -> Option<&BTreeSet<String>> {
        self.device_codegen_roots
            .as_ref()?
            .get(&normalize_device_crate_name(crate_name))
    }

    fn device_codegen_root_descriptor_selectors(
        &self,
        crate_name: &str,
    ) -> Option<&BTreeSet<String>> {
        self.device_codegen_root_descriptors
            .as_ref()?
            .get(&normalize_device_crate_name(crate_name))
    }
}

fn should_partition_materialized_owner(
    materialization_requested: bool,
    monolithic_device_codegen: bool,
) -> bool {
    materialization_requested && !monolithic_device_codegen
}

fn validate_monolithic_device_codegen(
    monolithic_device_codegen: bool,
    has_exact_roots: bool,
) -> Result<(), String> {
    if monolithic_device_codegen && !has_exact_roots {
        Err("CUDA_OXIDE_MONOLITHIC_DEVICE_CODEGEN requires \
             CUDA_OXIDE_DEVICE_CODEGEN_ROOTS or \
             CUDA_OXIDE_DEVICE_CODEGEN_ROOT_DESCRIPTORS"
            .to_string())
    } else {
        Ok(())
    }
}

fn validate_device_codegen_selector_exclusivity(
    has_export_selectors: bool,
    has_descriptor_selectors: bool,
) -> Result<(), String> {
    if has_export_selectors && has_descriptor_selectors {
        Err(format!(
            "{} and {} are mutually exclusive",
            reserved_oxide_symbols::DEVICE_CODEGEN_ROOTS_ENV,
            reserved_oxide_symbols::DEVICE_CODEGEN_ROOT_DESCRIPTORS_ENV,
        ))
    } else {
        Ok(())
    }
}

impl Default for CudaCodegenConfig {
    fn default() -> Self {
        Self {
            verbose: false,
            dump_rustc_mir: false,
            dump_mir_dialect: false,
            dump_llvm_dialect: false,
            ptx_output_dir: None,
            mlir_output: None,
            mlir_profile: None,
            device_backend: Ok(mir_importer::DeviceBackend::Native),
            device_codegen_crates: None,
            device_codegen_roots: None,
            device_codegen_root_descriptors: None,
            device_codegen_roots_error: None,
            monolithic_device_codegen: false,
        }
    }
}

fn device_backend_from_env() -> Result<mir_importer::DeviceBackend, String> {
    let selector = match std::env::var("CUDA_OXIDE_DEVICE_BACKEND") {
        Ok(value) => Some(value),
        Err(std::env::VarError::NotPresent) => None,
        Err(std::env::VarError::NotUnicode(_)) => {
            return Err("CUDA_OXIDE_DEVICE_BACKEND is not valid Unicode".to_owned());
        }
    };
    let profile = match std::env::var("CUDA_OXIDE_MLIR_PROFILE") {
        Ok(value) => Some(value),
        Err(std::env::VarError::NotPresent) => None,
        Err(std::env::VarError::NotUnicode(_)) => {
            return Err("CUDA_OXIDE_MLIR_PROFILE is not valid Unicode".to_owned());
        }
    };
    let mut backend = parse_device_backend(
        selector.as_deref(),
        std::env::var_os("CUDA_OXIDE_CUTLASS_COMPILER").map(std::path::PathBuf::from),
        profile.as_deref(),
    )?;
    if let mir_importer::DeviceBackend::CutlassMlir(config) = &mut backend {
        match std::env::var("CUDA_OXIDE_CUTLASS_OPT_LEVEL") {
            Ok(value) => {
                config.optimization_level = value
                    .parse()
                    .map_err(|_| "CUDA_OXIDE_CUTLASS_OPT_LEVEL must be 2 or 3")?;
                if !matches!(config.optimization_level, 2 | 3) {
                    return Err("CUDA_OXIDE_CUTLASS_OPT_LEVEL must be 2 or 3".into());
                }
            }
            Err(std::env::VarError::NotPresent) => {}
            Err(std::env::VarError::NotUnicode(_)) => {
                return Err("CUDA_OXIDE_CUTLASS_OPT_LEVEL is not valid Unicode".into());
            }
        }
    }
    Ok(backend)
}

fn parse_device_backend(
    selector: Option<&str>,
    compiler_library: Option<std::path::PathBuf>,
    profile: Option<&str>,
) -> Result<mir_importer::DeviceBackend, String> {
    match selector.map(str::trim).filter(|value| !value.is_empty()) {
        None | Some("native") => Ok(mir_importer::DeviceBackend::Native),
        Some("cutlass-mlir") => {
            let compiler_library = compiler_library
                .filter(|path| !path.as_os_str().is_empty())
                .ok_or_else(|| {
                    "CUDA_OXIDE_DEVICE_BACKEND=cutlass-mlir requires CUDA_OXIDE_CUTLASS_COMPILER=<absolute path to libCutlassCompiler.so>"
                        .to_owned()
                })?;
            let mut config = mir_importer::CutlassBackendConfig::new(compiler_library);
            if let Some(profile) = profile {
                config.profile = profile.to_owned();
            }
            Ok(mir_importer::DeviceBackend::CutlassMlir(config))
        }
        Some(value) => Err(format!(
            "unknown CUDA_OXIDE_DEVICE_BACKEND value {value:?}; expected `native` or `cutlass-mlir`. CUDA_OXIDE_BACKEND is intentionally not used here because cargo-oxide reserves it for the rustc backend library path"
        )),
    }
}

fn device_backend_conflicts_with_materialization(
    backend: &mir_importer::DeviceBackend,
    materialization_requested: bool,
) -> bool {
    materialization_requested && matches!(backend, mir_importer::DeviceBackend::CutlassMlir(_))
}

fn normalize_device_crate_name(name: &str) -> String {
    name.trim().replace('-', "_")
}

fn parse_device_codegen_crates(raw: Option<&str>) -> Option<BTreeSet<String>> {
    raw.and_then(|raw| {
        let owners: BTreeSet<_> = raw
            .split(',')
            .map(normalize_device_crate_name)
            .filter(|name| !name.is_empty())
            .collect();
        (!owners.is_empty()).then_some(owners)
    })
}

fn parse_device_codegen_roots(
    raw: Option<&str>,
) -> Result<Option<BTreeMap<String, BTreeSet<String>>>, String> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    if raw.trim().is_empty() {
        return Err(format!(
            "{} cannot be empty when it is present",
            reserved_oxide_symbols::DEVICE_CODEGEN_ROOTS_ENV
        ));
    }

    let mut filters = BTreeMap::<String, BTreeSet<String>>::new();
    for entry in raw.split(',') {
        let entry = entry.trim();
        let (owner, root) = entry.split_once('=').ok_or_else(|| {
            format!(
                "invalid {} entry {entry:?}; expected crate_name=export_name",
                reserved_oxide_symbols::DEVICE_CODEGEN_ROOTS_ENV
            )
        })?;
        let owner = normalize_device_crate_name(owner);
        let root = root.trim();
        if !is_ascii_identifier(&owner) || !is_ascii_identifier(root) {
            return Err(format!(
                "invalid {} entry {entry:?}; crate and export names must be nonempty ASCII identifiers",
                reserved_oxide_symbols::DEVICE_CODEGEN_ROOTS_ENV
            ));
        }
        if !filters.entry(owner).or_default().insert(root.to_string()) {
            return Err(format!(
                "duplicate {} entry {entry:?}",
                reserved_oxide_symbols::DEVICE_CODEGEN_ROOTS_ENV
            ));
        }
    }
    Ok(Some(filters))
}

fn parse_device_codegen_root_descriptors(
    raw: Option<&str>,
) -> Result<Option<BTreeMap<String, BTreeSet<String>>>, String> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    if raw.trim().is_empty() {
        return Err(format!(
            "{} cannot be empty when it is present",
            reserved_oxide_symbols::DEVICE_CODEGEN_ROOT_DESCRIPTORS_ENV
        ));
    }

    let mut filters = BTreeMap::<String, BTreeSet<String>>::new();
    for entry in raw.lines() {
        let entry = entry.trim();
        let (owner, descriptor) = entry.split_once('=').ok_or_else(|| {
            format!(
                "invalid {} entry {entry:?}; expected one crate_name=rust-instance-v1:<descriptor> per line",
                reserved_oxide_symbols::DEVICE_CODEGEN_ROOT_DESCRIPTORS_ENV
            )
        })?;
        let owner = normalize_device_crate_name(owner);
        let descriptor = descriptor.trim();
        if !is_ascii_identifier(&owner)
            || !descriptor.starts_with(collector::ROOT_DESCRIPTOR_VERSION_PREFIX)
            || descriptor.len() == collector::ROOT_DESCRIPTOR_VERSION_PREFIX.len()
            || descriptor.chars().any(|character| character.is_control())
        {
            return Err(format!(
                "invalid {} entry {entry:?}; owner must be an ASCII identifier and descriptor must be a control-free `{}...` value",
                reserved_oxide_symbols::DEVICE_CODEGEN_ROOT_DESCRIPTORS_ENV,
                collector::ROOT_DESCRIPTOR_VERSION_PREFIX,
            ));
        }
        if !filters
            .entry(owner)
            .or_default()
            .insert(descriptor.to_string())
        {
            return Err(format!(
                "duplicate {} entry {entry:?}",
                reserved_oxide_symbols::DEVICE_CODEGEN_ROOT_DESCRIPTORS_ENV
            ));
        }
    }
    Ok(Some(filters))
}

fn is_ascii_identifier(value: &str) -> bool {
    let mut bytes = value.bytes();
    bytes
        .next()
        .is_some_and(|byte| byte.is_ascii_alphabetic() || byte == b'_')
        && bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
}

fn validate_device_codegen_root_owners(
    filters: Option<BTreeMap<String, BTreeSet<String>>>,
    owners: Option<&BTreeSet<String>>,
) -> Result<Option<BTreeMap<String, BTreeSet<String>>>, String> {
    validate_device_codegen_selector_owners(
        filters,
        owners,
        reserved_oxide_symbols::DEVICE_CODEGEN_ROOTS_ENV,
    )
}

fn validate_device_codegen_root_descriptor_owners(
    filters: Option<BTreeMap<String, BTreeSet<String>>>,
    owners: Option<&BTreeSet<String>>,
) -> Result<Option<BTreeMap<String, BTreeSet<String>>>, String> {
    validate_device_codegen_selector_owners(
        filters,
        owners,
        reserved_oxide_symbols::DEVICE_CODEGEN_ROOT_DESCRIPTORS_ENV,
    )
}

fn validate_device_codegen_selector_owners(
    filters: Option<BTreeMap<String, BTreeSet<String>>>,
    owners: Option<&BTreeSet<String>>,
    selector_env: &str,
) -> Result<Option<BTreeMap<String, BTreeSet<String>>>, String> {
    let Some(filters) = filters else {
        return Ok(None);
    };
    let owners = owners.ok_or_else(|| {
        format!(
            "{} requires an explicit {} owner filter",
            selector_env,
            reserved_oxide_symbols::DEVICE_CODEGEN_CRATE_ENV,
        )
    })?;
    let unselected = filters
        .keys()
        .filter(|owner| !owners.contains(*owner))
        .cloned()
        .collect::<Vec<_>>();
    let uncovered = owners
        .iter()
        .filter(|owner| !filters.contains_key(*owner))
        .cloned()
        .collect::<Vec<_>>();
    if !unselected.is_empty() || !uncovered.is_empty() {
        return Err(format!(
            "{} owner set must equal {}: roots outside owner filter [{}]; selected owners without roots [{}]",
            selector_env,
            reserved_oxide_symbols::DEVICE_CODEGEN_CRATE_ENV,
            unselected.join(", "),
            uncovered.join(", "),
        ));
    }
    Ok(Some(filters))
}

fn should_codegen_device_crate(
    config: &CudaCodegenConfig,
    crate_name: &str,
    contains_device_code: bool,
) -> bool {
    contains_device_code && config.allows_device_codegen_for(crate_name)
}

fn reject_unsupported_codegen_protocol(
    scoped_fingerprint_present: bool,
    unsupported_root_present: bool,
) -> bool {
    scoped_fingerprint_present && unsupported_root_present
}

// Rustc writes Cargo dep-info before collecting monomorphizations. A selected
// consumer can own a kernel entirely through generic calls in dependencies,
// so tracking environment reads only during macro expansion misses this case.
fn track_device_codegen_options(sess: &Session, config: &CudaCodegenConfig) {
    use reserved_oxide_symbols::{
        CODEGEN_FINGERPRINT_ENV, DEVICE_CODEGEN_CRATE_ENV, SCOPED_OWNERS_ENV, owner_env,
    };
    use rustc_span::Symbol;

    let Some(name) = sess.opts.crate_name.as_deref() else {
        return;
    };
    let track = |key: &str| {
        let value = std::env::var(key).ok();
        sess.env_depinfo
            .borrow_mut()
            .insert((Symbol::intern(key), value.as_deref().map(Symbol::intern)));
        value
    };
    let selected = config.allows_device_codegen_for(name);
    if track(SCOPED_OWNERS_ENV).as_deref() == Some("1") {
        let marked = track(&owner_env(name)).is_some();
        if marked != selected {
            sess.dcx()
                .fatal("CUDA codegen owner markers disagree with the crate selection");
        }
    } else {
        // Unfiltered builds and callers without the per-crate handoff.
        let _ = track(DEVICE_CODEGEN_CRATE_ENV);
    }
    if selected {
        let _ = track(CODEGEN_FINGERPRINT_ENV);
        // Re-emit cached objects and audit PTX into a new output directory
        // without changing their semantic cache key.
        let _ = track("CUDA_OXIDE_PTX_DIR");
    }
}

impl CodegenBackend for CudaCodegenBackend {
    fn name(&self) -> &'static str {
        "cuda"
    }

    fn init(&self, sess: &Session) {
        // Note: Don't log here - init() is called for ALL crates including dependencies.
        // We log in codegen_crate() only when there are kernels to compile.

        track_device_codegen_options(sess, &self.config);
        self.llvm_backend.init(sess);
    }

    fn print_version(&self) {
        println!(
            "rustc_codegen_cuda version {} (wrapping rustc_codegen_llvm)",
            env!("CARGO_PKG_VERSION")
        );
        self.llvm_backend.print_version();
    }

    fn target_cpu(&self, sess: &Session) -> String {
        self.llvm_backend.target_cpu(sess)
    }

    fn target_config(&self, sess: &Session) -> rustc_codegen_ssa::TargetConfig {
        self.llvm_backend.target_config(sess)
    }

    fn provide(&self, providers: &mut rustc_middle::util::Providers) {
        // Delegate to LLVM backend
        self.llvm_backend.provide(providers);
    }

    /// Main codegen entry point - this is where device/host splitting happens.
    ///
    /// ## Execution Flow
    ///
    /// ```text
    /// codegen_crate(TyCtxt)
    ///       │
    ///       ├──▶ 1. Get monomorphized items from rustc
    ///       │       tcx.collect_and_partition_mono_items()
    ///       │
    ///       ├──▶ 2. Count kernels (functions in the reserved cuda_oxide_kernel_ namespace)
    ///       │
    ///       ├──▶ 3. If kernels found:
    ///       │       │
    ///       │       ├──▶ collector::collect_device_functions()
    ///       │       │       Walk call graph from kernels
    ///       │       │       Return Vec<CollectedFunction>
    ///       │       │
    ///       │       └──▶ device_codegen::generate_device_code()
    ///       │               Enter stable_mir context
    ///       │               Convert instances
    ///       │               Call mir_importer::run_pipeline()
    ///       │               Output: .ll and .ptx files
    ///       │
    ///       └──▶ 4. llvm_backend.codegen_crate(tcx)
    ///               Let LLVM handle ALL host code
    /// ```
    fn codegen_crate(&self, tcx: TyCtxt<'_>) -> Box<dyn Any> {
        // Wrap entire function in with_no_trimmed_paths! to prevent diagnostic state issues.
        // This is necessary because we use tcx.def_path_str() and other functions that
        // trigger trimmed_def_paths. rust-gpu uses the same pattern.
        with_no_trimmed_paths!({
            if let Some(error) = &self.config.device_codegen_roots_error {
                tcx.dcx().fatal(format!(
                    "[rustc_codegen_cuda] Invalid device-root selection: {error}"
                ));
            }
            let device_backend = self.config.device_backend.clone().unwrap_or_else(|error| {
                tcx.dcx().fatal(format!(
                    "[rustc_codegen_cuda] Invalid device backend configuration: {error}"
                ))
            });
            // Step 1: Analyze for device code
            let mono_partitions = tcx.collect_and_partition_mono_items(());
            let kernel_count = collector::count_kernels_in_cgus(tcx, mono_partitions.codegen_units);
            let device_fn_count =
                collector::count_device_fns_in_cgus(tcx, mono_partitions.codegen_units);
            let unsupported_protocol_root = collector::unsupported_codegen_protocol_root_in_cgus(
                tcx,
                mono_partitions.codegen_units,
            );
            if reject_unsupported_codegen_protocol(
                std::env::var_os(reserved_oxide_symbols::CODEGEN_FINGERPRINT_ENV).is_some(),
                unsupported_protocol_root.is_some(),
            ) {
                let root = unsupported_protocol_root.expect("presence checked above");
                tcx.dcx().fatal(format!(
                    "[rustc_codegen_cuda] Device-code root `{root}` was emitted by a cuda-macros version that predates the scoped Cargo cache protocol. Rebuild the source with cuda-macros from the same cuda-oxide revision; older macro expansions, including pre-expanded output from before this protocol, cannot be cached safely across output and architecture changes."
                ));
            }
            let crate_name = tcx.crate_name(rustc_hir::def_id::LOCAL_CRATE);
            let owner_selected = self.config.allows_device_codegen_for(crate_name.as_str());
            let contains_device_code = kernel_count > 0 || device_fn_count > 0;
            let root_selectors = self
                .config
                .device_codegen_root_selectors(crate_name.as_str());
            let root_descriptor_selectors = self
                .config
                .device_codegen_root_descriptor_selectors(crate_name.as_str());
            if (root_selectors.is_some() || root_descriptor_selectors.is_some())
                && !contains_device_code
            {
                tcx.dcx().fatal(format!(
                    "[rustc_codegen_cuda] Selected owner `{crate_name}` has no concrete exported device roots"
                ));
            }

            // Kernel MIR is produced by this session for `--target`, so its
            // pointer width and endianness flow into device code unchanged.
            // PTX is 64-bit little-endian; refuse anything else the moment a
            // crate has kernel code, instead of miscompiling every layout.
            // Kernel-free crates keep going through the LLVM backend as before.
            if contains_device_code
                && let Err(reason) =
                    host_target_supported(tcx.sess.target.pointer_width, tcx.sess.target.endian)
            {
                tcx.dcx().fatal(format!(
                    "`--target {}` is not supported for crates with kernel code: {reason}",
                    tcx.sess.opts.target_triple
                ));
            }
            let has_device_code = should_codegen_device_crate(
                &self.config,
                crate_name.as_str(),
                contains_device_code,
            );
            let mut artifact_objects = Vec::new();

            if self.config.verbose && contains_device_code && !owner_selected {
                eprintln!(
                    "[rustc_codegen_cuda] Skipping device code for crate '{}' because it is not in CUDA_OXIDE_DEVICE_CODEGEN_CRATE",
                    crate_name
                );
            }

            // An explicit owner filter activates a target-specific anchor
            // handshake between `#[cuda_module]` and the backend. A selected
            // target with no monomorphized device code still defines that
            // anchor in a placeholder, so generic-only modules can safely
            // reference it. An unselected crate with kernels defines only the
            // weak legacy placeholder needed by older macro expansions.
            let anchor_placeholder = artifact_anchor_placeholder_kind(
                self.config.device_codegen_crates.is_some(),
                owner_selected,
                contains_device_code,
                kernel_count,
            );
            if let Some(anchor_placeholder) = anchor_placeholder {
                let output_dir = self
                    .config
                    .ptx_output_dir
                    .clone()
                    .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| ".".into()));
                match write_artifact_anchor_placeholder(
                    &output_dir,
                    crate_name.as_str(),
                    tcx.sess.target.llvm_target.as_ref(),
                    anchor_placeholder,
                ) {
                    Ok(path) => artifact_objects.push(ArtifactObject {
                        path,
                        audit_path: None,
                        retain_in_host_cgus: false,
                    }),
                    Err(error) => tcx.dcx().fatal(format!(
                        "[rustc_codegen_cuda] Failed to write filtered artifact anchor: {error}"
                    )),
                }
            }

            // Only log for crates that have device code (reduces noise from dependency crates)
            if self.config.verbose && has_device_code {
                eprintln!(
                    "[rustc_codegen_cuda] Compiling crate '{}': {} CGUs, {} kernel(s), {} device fn(s)",
                    crate_name,
                    mono_partitions.codegen_units.len(),
                    kernel_count,
                    device_fn_count
                );
            }

            // Step 2: If device code exists, compile via cuda-oxide
            let _device_result = if has_device_code {
                let materialization_request =
                    materialize::request_from_env().unwrap_or_else(|error| {
                        tcx.dcx().fatal(format!(
                            "[rustc_codegen_cuda] Invalid cubin materialization request: {error}"
                        ))
                    });
                if device_backend_conflicts_with_materialization(
                    &device_backend,
                    materialization_request.is_some(),
                ) {
                    tcx.dcx().fatal(
                        "[rustc_codegen_cuda] CUDA_OXIDE_DEVICE_BACKEND=cutlass-mlir already produces a final cubin and cannot be combined with cargo oxide --materialize-cubin; choose exactly one cubin producer",
                    );
                }
                if self.config.verbose {
                    eprintln!("[rustc_codegen_cuda] Compiling device code via cuda-oxide...");
                }

                // Collect all device-reachable functions (kernels + their callees)
                let collection_result = collector::collect_device_functions(
                    tcx,
                    mono_partitions.codegen_units,
                    self.config.verbose,
                    root_selectors,
                    root_descriptor_selectors,
                )
                .unwrap_or_else(|error| {
                    tcx.dcx().fatal(format!(
                        "[rustc_codegen_cuda] Invalid device-root selection for crate \
                         `{crate_name}`: {error}"
                    ))
                });
                if root_selectors.is_some() || root_descriptor_selectors.is_some() {
                    let candidate_root_count = if kernel_count > 0 {
                        kernel_count
                    } else {
                        device_fn_count
                    };
                    eprintln!(
                        "[rustc_codegen_cuda] Device-root selection for crate \
                         `{crate_name}` retained {} of {candidate_root_count} roots and {} \
                         reachable functions",
                        collection_result.function_families.len(),
                        collection_result.functions.len(),
                    );
                    if self.config.verbose {
                        for function in collection_result
                            .functions
                            .iter()
                            .filter(|function| function.root_descriptor.is_some())
                        {
                            eprintln!(
                                "[rustc_codegen_cuda] Device-root map: owner={} descriptor={} export={}",
                                normalize_device_crate_name(crate_name.as_str()),
                                function.root_descriptor.as_deref().expect("filtered above"),
                                function.export_name,
                            );
                        }
                    }
                }

                let device_extern_names = collection_result
                    .device_externs
                    .iter()
                    .map(|declaration| declaration.export_name.as_str())
                    .collect::<Vec<_>>();
                materialize::validate_collection(materialization_request, &device_extern_names)
                    .unwrap_or_else(|error| {
                        tcx.dcx().fatal(format!(
                            "[rustc_codegen_cuda] Cannot materialize this device artifact: {error}"
                        ))
                    });

                if self.config.verbose {
                    eprintln!(
                        "[rustc_codegen_cuda] Collected {} device functions, {} device externs for PTX compilation",
                        collection_result.functions.len(),
                        collection_result.device_externs.len()
                    );

                    // Dump MIR info for verification
                    collector::dump_device_mir_info(tcx, &collection_result.functions);
                }

                // Extract references for the pipeline
                let device_functions = &collection_result.functions;

                // Create device codegen config from our config
                let device_output_name = rustc_unit_output_name(
                    crate_name.as_str(),
                    tcx.stable_crate_id(rustc_hir::def_id::LOCAL_CRATE).as_u64(),
                );
                let device_config =
                    device_codegen::DeviceCodegenConfig {
                        output_dir: self.config.ptx_output_dir.clone().unwrap_or_else(|| {
                            std::env::current_dir().unwrap_or_else(|_| ".".into())
                        }),
                        // Cargo can compile the regular library and its unit-test
                        // harness into one executable. Their owner is the same,
                        // but their stable crate identities and device artifacts
                        // are distinct, so retain both emission streams.
                        output_name: device_output_name,
                        mlir_output: self.config.mlir_output.clone(),
                        mlir_profile: self.config.mlir_profile.clone(),
                        device_backend: device_backend.clone(),
                        verbose: self.config.verbose,
                        dump_rustc_mir: self.config.dump_rustc_mir,
                        dump_mir_dialect: self.config.dump_mir_dialect,
                        dump_llvm_dialect: self.config.dump_llvm_dialect,
                        partition_large_owner: matches!(
                            &device_backend,
                            mir_importer::DeviceBackend::Native
                        ) && should_partition_materialized_owner(
                            materialization_request.is_some(),
                            self.config.monolithic_device_codegen,
                        ),
                    };

                let prepared_cache = if let Some(materialization_request) = materialization_request
                {
                    prepare_device_artifact_cache(
                        tcx,
                        crate_name.as_str(),
                        crate_name.as_str(),
                        tcx.sess.target.llvm_target.as_ref(),
                        &device_config,
                        &collection_result,
                        materialization_request,
                        self.config.device_codegen_crates.is_some(),
                    )
                    .unwrap_or_else(|error| {
                        eprintln!(
                            "[rustc_codegen_cuda] Device artifact cache disabled for \
                             `{crate_name}`: {error}"
                        );
                        None
                    })
                } else {
                    None
                };
                let cached_artifact = prepared_cache.as_ref().and_then(|prepared| {
                    prepared
                        .load(
                            &device_config.output_dir,
                            &device_config.output_name,
                            tcx.sess.target.llvm_target.as_ref(),
                        )
                        .unwrap_or_else(|error| {
                            tcx.dcx().fatal(format!(
                                "[rustc_codegen_cuda] Failed to restore cached device artifact: \
                                 {error}"
                            ))
                        })
                });

                if let Some(cached_artifact) = cached_artifact {
                    if self.config.verbose {
                        eprintln!(
                            "[rustc_codegen_cuda] Reused materialized device artifact: {}",
                            cached_artifact.path.display()
                        );
                    }
                    artifact_objects.push(cached_artifact);
                    None
                } else {
                    // Hold the cross-process pipeline lock across `generate_device_code`
                    // and `write_tile_export_descriptions` so parallel `rustc` runs
                    // for one crate (`--lib` and `--test`) serialize every shared
                    // `<output_dir>/<output_name>.*` file write and readback.
                    let _pipeline_output_lock = mir_importer::pipeline::lock_pipeline_output(
                        &device_config.output_dir,
                        &device_config.output_name,
                    )
                    .unwrap_or_else(|error| {
                        tcx.dcx().fatal(format!(
                            "[rustc_codegen_cuda] Device codegen failed: {error}"
                        ))
                    });

                    // Run the cuda-oxide pipeline, catching backend panics and
                    // re-emitting them as a cuda-oxide diagnostic. A panic
                    // inside the pipeline (typically pliron's IR invariant
                    // checks) would otherwise escape to rustc's panic hook and
                    // get dressed up as "the compiler unexpectedly panicked,
                    // please file a rustc bug". The bug is in cuda-oxide, so
                    // we want users pointed at our tracker, not rustc's.
                    //
                    // We also briefly swap rustc's ICE hook for our own, because
                    // panic hooks fire *before* catch_unwind catches the unwind.
                    // Without the swap, the rustc-flavoured banner would still
                    // print to stderr ahead of our diagnostic. The replacement
                    // hook also captures a backtrace, since by the time we
                    // catch the unwind the stack we want is gone. Capture
                    // honours `RUST_BACKTRACE` so an unset env var still costs
                    // nothing. Hooks are global; rustc's codegen at this entry
                    // point is effectively single-threaded, so the brief
                    // window where the hook is swapped is safe.
                    let (panic_outcome, panic_backtrace) = {
                        use std::backtrace::Backtrace;
                        use std::panic::{AssertUnwindSafe, catch_unwind};
                        use std::sync::{Arc, Mutex};
                        let bt_slot: Arc<Mutex<Option<Backtrace>>> = Arc::new(Mutex::new(None));
                        let bt_setter = Arc::clone(&bt_slot);
                        let prev_hook = std::panic::take_hook();
                        std::panic::set_hook(Box::new(move |_info| {
                            if let Ok(mut g) = bt_setter.lock() {
                                *g = Some(Backtrace::capture());
                            }
                        }));
                        let r = catch_unwind(AssertUnwindSafe(|| {
                            device_codegen::generate_device_code(
                                tcx,
                                device_functions,
                                &collection_result.function_families,
                                &collection_result.device_externs,
                                &device_config,
                            )
                        }));
                        std::panic::set_hook(prev_hook);
                        (r, bt_slot)
                    };

                    match panic_outcome {
                        Err(payload) => {
                            let msg = payload
                                .downcast_ref::<&str>()
                                .map(|s| s.to_string())
                                .or_else(|| payload.downcast_ref::<String>().cloned())
                                .unwrap_or_else(|| "<opaque panic payload>".into());
                            match panic_backtrace.lock().ok().and_then(|mut g| g.take()) {
                                Some(bt)
                                    if bt.status() == std::backtrace::BacktraceStatus::Captured =>
                                {
                                    eprintln!("[rustc_codegen_cuda] backtrace:\n{bt}");
                                }
                                _ => {
                                    eprintln!(
                                        "[rustc_codegen_cuda] note: run with `RUST_BACKTRACE=1` to display a backtrace"
                                    );
                                }
                            }
                            tcx.dcx().fatal(format!(
                                "[rustc_codegen_cuda] Internal compiler error in \
                             device codegen: {msg}. This is a bug in cuda-oxide. \
                             Please file at https://github.com/NVlabs/cuda-oxide/issues"
                            ));
                        }
                        Ok(Ok(result)) => {
                            emit_hint_warnings(tcx, &result.warnings);
                            if self.config.verbose
                                && let Some(artifact) = result.artifacts.first()
                            {
                                eprintln!(
                                    "[rustc_codegen_cuda] Device codegen complete: {} partition(s), first={} ({:?}, target: {})",
                                    result.artifacts.len(),
                                    artifact.name,
                                    artifact.kind,
                                    result.target
                                );
                            }
                            if !result.artifacts.is_empty() {
                                match write_device_artifact_object(
                                    tcx,
                                    &device_config.output_dir,
                                    &device_config.output_name,
                                    crate_name.as_str(),
                                    crate_name.as_str(),
                                    tcx.sess.target.llvm_target.as_ref(),
                                    &result,
                                    device_functions,
                                    self.config.device_codegen_crates.is_some(),
                                    materialization_request,
                                ) {
                                    Ok(path) => {
                                        if self.config.verbose {
                                            eprintln!(
                                                "[rustc_codegen_cuda] Embedded artifact object complete: {}",
                                                path.path.display()
                                            );
                                        }
                                        if let Some(prepared_cache) = &prepared_cache {
                                            prepared_cache.publish(&path);
                                        }
                                        artifact_objects.push(path);
                                    }
                                    Err(e) => {
                                        tcx.dcx().fatal(format!(
                                        "[rustc_codegen_cuda] Failed to embed device artifact: {e}"
                                    ));
                                    }
                                }
                            } else {
                                tcx.dcx().fatal(
                                "[rustc_codegen_cuda] Device codegen did not produce an embeddable artifact",
                            );
                            }
                            if !collection_result.tile_exports.is_empty() {
                                match write_tile_export_descriptions(
                                    &device_config.output_dir,
                                    &device_config.output_name,
                                    &collection_result.tile_exports,
                                ) {
                                    Ok(path) => {
                                        if self.config.verbose {
                                            eprintln!(
                                                "[rustc_codegen_cuda] Tile export descriptions written: {}",
                                                path.display()
                                            );
                                        }
                                    }
                                    Err(e) => tcx.dcx().fatal(format!(
                                        "[rustc_codegen_cuda] Failed to write tile export descriptions: {e}"
                                    )),
                                }
                            }
                            Some(result)
                        }
                        Ok(Err(e)) => {
                            // Hard-fail: a swallowed device codegen error produces
                            // a host binary with stale or missing PTX, which then
                            // silently mis-runs on the GPU. The wrapper script
                            // (cargo-oxide) reports "✓ Build succeeded" in that
                            // case because the host LLVM backend below succeeds.
                            // Surface the failure as a rustc fatal so cargo exits
                            // non-zero and the wrapper's success print never fires.
                            // See `.cursor/rules/compiler-gaps-are-bugs.mdc`.
                            tcx.dcx().fatal(format!(
                                "[rustc_codegen_cuda] Device codegen failed: {}",
                                e
                            ));
                        }
                    }
                }
            } else {
                None
            };

            // Step 3: Delegate ALL host codegen to LLVM backend
            // (No logging here - it fires for every crate including dependencies)
            let host_result = self.llvm_backend.codegen_crate(tcx);

            // Return the LLVM backend's result
            Box::new(CudaOngoingCodegen {
                host: host_result,
                artifact_objects,
            })
        })
    }

    fn join_codegen(
        &self,
        ongoing_codegen: Box<dyn Any>,
        sess: &Session,
        incr_comp_session: Option<&IncrCompSession>,
        outputs: &OutputFilenames,
        crate_info: &CrateInfo,
    ) -> (CompiledModules, WorkProductMap) {
        let ongoing = *ongoing_codegen
            .downcast::<CudaOngoingCodegen>()
            .expect("rustc_codegen_cuda received unexpected ongoing codegen state");
        let (mut compiled_modules, work_products) = self.llvm_backend.join_codegen(
            ongoing.host,
            sess,
            incr_comp_session,
            outputs,
            crate_info,
        );
        let (retained, standalone): (Vec<_>, Vec<_>) = ongoing
            .artifact_objects
            .into_iter()
            .partition(|artifact| artifact.retain_in_host_cgus);
        if !retained.is_empty()
            && let Err(error) =
                merge_artifacts_into_host_cgus(sess, &mut compiled_modules, &retained)
        {
            sess.dcx().fatal(format!(
                "[rustc_codegen_cuda] Failed to retain generic device artifact: {error}"
            ));
        }
        for (index, artifact) in standalone.into_iter().enumerate() {
            compiled_modules.modules.push(CompiledModule {
                name: format!("oxide_artifact_embed_{index}"),
                kind: ModuleKind::Regular,
                object: Some(artifact.path),
                dwarf_object: None,
                bytecode: None,
                assembly: None,
                llvm_ir: None,
                global_asm_object: None,
                links_from_incr_cache: Vec::new(),
            });
        }
        (compiled_modules, work_products)
    }

    fn link(
        &self,
        sess: &Session,
        compiled_modules: CompiledModules,
        crate_info: CrateInfo,
        metadata: EncodedMetadata,
        outputs: &OutputFilenames,
    ) {
        self.llvm_backend
            .link(sess, compiled_modules, crate_info, metadata, outputs);
    }
}

/// Write `<output_name>.tileexports.json` next to the `.ll`/`.ptx`: the JSON
/// array of this crate's `#[tile_export]` descriptions. `cargo oxide tilelib`
/// reads it to build the Tile IR interface and implementation modules; the
/// device artifact itself carries nothing from it.
fn write_tile_export_descriptions(
    output_dir: &Path,
    output_name: &str,
    tile_exports: &[oxide_tile_export::TileExportDesc],
) -> std::io::Result<PathBuf> {
    let path = output_dir.join(format!(
        "{output_name}.{}",
        oxide_tile_export::DESCRIPTIONS_SUFFIX
    ));
    let mut text = oxide_tile_export::descriptions_to_json_pretty(tile_exports);
    text.push('\n');
    std::fs::write(&path, text)?;
    Ok(path)
}

fn rustc_unit_output_name(owner: &str, stable_crate_id: u64) -> String {
    format!("{owner}.{stable_crate_id:016x}")
}

fn parse_component_provenance(
    manifest: &str,
) -> Result<(Vec<CompilerComponentProvenance>, BTreeSet<String>), String> {
    let mut components = Vec::new();
    let mut labels = BTreeSet::new();
    for line in manifest.lines() {
        let mut fields = line.split('\t');
        let label = fields.next().unwrap_or_default();
        let digest = fields.next().unwrap_or_default();
        let path = fields.next().unwrap_or_default();
        if label.is_empty()
            || fields.next().is_some()
            || !device_artifact_cache::is_sha256_digest(digest)
        {
            return Err("compiler component provenance manifest is malformed".to_string());
        }
        let path = PathBuf::from(path);
        if !path.is_absolute() {
            return Err(format!(
                "compiler component {label} path must be absolute, got {}",
                path.display()
            ));
        }
        let canonical = path.canonicalize().map_err(|error| {
            format!(
                "cannot resolve compiler component {label} at {}: {error}",
                path.display()
            )
        })?;
        if canonical != path {
            return Err(format!(
                "compiler component {label} path is not canonical: {}",
                path.display()
            ));
        }
        if !labels.insert(label.to_string()) {
            return Err(
                "compiler component provenance manifest contains duplicate labels".to_string(),
            );
        }
        components.push(CompilerComponentProvenance {
            label: label.to_string(),
            path,
            digest: digest.to_string(),
        });
    }
    Ok((components, labels))
}

fn parse_compiler_component_provenance(
    manifest: &str,
) -> Result<Vec<CompilerComponentProvenance>, String> {
    let (components, labels) = parse_component_provenance(manifest)?;
    if !labels.contains("rustc")
        || !labels
            .iter()
            .any(|label| label.starts_with("rustc-driver:"))
        || !labels.iter().any(|label| label.starts_with("llvm:"))
    {
        return Err(
            "compiler component provenance must include rustc, rustc-driver, and LLVM".to_string(),
        );
    }
    Ok(components)
}

fn parse_llvm_toolchain_component_provenance(
    manifest: &str,
) -> Result<Vec<CompilerComponentProvenance>, String> {
    let (components, labels) = parse_component_provenance(manifest)?;
    let allowed = BTreeSet::from([
        "llc".to_string(),
        "opt".to_string(),
        "llvm-link".to_string(),
    ]);
    if !labels.contains("llc") || !labels.is_subset(&allowed) {
        return Err(
            "LLVM toolchain provenance must contain llc and only known LLVM tools".to_string(),
        );
    }
    Ok(components)
}

fn verify_compiler_components(components: &[CompilerComponentProvenance]) -> Result<(), String> {
    for component in components {
        let actual = device_artifact_cache::file_sha256(&component.path)?;
        if actual != component.digest {
            return Err(format!(
                "compiler component {} at {} changed after cargo-oxide fingerprinted it (expected {}, found {actual})",
                component.label,
                component.path.display(),
                component.digest
            ));
        }
    }
    Ok(())
}

fn verify_selected_llvm_toolchain(
    components: &[CompilerComponentProvenance],
) -> Result<(), String> {
    let options = cuda_artifact_finalizer::LlvmToolchainOptions {
        no_opt: std::env::var_os("CUDA_OXIDE_NO_OPT").is_some(),
        llc_override: std::env::var_os("CUDA_OXIDE_LLC").map(PathBuf::from),
        opt_override: std::env::var_os("CUDA_OXIDE_OPT").map(PathBuf::from),
        llvm_link_override: std::env::var_os("CUDA_OXIDE_LLVM_LINK").map(PathBuf::from),
        llvm_link_disabled: std::env::var_os(reserved_oxide_symbols::LLVM_LINK_DISABLED_ENV)
            .is_some(),
    };
    let selected = cuda_artifact_finalizer::LlvmToolchain::resolve(&options)
        .ok_or_else(|| "the fingerprinted LLVM toolchain no longer resolves".to_string())?;
    let mut selected_paths =
        BTreeMap::from([("llc".to_string(), PathBuf::from(selected.llc_path))]);
    if let Some(opt) = selected.opt {
        selected_paths.insert("opt".to_string(), PathBuf::from(opt.path));
    }
    if let Some(llvm_link) = selected.llvm_link {
        selected_paths.insert("llvm-link".to_string(), PathBuf::from(llvm_link.path));
    }
    let expected_paths = components
        .iter()
        .map(|component| (component.label.clone(), component.path.clone()))
        .collect::<BTreeMap<_, _>>();
    if selected_paths != expected_paths {
        return Err(format!(
            "selected LLVM toolchain changed after cargo-oxide fingerprinted it: expected {expected_paths:?}, found {selected_paths:?}"
        ));
    }
    Ok(())
}

fn verify_running_compiler_components(
    components: &[CompilerComponentProvenance],
) -> Result<(), String> {
    let expected_rustc = components
        .iter()
        .find(|component| component.label == "rustc")
        .expect("validated compiler manifest contains rustc");
    let running_rustc = std::env::current_exe()
        .map_err(|error| format!("cannot resolve the running rustc executable: {error}"))?
        .canonicalize()
        .map_err(|error| format!("cannot canonicalize the running rustc executable: {error}"))?;
    if running_rustc != expected_rustc.path {
        return Err(format!(
            "cargo-oxide fingerprinted rustc at {}, but the backend is loaded by {}",
            expected_rustc.path.display(),
            running_rustc.display()
        ));
    }

    let maps = std::fs::read_to_string("/proc/self/maps").map_err(|error| {
        format!("cannot inspect loaded rustc/LLVM implementations through /proc/self/maps: {error}")
    })?;
    let mut loaded_driver = BTreeSet::new();
    let mut loaded_llvm = BTreeSet::new();
    for line in maps.lines() {
        let Some(raw_path) = line.split_whitespace().last() else {
            continue;
        };
        if !raw_path.starts_with('/') {
            continue;
        }
        let path = PathBuf::from(raw_path);
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        let destination = if name.starts_with("librustc_driver") {
            &mut loaded_driver
        } else if name.starts_with("libLLVM") {
            &mut loaded_llvm
        } else {
            continue;
        };
        destination.insert(path.canonicalize().map_err(|error| {
            format!(
                "cannot resolve loaded compiler library {}: {error}",
                path.display()
            )
        })?);
    }

    for (category, loaded) in [("rustc-driver", loaded_driver), ("llvm", loaded_llvm)] {
        if loaded.is_empty() {
            return Err(format!(
                "the running compiler exposes no loaded {category} library in /proc/self/maps"
            ));
        }
        let expected = components
            .iter()
            .filter(|component| component.label.starts_with(&format!("{category}:")))
            .map(|component| component.path.clone())
            .collect::<BTreeSet<_>>();
        for path in loaded {
            if !expected.contains(&path) {
                return Err(format!(
                    "loaded {category} implementation {} was not fingerprinted by cargo-oxide",
                    path.display()
                ));
            }
        }
    }
    Ok(())
}

fn prepare_device_artifact_cache<'tcx>(
    tcx: TyCtxt<'tcx>,
    device_owner: &str,
    target_output_name: &str,
    host_target: &str,
    device_config: &device_codegen::DeviceCodegenConfig,
    collection: &collector::CollectionResult<'tcx>,
    materialization_request: materialize::MaterializationRequest,
    use_target_specific_anchor: bool,
) -> Result<Option<PreparedDeviceArtifactCache>, String> {
    let Some(cache) = device_artifact_cache::DeviceArtifactObjectCache::from_env()? else {
        return Ok(None);
    };
    materialize::validate_provenance(materialization_request)
        .map_err(|error| format!("cannot verify CUDA materializer provenance: {error}"))?;
    let target = std::env::var("CUDA_OXIDE_TARGET").map_err(|_| {
        "device artifact caching requires the materialized CUDA target to be pinned".to_string()
    })?;
    let codegen_fingerprint = std::env::var(reserved_oxide_symbols::CODEGEN_FINGERPRINT_ENV)
        .map_err(|_| {
            "device artifact caching requires cargo-oxide's codegen fingerprint".to_string()
        })?;
    let backend_provenance = std::env::var(reserved_oxide_symbols::BACKEND_PROVENANCE_ENV)
        .map_err(|_| {
            "device artifact caching requires the exact codegen backend provenance".to_string()
        })?;
    if !device_artifact_cache::is_sha256_digest(&backend_provenance) {
        return Err("codegen backend provenance is not a SHA-256 digest".to_string());
    }
    let backend_path =
        std::env::var_os(reserved_oxide_symbols::BACKEND_PATH_ENV).ok_or_else(|| {
            "device artifact caching requires the resolved codegen backend path".to_string()
        })?;
    let backend_path = PathBuf::from(backend_path);
    if !backend_path.is_absolute() {
        return Err(format!(
            "device artifact caching requires an absolute codegen backend path, got {}",
            backend_path.display()
        ));
    }
    let actual_backend_provenance = device_artifact_cache::file_sha256(&backend_path)?;
    if actual_backend_provenance != backend_provenance {
        return Err(format!(
            "resolved codegen backend {} changed after cargo-oxide fingerprinted it (expected {}, found {actual_backend_provenance})",
            backend_path.display(),
            backend_provenance
        ));
    }
    let compiler_provenance = std::env::var(reserved_oxide_symbols::COMPILER_PROVENANCE_ENV)
        .map_err(|_| {
            "device artifact caching requires the exact rustc/LLVM compiler provenance".to_string()
        })?;
    if !device_artifact_cache::is_sha256_digest(&compiler_provenance) {
        return Err("rustc/LLVM compiler provenance is not a SHA-256 digest".to_string());
    }
    let compiler_component_manifest =
        std::env::var(reserved_oxide_symbols::COMPILER_COMPONENTS_ENV).map_err(|_| {
            "device artifact caching requires the rustc/LLVM component manifest".to_string()
        })?;
    let compiler_components = parse_compiler_component_provenance(&compiler_component_manifest)?;
    verify_compiler_components(&compiler_components)?;
    verify_running_compiler_components(&compiler_components)?;
    let llvm_toolchain_provenance =
        std::env::var(reserved_oxide_symbols::LLVM_TOOLCHAIN_PROVENANCE_ENV).map_err(|_| {
            "device artifact caching requires the exact LLVM toolchain provenance".to_string()
        })?;
    if !device_artifact_cache::is_sha256_digest(&llvm_toolchain_provenance) {
        return Err("LLVM toolchain provenance is not a SHA-256 digest".to_string());
    }
    let llvm_toolchain_component_manifest =
        std::env::var(reserved_oxide_symbols::LLVM_TOOLCHAIN_COMPONENTS_ENV).map_err(|_| {
            "device artifact caching requires the LLVM toolchain component manifest".to_string()
        })?;
    let llvm_toolchain_components =
        parse_llvm_toolchain_component_provenance(&llvm_toolchain_component_manifest)?;
    verify_compiler_components(&llvm_toolchain_components)?;
    verify_selected_llvm_toolchain(&llvm_toolchain_components)?;
    let materializer_provenance =
        std::env::var(reserved_oxide_symbols::MATERIALIZER_PROVENANCE_ENV).map_err(|_| {
            "device artifact caching requires cargo-oxide's materializer provenance".to_string()
        })?;
    let bundle_name = std::env::var("CARGO_PKG_NAME").unwrap_or_else(|_| device_owner.to_string());
    let package_version = std::env::var("CARGO_PKG_VERSION").unwrap_or_default();
    let binary_name = std::env::var("CARGO_BIN_NAME").unwrap_or_default();
    let allow_fma_contraction = std::env::var_os("CUDA_OXIDE_NO_FMA").is_none();
    let debug_kind = device_codegen::device_debug_kind(tcx.sess.opts.debuginfo);
    let compile_options = embedded_compile_options(allow_fma_contraction, debug_kind, true);
    let entries = collection
        .functions
        .iter()
        .map(|function| device_artifact_cache::ExpectedArtifactEntry {
            symbol: function.export_name.clone(),
            kind: if function.is_kernel {
                oxide_artifacts::ArtifactEntryKind::Kernel
            } else {
                oxide_artifacts::ArtifactEntryKind::DeviceFunction
            },
            root_descriptor: function
                .root_descriptor
                .as_ref()
                .map(|descriptor| format!("{device_owner}\n{descriptor}")),
        })
        .collect::<Vec<_>>();
    let expected = device_artifact_cache::ExpectedArtifactObject {
        bundle_name: bundle_name.clone(),
        target: target.clone(),
        compile_options,
        entries,
    };

    let mut parts = Vec::<Vec<u8>>::new();
    let mut push = |name: &str, value: String| {
        parts.push(name.as_bytes().to_vec());
        parts.push(value.into_bytes());
    };
    push("codegen-fingerprint", codegen_fingerprint);
    push("backend-provenance", backend_provenance.clone());
    push("compiler-provenance", compiler_provenance);
    push("llvm-toolchain-provenance", llvm_toolchain_provenance);
    push("materializer-provenance", materializer_provenance);
    push("device-target", target);
    push("host-target", host_target.to_string());
    push("device-owner", device_owner.to_string());
    push("target-output", target_output_name.to_string());
    push("device-output", device_config.output_name.clone());
    push("bundle", bundle_name);
    push("package-version", package_version);
    push("binary", binary_name);
    push(
        "target-specific-anchor",
        use_target_specific_anchor.to_string(),
    );
    push(
        "partition-large-owner",
        device_config.partition_large_owner.to_string(),
    );
    push(
        "compile-options",
        format!(
            "fma={};debug={:?}",
            compile_options.fma_contraction_enabled(),
            compile_options.debug_policy()
        ),
    );

    let semantic_fingerprint =
        device_semantic_fingerprint::device_semantic_fingerprint(tcx, collection)
            .map_err(|error| format!("device semantic fingerprint unavailable: {error}"))?;
    push("semantic-input-v2", semantic_fingerprint.to_hex());

    if std::env::var_os(reserved_oxide_symbols::DEVICE_ARTIFACT_CACHE_TRACE_ENV)
        .is_some_and(|value| value == "identity")
    {
        for pair in parts.chunks_exact(2) {
            eprintln!(
                "[rustc_codegen_cuda] device artifact cache identity {}={}",
                String::from_utf8_lossy(&pair[0]),
                String::from_utf8_lossy(&pair[1])
            );
        }
    }

    let key =
        device_artifact_cache::DeviceArtifactObjectCache::key(parts.iter().map(Vec::as_slice));
    Ok(Some(PreparedDeviceArtifactCache {
        cache,
        key,
        expected,
        retain_in_host_cgus: artifact_contains_only_generic_kernels(&collection.functions),
        backend_path,
        backend_provenance,
        compiler_components,
        llvm_toolchain_components,
        materialization_request,
    }))
}

#[allow(clippy::too_many_arguments)]
fn write_device_artifact_object(
    tcx: TyCtxt<'_>,
    output_dir: &Path,
    artifact_output_name: &str,
    target_output_name: &str,
    device_owner: &str,
    host_target: &str,
    result: &device_codegen::DeviceCodegenResult,
    functions: &[collector::CollectedFunction<'_>],
    use_target_specific_anchor: bool,
    materialization_request: Option<materialize::MaterializationRequest>,
) -> Result<ArtifactObject, Box<dyn std::error::Error>> {
    let bundle_name = std::env::var("CARGO_PKG_NAME").unwrap_or_else(|_| device_owner.to_string());
    let materialized_artifact;
    let materialized_ptx_audit_path;
    let source_artifact = result
        .artifacts
        .first()
        .ok_or("device codegen produced no embeddable artifact")?;
    let expected_kernels = functions
        .iter()
        .filter(|function| function.is_kernel)
        .map(|function| function.export_name.as_str())
        .collect::<Vec<_>>();
    let (artifact, was_materialized) = match materialize_artifact_for_embedding(
        materialization_request,
        &bundle_name,
        result,
        &expected_kernels,
    )? {
        Some(materialized) => {
            emit_launch_bounds_spill_warnings(tcx, result, functions, &materialized.resource_usage);
            materialized_artifact = materialized.artifact;
            materialized_ptx_audit_path = materialized.ptx_audit_path;
            (&materialized_artifact, true)
        }
        None => {
            if result.ptx_bundle_path.is_some() {
                return Err("partitioned device artifacts require cubin materialization".into());
            }
            if result.artifacts.len() != 1 {
                return Err("unpartitioned device codegen must produce one artifact".into());
            }
            materialized_ptx_audit_path = None;
            (source_artifact, false)
        }
    };
    if let Some(audit_path) = &materialized_ptx_audit_path
        && !audit_path.is_file()
    {
        return Err(format!(
            "materialized PTX audit artifact was not published: {}",
            audit_path.display()
        )
        .into());
    }
    let payload_kind = match artifact.kind {
        device_codegen::DeviceCodegenArtifactKind::Ptx => oxide_artifacts::ArtifactPayloadKind::Ptx,
        device_codegen::DeviceCodegenArtifactKind::NvvmIr => {
            oxide_artifacts::ArtifactPayloadKind::NvvmIr
        }
        device_codegen::DeviceCodegenArtifactKind::Ltoir => {
            oxide_artifacts::ArtifactPayloadKind::Ltoir
        }
        device_codegen::DeviceCodegenArtifactKind::Cubin => {
            oxide_artifacts::ArtifactPayloadKind::Cubin
        }
    };
    // Preserve the actual policy even after IR has become a cubin. Consumers
    // and diagnostics must not mistake `--no-fmad` materialization for a
    // default-policy artifact merely because no compilation remains to do.
    let carries_compile_policy = was_materialized
        || matches!(
            artifact.kind,
            device_codegen::DeviceCodegenArtifactKind::NvvmIr
                | device_codegen::DeviceCodegenArtifactKind::Ltoir
        );
    let compile_options = embedded_compile_options(
        result.allow_fma_contraction,
        result.debug_kind,
        carries_compile_policy,
    );
    let mut spec = oxide_artifacts::ArtifactBundleSpec::new(&bundle_name, &result.target)
        .with_compile_options(compile_options)
        .with_payload(oxide_artifacts::ArtifactPayloadSpec::new(
            payload_kind,
            &artifact.name,
            artifact
                .bytes
                .as_deref()
                .ok_or("embedded artifact payload was not retained in memory")?,
        ));
    let root_descriptors = functions
        .iter()
        .map(|function| {
            function
                .root_descriptor
                .as_ref()
                .map(|descriptor| format!("{device_owner}\n{descriptor}"))
        })
        .collect::<Vec<_>>();
    for (function, root_descriptor) in functions.iter().zip(&root_descriptors) {
        let kind = if function.is_kernel {
            oxide_artifacts::ArtifactEntryKind::Kernel
        } else {
            oxide_artifacts::ArtifactEntryKind::DeviceFunction
        };
        let mut entry = oxide_artifacts::ArtifactEntrySpec::new(&function.export_name, kind);
        if let Some(root_descriptor) = root_descriptor {
            entry = entry.with_root_descriptor(root_descriptor);
        }
        spec = spec.with_entry(entry);
    }

    let blob = oxide_artifacts::build_artifact_blob(&spec)?;
    // Define a link-anchor symbol at the start of the `.oxart` data. When
    // this crate is a library, the artifact object becomes an rlib archive
    // member, and the linker only extracts it if some other object holds an
    // undefined reference to a symbol defined here. The `#[cuda_module]`
    // macro emits that reference from the generated `load_named()`. Normal
    // builds preserve the legacy package-level symbol. Owner-filtered builds
    // use a target-specific v2 symbol plus a weak legacy alias, so an older
    // macro still links without letting a filtered target hide a selected
    // target's artifact. Without an anchor, library-crate bundles were
    // dead-stripped and `load()` failed at runtime with ModuleNotFound
    // (issue #72).
    let package_version = std::env::var("CARGO_PKG_VERSION").unwrap_or_default();
    let legacy_anchor =
        reserved_oxide_symbols::artifact_anchor_symbol(&bundle_name, &package_version);
    let generic_only = artifact_contains_only_generic_kernels(functions);
    // A generic specialization can be emitted in a downstream crate that has
    // no matching `#[cuda_module]` anchor reference. Put generic-only bundles
    // in a COMDAT group and attach that object to every host CGU below. Any
    // archive member selected by a consumer then carries the bundle, and the
    // final linker keeps one copy when it selects several members.
    let fallback_symbols = local_foreign_fn_link_symbols(tcx);
    let object = if generic_only {
        let binary_name = std::env::var("CARGO_BIN_NAME").ok();
        let target_anchor = reserved_oxide_symbols::artifact_anchor_symbol_v2(
            &bundle_name,
            &package_version,
            target_output_name,
            binary_name.as_deref(),
        );
        let comdat_symbol = generic_artifact_comdat_symbol(&blob);
        oxide_artifacts::build_host_object_for_target_with_legacy_anchor_and_comdat(
            &blob,
            host_target,
            &target_anchor,
            &legacy_anchor,
            &comdat_symbol,
        )?
    } else if use_target_specific_anchor {
        let binary_name = std::env::var("CARGO_BIN_NAME").ok();
        let target_anchor = reserved_oxide_symbols::artifact_anchor_symbol_v2(
            &bundle_name,
            &package_version,
            target_output_name,
            binary_name.as_deref(),
        );
        oxide_artifacts::build_host_object_for_target_with_fallbacks(
            &blob,
            host_target,
            &target_anchor,
            Some(&legacy_anchor),
            &fallback_symbols,
        )?
    } else {
        oxide_artifacts::build_host_object_for_target_with_fallbacks(
            &blob,
            host_target,
            &legacy_anchor,
            None,
            &fallback_symbols,
        )?
    };
    Ok(ArtifactObject {
        path: write_artifact_object(
            output_dir,
            artifact_output_name,
            host_target,
            &object,
            "embed",
        )?,
        audit_path: materialized_ptx_audit_path,
        retain_in_host_cgus: generic_only,
    })
}

/// Collects the link symbol names of `extern "C"` functions declared in this
/// crate so Windows COFF artifact objects can emit `/alternatename` fallbacks
/// for device-only extern declarations (both `#[device] extern "C"` and bare
/// `extern "C"` libdevice/LTOIR functions).
fn local_foreign_fn_link_symbols(tcx: TyCtxt<'_>) -> Vec<String> {
    let mut symbols = std::collections::BTreeSet::new();
    for id in tcx.hir_crate_items(()).foreign_items() {
        let def_id = id.owner_id.to_def_id();
        if matches!(tcx.def_kind(def_id), rustc_hir::def::DefKind::Fn) {
            let instance = rustc_middle::ty::Instance::mono(tcx, def_id);
            let name = tcx.symbol_name(instance).name;
            if !name.is_empty()
                && name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'$' | b'.' | b'@'))
            {
                symbols.insert(name.to_string());
            }
        }
    }
    symbols.into_iter().collect()
}

fn embedded_compile_options(
    allow_fma_contraction: bool,
    debug_kind: llvm_export::export::DebugKind,
    carries_compile_policy: bool,
) -> oxide_artifacts::ArtifactCompileOptions {
    if carries_compile_policy {
        let debug_policy = match debug_kind {
            llvm_export::export::DebugKind::Off => oxide_artifacts::ArtifactDebugPolicy::None,
            llvm_export::export::DebugKind::LineTables => {
                oxide_artifacts::ArtifactDebugPolicy::LineTables
            }
            llvm_export::export::DebugKind::Full => oxide_artifacts::ArtifactDebugPolicy::Full,
        };
        oxide_artifacts::ArtifactCompileOptions::new()
            .with_fma_contraction(allow_fma_contraction)
            .with_debug_policy(debug_policy)
    } else {
        // Preserve main's byte-level PTX/already-cubin default. These payloads
        // never carried later-stage compile policy before materialization was
        // added, including when the backend itself ran with --no-fmad.
        oxide_artifacts::ArtifactCompileOptions::new()
    }
}

/// Opt-in (`CUDA_OXIDE_MATERIALIZE_CUBIN`): compile PTX / NVVM IR / LTOIR
/// artifacts down to a final cubin before embedding, so the consuming
/// binary loads device code directly through the CUDA driver — no libNVVM
/// or nvJitLink on the deployment host and no first-load compile hit. The
/// cubin is pinned to the emitted architecture; the default (embed the IR,
/// compile at load) keeps cuda-host's execution routing, including the PTX
/// bridge to newer GPUs. The ordinary optimized PTX route is preferred; NVVM
/// IR and LTOIR cover modules that require deferred compilation. Every route
/// uses the wrapper's provenance-checked finalizer. See `materialize` for the
/// trade-offs.
struct MaterializedEmbeddingArtifact {
    artifact: device_codegen::DeviceCodegenArtifact,
    /// Single owner-level audit artifact: ordinary `.ptx` below the threshold
    /// or versioned `.ptx.bundle` for a partitioned owner.
    ptx_audit_path: Option<PathBuf>,
    resource_usage: Vec<cuda_artifact_finalizer::KernelResourceUsage>,
}

/// Partition IR/PTX files are private compiler intermediates. Remove the exact
/// hidden owner directory after bounded materialization, including error
/// paths, so changed partition membership cannot accumulate stale modules.
struct PartitionIntermediatesCleanup {
    owner_dir: PathBuf,
}

impl PartitionIntermediatesCleanup {
    fn for_artifacts(
        artifacts: &[device_codegen::DeviceCodegenArtifact],
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let owner_dir = artifacts
            .first()
            .and_then(|artifact| artifact.path.parent())
            .ok_or("partitioned artifact has no owner directory")?
            .to_path_buf();
        if owner_dir
            .parent()
            .and_then(Path::file_name)
            .and_then(|name| name.to_str())
            != Some(".cuda-oxide-partitions")
        {
            return Err(format!(
                "partitioned artifact escaped the hidden compiler directory: {}",
                owner_dir.display()
            )
            .into());
        }
        if artifacts
            .iter()
            .any(|artifact| artifact.path.parent() != Some(owner_dir.as_path()))
        {
            return Err("partitioned artifacts do not share one owner directory".into());
        }
        Ok(Self { owner_dir })
    }
}

impl Drop for PartitionIntermediatesCleanup {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.owner_dir);
    }
}

fn materialize_artifact_for_embedding(
    request: Option<materialize::MaterializationRequest>,
    bundle_name: &str,
    result: &device_codegen::DeviceCodegenResult,
    expected_kernels: &[&str],
) -> Result<Option<MaterializedEmbeddingArtifact>, Box<dyn std::error::Error>> {
    let Some(request) = request else {
        return Ok(None);
    };
    let debug_policy = match result.debug_kind {
        llvm_export::export::DebugKind::Off => cuda_artifact_finalizer::DebugPolicy::None,
        llvm_export::export::DebugKind::LineTables => {
            cuda_artifact_finalizer::DebugPolicy::LineTables
        }
        llvm_export::export::DebugKind::Full => cuda_artifact_finalizer::DebugPolicy::Full,
    };
    if let Some(bundle_path) = result.ptx_bundle_path.as_deref() {
        if result.artifacts.len() < 2 {
            return Err(format!(
                "partitioned owner expected at least two artifacts, found {}",
                result.artifacts.len()
            )
            .into());
        }
        let _partition_intermediates =
            PartitionIntermediatesCleanup::for_artifacts(&result.artifacts)?;
        let inputs = result
            .artifacts
            .iter()
            .map(|artifact| {
                let kind = match artifact.kind {
                    device_codegen::DeviceCodegenArtifactKind::NvvmIr => {
                        cuda_artifact_finalizer::PartitionFileInputKind::NvvmIr
                    }
                    device_codegen::DeviceCodegenArtifactKind::Ptx => {
                        cuda_artifact_finalizer::PartitionFileInputKind::Ptx
                    }
                    device_codegen::DeviceCodegenArtifactKind::Ltoir
                    | device_codegen::DeviceCodegenArtifactKind::Cubin => {
                        return Err(format!(
                            "partitioned owner input {} has unsupported kind {:?}",
                            artifact.name, artifact.kind
                        ));
                    }
                };
                Ok(cuda_artifact_finalizer::PartitionFileInput::new(
                    &artifact.name,
                    &artifact.path,
                    kind,
                ))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let materialized = materialize::partition_files_to_cubin(
            request,
            &inputs,
            bundle_path,
            &result.target,
            result.allow_fma_contraction,
            debug_policy,
        )?;
        cuda_artifact_finalizer::require_expected_kernels(
            &materialized.cubin,
            cuda_artifact_finalizer::FinalizerOutput::Cubin,
            expected_kernels,
        )?;
        if let Some(warning) = &materialized.ptx_bundle_durability_warning {
            eprintln!("[rustc_codegen_cuda] warning: {warning}");
        }
        if std::env::var_os("CUDA_OXIDE_PARTITION_STATS").is_some() {
            for (index, partition) in materialized.partitions.iter().enumerate() {
                eprintln!(
                    "[rustc_codegen_cuda] owner partition finalization: index={index} \
                     name={} source_bytes={} ptx_bytes={} nvvm_compile_elapsed={:?} \
                     ptxas_elapsed={:?} object_bytes={} ptxas_peak_rss_kib={:?} \
                     jit_link_add_elapsed={:?} peak_rss_kib={:?}",
                    partition.name,
                    partition.source_bytes,
                    partition.ptx_bytes,
                    partition.nvvm_compile_elapsed,
                    partition.ptxas_elapsed,
                    partition.object_bytes,
                    partition.ptxas_peak_rss_kib,
                    partition.jit_link_add_elapsed,
                    partition.peak_rss_kib,
                );
            }
            eprintln!(
                "[rustc_codegen_cuda] owner partition link: partitions={} cubin_bytes={} \
                 nvvm_wall_elapsed={:?} nvvm_peak_concurrency={} \
                 ptxas_peak_concurrency={} ptxas_peak_aggregate_rss_kib={:?} \
                 link_elapsed={:?} peak_rss_kib={:?} ptx_bundle={}",
                materialized.partitions.len(),
                materialized.cubin.len(),
                materialized.nvvm_wall_elapsed,
                materialized.nvvm_peak_concurrency,
                materialized.ptxas_peak_concurrency,
                materialized.ptxas_peak_aggregate_rss_kib,
                materialized.link_elapsed,
                materialized.peak_rss_kib,
                materialized.ptx_bundle_path.display(),
            );
        }
        return Ok(Some(materialized_cubin_embedding(
            bundle_name,
            materialized.cubin,
            Some(materialized.ptx_bundle_path),
        )));
    }
    if result.artifacts.len() != 1 {
        return Err(format!(
            "unpartitioned owner expected one artifact, found {}",
            result.artifacts.len()
        )
        .into());
    }

    let artifact = result
        .artifacts
        .first()
        .ok_or("device codegen produced no materialization input")?;
    let bytes = artifact
        .bytes
        .as_deref()
        .ok_or("single-module materialization input was not retained")?;
    let materialized = match artifact.kind {
        device_codegen::DeviceCodegenArtifactKind::NvvmIr => {
            let artifacts = materialize::nvvm_ir_to_artifacts(
                request,
                bytes,
                bundle_name,
                &result.target,
                result.allow_fma_contraction,
                debug_policy,
                expected_kernels,
            )?;
            write_materialized_ptx_sidecar(&result.ptx_path, &artifacts.ptx_input)?;
            materialized_cubin_embedding(
                bundle_name,
                artifacts.cubin,
                Some(result.ptx_path.clone()),
            )
        }
        device_codegen::DeviceCodegenArtifactKind::Ltoir => {
            let cubin = materialize::ltoir_to_cubin(
                request,
                bytes,
                &artifact.name,
                &result.target,
                result.allow_fma_contraction,
                debug_policy,
                expected_kernels,
            )?;
            let mut artifact = materialized_cubin_embedding(bundle_name, cubin.bytes, None);
            artifact.resource_usage = cubin.resource_usage;
            artifact
        }
        device_codegen::DeviceCodegenArtifactKind::Ptx => {
            let cubin = materialize::ptx_to_cubin(
                request,
                bytes,
                &artifact.name,
                &result.target,
                result.allow_fma_contraction,
                debug_policy,
                expected_kernels,
            )?;
            materialized_cubin_embedding(bundle_name, cubin, Some(result.ptx_path.clone()))
        }
        device_codegen::DeviceCodegenArtifactKind::Cubin => {
            return Err(Box::new(materialize::MaterializeError::CubinInput));
        }
    };
    Ok(Some(materialized))
}

fn materialized_cubin_embedding(
    bundle_name: &str,
    cubin: Vec<u8>,
    ptx_audit_path: Option<PathBuf>,
) -> MaterializedEmbeddingArtifact {
    MaterializedEmbeddingArtifact {
        artifact: device_codegen::DeviceCodegenArtifact {
            kind: device_codegen::DeviceCodegenArtifactKind::Cubin,
            name: format!("{bundle_name}.cubin"),
            path: PathBuf::from(format!("{bundle_name}.cubin")),
            bytes: Some(cubin),
        },
        ptx_audit_path,
        resource_usage: Vec::new(),
    }
}

fn write_materialized_ptx_sidecar(path: &Path, ptx: &[u8]) -> std::io::Result<()> {
    std::fs::write(path, ptx)
}

/// Warns on every `#[launch_bounds]` kernel whose ptxas resource report
/// shows register spills, at the kernel's definition span.
///
/// Set `CUDA_OXIDE_NO_SPILL_WARN=1` to silence the warnings. They are raw
/// span diagnostics, not lints, so `#[allow]` cannot suppress them; the
/// escape hatch covers builds that measured a spill and accepted it.
fn emit_launch_bounds_spill_warnings(
    tcx: TyCtxt<'_>,
    result: &device_codegen::DeviceCodegenResult,
    functions: &[collector::CollectedFunction<'_>],
    resource_usage: &[cuda_artifact_finalizer::KernelResourceUsage],
) {
    if std::env::var_os("CUDA_OXIDE_NO_SPILL_WARN").is_some() {
        return;
    }
    for usage in resource_usage.iter().filter(|usage| usage.has_spills()) {
        let Some(bounds) = result.kernel_launch_bounds.get(&usage.kernel) else {
            continue;
        };
        let Some(function) = functions
            .iter()
            .find(|function| function.is_kernel && function.export_name == usage.kernel)
        else {
            continue;
        };

        let launch_bounds = match bounds.min_blocks {
            Some(min_blocks) => {
                format!("#[launch_bounds({}, {})]", bounds.max_threads, min_blocks)
            }
            None => format!("#[launch_bounds({})]", bounds.max_threads),
        };
        let mut diagnostic = tcx.dcx().struct_span_warn(
            tcx.def_span(function.instance.def_id()),
            format!(
                "kernel `{}` compiled with `{launch_bounds}` and spills registers",
                usage.kernel
            ),
        );
        diagnostic.note(format!(
            "ptxas reports {} bytes spill stores and {} bytes spill loads",
            usage.spill_store_bytes, usage.spill_load_bytes
        ));
        if let Some(registers) = usage.registers {
            diagnostic.note(format!("ptxas allocated {registers} registers per thread"));
        }
        if bounds.min_blocks.is_some() {
            diagnostic.help("relax `min_blocks_per_sm` or reduce register pressure");
        } else {
            diagnostic.help("relax the launch bound or reduce register pressure");
        }
        diagnostic.emit();
    }
}

/// Report the loop annotations device codegen could not honour as compiler
/// warnings, so cargo counts them and `--message-format=json` carries them.
/// Each points at its annotation when that file is in this session's source
/// map. Like the spill warnings above, these are diagnostics, not lints.
fn emit_hint_warnings(tcx: TyCtxt<'_>, warnings: &[mir_importer::HintWarning]) {
    for warning in warnings {
        let span = warning
            .location
            .as_ref()
            .and_then(|location| annotation_span(tcx, location));
        match span {
            Some(span) => tcx
                .dcx()
                .struct_span_warn(span, warning.message.clone())
                .emit(),
            None => {
                let mut diagnostic = tcx.dcx().struct_warn(warning.message.clone());
                if let Some(location) = &warning.location {
                    diagnostic.note(format!("the annotation is at {location}"));
                }
                diagnostic.emit();
            }
        }
    }
}

/// The span of the `#[...]` annotation starting at `location`: a file named as
/// the source map names it, a 1-based line, and a 1-based character column.
fn annotation_span(
    tcx: TyCtxt<'_>,
    location: &mir_importer::HintLocation,
) -> Option<rustc_span::Span> {
    use rustc_span::Pos;

    let file = tcx
        .sess
        .source_map()
        .files()
        .iter()
        .find(|file| {
            Path::new(&file.name.prefer_local_unconditionally().to_string()) == location.file
        })?
        .clone();
    let line = file.line_bounds(usize::try_from(location.line).ok()?.checked_sub(1)?);
    let source = file.src.as_ref()?;
    let line_text = source
        .get((line.start - file.start_pos).to_usize()..(line.end - file.start_pos).to_usize())?;
    let column = usize::try_from(location.column).ok()?.checked_sub(1)?;
    let (start, _) = line_text.char_indices().nth(column)?;
    let end = if line_text[start..].starts_with("#[") {
        line_text[start..]
            .find(']')
            .map_or(start, |offset| start + offset + 1)
    } else {
        start
    };
    Some(rustc_span::Span::with_root_ctxt(
        line.start + rustc_span::BytePos::from_usize(start),
        line.start + rustc_span::BytePos::from_usize(end),
    ))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArtifactAnchorPlaceholderKind {
    SelectedTarget,
    UnselectedLegacy,
}

fn artifact_contains_only_generic_kernels(functions: &[collector::CollectedFunction<'_>]) -> bool {
    generic_kernel_exports_require_cgu_retention(
        functions
            .iter()
            .filter(|function| function.is_kernel)
            .map(|function| function.export_name.as_str()),
    )
}

fn generic_kernel_exports_require_cgu_retention<'a>(
    export_names: impl IntoIterator<Item = &'a str>,
) -> bool {
    let mut export_names = export_names.into_iter().peekable();
    export_names.peek().is_some() && export_names.all(|name| name.contains("_TID_"))
}

fn generic_artifact_comdat_symbol(blob: &[u8]) -> String {
    use std::hash::{Hash, Hasher};

    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    blob.hash(&mut hasher);
    format!(
        "cuda_oxide_artifact_comdat_246e25db_{:016x}",
        hasher.finish()
    )
}

fn merge_artifacts_into_host_cgus(
    sess: &Session,
    compiled_modules: &mut CompiledModules,
    artifacts: &[ArtifactObject],
) -> Result<(), String> {
    let rust_lld = sess
        .get_tools_search_paths(false)
        .into_iter()
        .map(|directory| directory.join("rust-lld"))
        .find(|candidate| candidate.is_file())
        .ok_or_else(|| "rust-lld was not found in the compiler tool paths".to_string())?;
    let mut host_object_count = 0;
    for module in &mut compiled_modules.modules {
        if !matches!(module.kind, ModuleKind::Regular) {
            continue;
        }
        let Some(host_object) = module.object.as_ref() else {
            continue;
        };
        host_object_count += 1;
        let merge_id = ARTIFACT_OBJECT_COUNTER.fetch_add(1, Ordering::Relaxed);
        let merged_object = host_object.with_extension(format!("oxide-merge-{merge_id}.o"));
        let output = std::process::Command::new(&rust_lld)
            .args(["-flavor", "gnu", "-r"])
            .arg(&host_object)
            .args(artifacts.iter().map(|artifact| artifact.path.as_path()))
            .arg("-o")
            .arg(&merged_object)
            .output()
            .map_err(|error| format!("could not run {}: {error}", rust_lld.display()))?;
        if !output.status.success() {
            let _ = std::fs::remove_file(&merged_object);
            return Err(format!(
                "{} failed while merging {}: {}",
                rust_lld.display(),
                host_object.display(),
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        module.object = Some(merged_object);
    }
    if host_object_count == 0 {
        return Err("host LLVM codegen produced no regular object files".to_string());
    }
    Ok(())
}

fn artifact_anchor_placeholder_kind(
    owner_filter_active: bool,
    owner_selected: bool,
    contains_device_code: bool,
    kernel_count: usize,
) -> Option<ArtifactAnchorPlaceholderKind> {
    if !owner_filter_active {
        None
    } else if owner_selected && !contains_device_code {
        Some(ArtifactAnchorPlaceholderKind::SelectedTarget)
    } else if !owner_selected && kernel_count > 0 {
        Some(ArtifactAnchorPlaceholderKind::UnselectedLegacy)
    } else {
        None
    }
}

fn write_artifact_anchor_placeholder(
    output_dir: &Path,
    output_name: &str,
    host_target: &str,
    kind: ArtifactAnchorPlaceholderKind,
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let bundle_name = std::env::var("CARGO_PKG_NAME").unwrap_or_else(|_| output_name.to_string());
    let package_version = std::env::var("CARGO_PKG_VERSION").unwrap_or_default();
    let legacy_anchor =
        reserved_oxide_symbols::artifact_anchor_symbol(&bundle_name, &package_version);
    let object = match kind {
        ArtifactAnchorPlaceholderKind::SelectedTarget => {
            let binary_name = std::env::var("CARGO_BIN_NAME").ok();
            let target_anchor = reserved_oxide_symbols::artifact_anchor_symbol_v2(
                &bundle_name,
                &package_version,
                output_name,
                binary_name.as_deref(),
            );
            oxide_artifacts::build_host_anchor_object_for_target_with_legacy_anchor(
                host_target,
                &target_anchor,
                &legacy_anchor,
            )?
        }
        ArtifactAnchorPlaceholderKind::UnselectedLegacy => {
            oxide_artifacts::build_host_anchor_object_for_target(host_target, &legacy_anchor)?
        }
    };
    write_artifact_object(output_dir, output_name, host_target, &object, "anchor")
}

fn write_artifact_object(
    output_dir: &Path,
    output_name: &str,
    host_target: &str,
    object: &[u8],
    kind: &str,
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let safe_output_name = sanitize_path_component(output_name);
    let artifact_id = ARTIFACT_OBJECT_COUNTER.fetch_add(1, Ordering::Relaxed);
    let object_dir = output_dir
        .join(".oxide-artifacts")
        .join(&safe_output_name)
        .join(sanitize_path_component(host_target));
    std::fs::create_dir_all(&object_dir)?;
    let object_extension = embedded_object_extension(host_target);
    let object_path = object_dir.join(format!(
        "{safe_output_name}.{}.{artifact_id}.{kind}.{object_extension}",
        std::process::id(),
    ));
    // `SHF_GNU_RETAIN` sits in the ELF `SHF_MASKOS` range (`0x0ff00000`), which
    // GNU ld on AArch64 only honors when `e_ident[EI_OSABI]` is `ELFOSABI_GNU`
    // (`3`). Stamp `ELFOSABI_GNU` into the ELF header so `--gc-sections`
    // retains `.oxart` on AArch64 even when linking against a pre-release
    // `oxide-artifacts` build.
    let mut patched = object.to_vec();
    if patched.len() >= 16 && patched.starts_with(b"\x7fELF") && patched[7] == 0 {
        patched[7] = 3;
    }
    std::fs::write(&object_path, &patched)?;
    Ok(object_path)
}

/// Returns the relocatable object file extension (`"obj"` on Windows, `"o"` elsewhere)
/// expected by the host linker for embedded device-artifact objects.
fn embedded_object_extension(host_target: &str) -> &'static str {
    if host_target.to_ascii_lowercase().contains("windows") {
        "obj"
    } else {
        "o"
    }
}

fn sanitize_path_component(name: &str) -> String {
    name.chars()
        .map(|ch| match ch {
            'a'..='z' | 'A'..='Z' | '0'..='9' | '-' | '_' | '.' => ch,
            _ => '_',
        })
        .collect()
}

/// Entry point called by rustc to instantiate the backend.
///
/// This function is discovered by rustc via the `#[no_mangle]` attribute and the
/// specific name `__rustc_codegen_backend`. When a user specifies
/// `-Z codegen-backend=path/to/librustc_codegen_cuda.so`, rustc loads the shared
/// library and calls this function to get a `Box<dyn CodegenBackend>`.
///
/// ## Initialization Sequence
///
/// ```text
/// rustc -Z codegen-backend=librustc_codegen_cuda.so ...
///       │
///       ├──▶ dlopen("librustc_codegen_cuda.so")
///       │
///       ├──▶ dlsym("__rustc_codegen_backend")
///       │
///       └──▶ __rustc_codegen_backend()
///               │
///               ├──▶ CudaCodegenConfig::from_env()
///               │       Read CUDA_OXIDE_* env vars
///               │
///               ├──▶ rustc_codegen_llvm::LlvmCodegenBackend::new()
///               │       Create the wrapped LLVM backend
///               │
///               └──▶ Return Box<CudaCodegenBackend>
/// ```
#[unsafe(no_mangle)]
pub fn __rustc_codegen_backend() -> Box<dyn CodegenBackend> {
    let config = CudaCodegenConfig::from_env();

    // Note: Don't log here - this function is called for EVERY crate in the dependency tree.
    // We log in codegen_crate() only when there are kernels to compile.

    // Get the LLVM backend - this is the same function rustc calls normally
    let llvm_backend = rustc_codegen_llvm::LlvmCodegenBackend::new();

    Box::new(CudaCodegenBackend {
        config,
        llvm_backend,
    })
}

/// Checks that the host target can stand in for the device's data model.
///
/// cuda-oxide runs one rustc session for the host target and diverts
/// kernel-reachable MIR into the device pipeline, so `usize` width, every
/// pointer-sized field offset, and byte order in kernel code are the host's.
/// PTX is 64-bit and little-endian. A 32-bit or big-endian host would
/// produce kernel layouts that disagree with the GPU on every struct, so it
/// is refused before any crate is compiled.
pub(crate) fn host_target_supported(
    pointer_width: u16,
    endian: rustc_abi::Endian,
) -> Result<(), String> {
    if pointer_width != 64 {
        return Err(format!(
            "kernels inherit the target's {pointer_width}-bit pointer width, but PTX is 64-bit; \
             build for a 64-bit little-endian host"
        ));
    }
    if endian != rustc_abi::Endian::Little {
        return Err(
            "kernels inherit the target's big-endian byte order, but PTX is little-endian; \
             build for a 64-bit little-endian host"
                .to_string(),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_targets_that_match_the_ptx_data_model_are_accepted() {
        use rustc_abi::Endian;
        assert_eq!(host_target_supported(64, Endian::Little), Ok(()));
    }

    #[test]
    fn hosts_with_a_different_pointer_width_or_byte_order_are_refused() {
        use rustc_abi::Endian;
        let narrow = host_target_supported(32, Endian::Little).unwrap_err();
        assert!(narrow.contains("32-bit pointer width"), "{narrow}");
        let big = host_target_supported(64, Endian::Big).unwrap_err();
        assert!(big.contains("big-endian"), "{big}");
        // Width is reported first when both are wrong.
        let both = host_target_supported(32, Endian::Big).unwrap_err();
        assert!(both.contains("32-bit"), "{both}");
    }

    #[test]
    fn device_backend_selector_keeps_native_as_the_explicit_default() {
        assert_eq!(
            parse_device_backend(None, None, None).unwrap(),
            mir_importer::DeviceBackend::Native
        );
        assert_eq!(
            parse_device_backend(Some("native"), None, None).unwrap(),
            mir_importer::DeviceBackend::Native
        );
    }

    #[test]
    fn cutlass_selector_requires_the_official_compiler_library() {
        let error = parse_device_backend(Some("cutlass-mlir"), None, None).unwrap_err();
        assert!(error.contains("CUDA_OXIDE_CUTLASS_COMPILER"));

        let backend = parse_device_backend(
            Some("cutlass-mlir"),
            Some("/opt/cutlass/lib/libCutlassCompiler.so".into()),
            None,
        )
        .unwrap();
        assert_eq!(
            backend,
            mir_importer::DeviceBackend::CutlassMlir(mir_importer::CutlassBackendConfig::new(
                "/opt/cutlass/lib/libCutlassCompiler.so".into(),
            ))
        );
    }

    #[test]
    fn device_backend_selector_rejects_unknown_values() {
        let error = parse_device_backend(Some("unknown"), None, None).unwrap_err();
        assert!(error.contains("expected `native` or `cutlass-mlir`"));
        assert!(error.contains("CUDA_OXIDE_BACKEND"));
    }

    #[test]
    fn device_backend_preserves_explicit_primitives_profile() {
        let backend = parse_device_backend(
            Some("cutlass-mlir"),
            Some("/opt/cutlass/lib/libCutlassCompiler.so".into()),
            Some("cutlass-primitives-mlir22"),
        )
        .unwrap();
        assert!(
            matches!(backend, mir_importer::DeviceBackend::CutlassMlir(c)
            if c.profile == "cutlass-primitives-mlir22")
        );
    }

    #[test]
    fn cutlass_backend_conflicts_with_a_second_cubin_producer() {
        let native = mir_importer::DeviceBackend::Native;
        let cutlass =
            mir_importer::DeviceBackend::CutlassMlir(mir_importer::CutlassBackendConfig::new(
                "/opt/cutlass/lib/libCutlassCompiler.so".into(),
            ));
        assert!(!device_backend_conflicts_with_materialization(
            &native, true
        ));
        assert!(!device_backend_conflicts_with_materialization(
            &cutlass, false
        ));
        assert!(device_backend_conflicts_with_materialization(
            &cutlass, true
        ));
    }

    #[test]
    fn device_codegen_owner_filter_normalizes_and_matches_crate_names() {
        let owners = parse_device_codegen_crates(Some(" gpu-kernels,math_gpu , gpu-kernels "))
            .expect("an explicitly configured filter");
        assert_eq!(
            owners,
            BTreeSet::from(["gpu_kernels".to_string(), "math_gpu".to_string()])
        );

        let config = CudaCodegenConfig {
            device_codegen_crates: Some(owners),
            ..CudaCodegenConfig::default()
        };
        assert!(config.allows_device_codegen_for("gpu_kernels"));
        assert!(config.allows_device_codegen_for("gpu-kernels"));
        assert!(config.allows_device_codegen_for("math_gpu"));
        assert!(!config.allows_device_codegen_for("host_app"));
        assert!(should_codegen_device_crate(&config, "gpu_kernels", true));
        assert!(!should_codegen_device_crate(&config, "host_app", true));
        assert!(!should_codegen_device_crate(&config, "gpu_kernels", false));
    }

    #[test]
    fn absent_owner_filter_allows_device_codegen_for_every_crate() {
        let config = CudaCodegenConfig::default();
        assert!(config.allows_device_codegen_for("gpu_kernels"));
        assert!(config.allows_device_codegen_for("host_app"));
    }

    #[test]
    fn empty_owner_filter_is_treated_as_unset() {
        let config = CudaCodegenConfig {
            device_codegen_crates: parse_device_codegen_crates(Some(" , ")),
            ..CudaCodegenConfig::default()
        };
        assert!(config.allows_device_codegen_for("gpu_kernels"));
    }

    #[test]
    fn device_root_filters_are_owner_scoped_normalized_and_fail_closed() {
        let filters = parse_device_codegen_roots(Some(
            "gpu-kernels=first_TID_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa,\
             gpu_kernels=second,math_gpu=third",
        ))
        .unwrap()
        .unwrap();
        assert_eq!(
            filters["gpu_kernels"],
            BTreeSet::from([
                "first_TID_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_string(),
                "second".to_string(),
            ])
        );

        let config = CudaCodegenConfig {
            device_codegen_roots: Some(filters),
            ..CudaCodegenConfig::default()
        };
        assert_eq!(
            config.device_codegen_root_selectors("gpu-kernels"),
            Some(&BTreeSet::from([
                "first_TID_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_string(),
                "second".to_string(),
            ]))
        );
        assert!(config.device_codegen_root_selectors("host_app").is_none());

        assert!(parse_device_codegen_roots(Some("gpu_kernels")).is_err());
        assert!(parse_device_codegen_roots(Some("")).is_err());
        assert!(parse_device_codegen_roots(Some("   ")).is_err());
        assert!(parse_device_codegen_roots(Some("gpu_kernels=first,")).is_err());
        assert!(parse_device_codegen_roots(Some("gpu_kernels=")).is_err());
        assert!(parse_device_codegen_roots(Some("gpu_kernels=bad-root")).is_err());
        assert!(parse_device_codegen_roots(Some("gpu-kernels=first,gpu_kernels=first")).is_err());

        assert!(
            validate_device_codegen_root_owners(
                Some(BTreeMap::from([(
                    "gpu_kernels".to_string(),
                    BTreeSet::from(["first".to_string()])
                )])),
                None,
            )
            .is_err()
        );
        assert!(
            validate_device_codegen_root_owners(
                Some(BTreeMap::from([(
                    "gpu_kernels".to_string(),
                    BTreeSet::from(["first".to_string()])
                )])),
                Some(&BTreeSet::from(["math_gpu".to_string()])),
            )
            .is_err()
        );
        assert!(
            validate_device_codegen_root_owners(
                Some(BTreeMap::from([(
                    "gpu_kernels".to_string(),
                    BTreeSet::from(["first".to_string()])
                )])),
                Some(&BTreeSet::from([
                    "gpu_kernels".to_string(),
                    "host_app".to_string(),
                ])),
            )
            .is_err()
        );
        validate_device_codegen_root_owners(
            Some(BTreeMap::from([(
                "gpu_kernels".to_string(),
                BTreeSet::from(["first".to_string()]),
            )])),
            Some(&BTreeSet::from(["gpu_kernels".to_string()])),
        )
        .expect("every selected owner has an exact root set");
    }

    #[test]
    fn semantic_device_root_filters_preserve_full_descriptors_and_fail_closed() {
        let descriptor = "rust-instance-v1:kernel_crate::kernels::scale::<f32, 4>";
        let filters = parse_device_codegen_root_descriptors(Some(&format!(
            "gpu-kernels={descriptor}\nmath_gpu=rust-instance-v1:math::reduce::<f64>"
        )))
        .unwrap()
        .unwrap();
        assert_eq!(
            filters["gpu_kernels"],
            BTreeSet::from([descriptor.to_string()])
        );
        validate_device_codegen_root_descriptor_owners(
            Some(filters.clone()),
            Some(&BTreeSet::from([
                "gpu_kernels".to_string(),
                "math_gpu".to_string(),
            ])),
        )
        .expect("semantic selectors cover every fixed owner");

        let config = CudaCodegenConfig {
            device_codegen_root_descriptors: Some(filters),
            ..CudaCodegenConfig::default()
        };
        assert_eq!(
            config.device_codegen_root_descriptor_selectors("gpu-kernels"),
            Some(&BTreeSet::from([descriptor.to_string()]))
        );
        assert!(parse_device_codegen_root_descriptors(Some("gpu_kernels=scale_TID_hash")).is_err());
        assert!(parse_device_codegen_root_descriptors(Some("gpu_kernels=")).is_err());
        assert!(
            parse_device_codegen_root_descriptors(Some("gpu_kernels=rust-instance-v1:")).is_err()
        );
        assert!(
            parse_device_codegen_root_descriptors(Some(&format!(
                "gpu_kernels={descriptor}\ngpu-kernels={descriptor}"
            )))
            .is_err()
        );
    }

    #[test]
    fn scoped_cache_protocol_rejects_old_roots_even_when_codegen_would_be_filtered() {
        assert!(reject_unsupported_codegen_protocol(true, true));
        assert!(!reject_unsupported_codegen_protocol(false, true));
        assert!(!reject_unsupported_codegen_protocol(true, false));

        let config = CudaCodegenConfig {
            device_codegen_crates: parse_device_codegen_crates(Some("some_other_crate")),
            ..CudaCodegenConfig::default()
        };
        assert!(!config.allows_device_codegen_for("legacy_kernel_crate"));
        // Protocol validation is intentionally independent of owner selection:
        // filtered legacy output must not become fresh forever when the filter
        // later selects the crate.
        assert!(reject_unsupported_codegen_protocol(true, true));
    }

    #[test]
    fn materialized_cubin_keeps_target_entries_and_no_fmad_policy() {
        use oxide_artifacts::{
            ArtifactBundleSpec, ArtifactEntryKind, ArtifactEntrySpec, ArtifactPayloadKind,
            ArtifactPayloadSpec, build_artifact_blob, parse_artifact_blob,
        };

        let materialized = materialized_cubin_embedding(
            "demo",
            b"final cubin".to_vec(),
            Some(PathBuf::from("demo.ptx")),
        );
        assert_eq!(
            materialized.ptx_audit_path.as_deref(),
            Some(Path::new("demo.ptx"))
        );
        assert_eq!(
            materialized.artifact.kind,
            device_codegen::DeviceCodegenArtifactKind::Cubin
        );

        let blob = build_artifact_blob(
            &ArtifactBundleSpec::new("demo", "sm_90a")
                .with_compile_options(embedded_compile_options(
                    false,
                    llvm_export::export::DebugKind::LineTables,
                    true,
                ))
                .with_payload(ArtifactPayloadSpec::new(
                    ArtifactPayloadKind::Cubin,
                    &materialized.artifact.name,
                    materialized.artifact.bytes.as_deref().unwrap(),
                ))
                .with_entry(ArtifactEntrySpec::new(
                    "kernel_a",
                    ArtifactEntryKind::Kernel,
                ))
                .with_entry(ArtifactEntrySpec::new(
                    "helper",
                    ArtifactEntryKind::DeviceFunction,
                )),
        )
        .unwrap();
        let bundle = parse_artifact_blob(&blob).unwrap();

        assert_eq!(bundle.name, "demo");
        assert_eq!(bundle.target, "sm_90a");
        assert_eq!(
            bundle.payload(ArtifactPayloadKind::Cubin),
            Some(&b"final cubin"[..])
        );
        assert_eq!(bundle.payload(ArtifactPayloadKind::Ptx), None);
        assert!(!bundle.compile_options.fma_contraction_enabled());
        assert_eq!(
            bundle.compile_options.debug_policy(),
            oxide_artifacts::ArtifactDebugPolicy::LineTables
        );
        assert_eq!(bundle.entries.len(), 2);
        assert_eq!(
            bundle.entry("kernel_a").map(|entry| entry.kind),
            Some(ArtifactEntryKind::Kernel)
        );
        assert_eq!(
            bundle.entry("helper").map(|entry| entry.kind),
            Some(ArtifactEntryKind::DeviceFunction)
        );
    }

    #[test]
    fn direct_ptx_materialization_keeps_audit_path_and_cubin() {
        let cubin = b"final cubin".to_vec();

        let materialized =
            materialized_cubin_embedding("demo", cubin.clone(), Some(PathBuf::from("demo.ptx")));

        assert_eq!(
            materialized.ptx_audit_path.as_deref(),
            Some(Path::new("demo.ptx"))
        );
        assert_eq!(
            materialized.artifact.kind,
            device_codegen::DeviceCodegenArtifactKind::Cubin
        );
        assert_eq!(materialized.artifact.name, "demo.cubin");
        assert_eq!(materialized.artifact.bytes, Some(cubin));
    }

    #[test]
    fn non_nul_ptx_sidecar_preserves_exact_source_bytes() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let temp_dir = std::env::temp_dir().join(format!(
            "cuda-codegen-materialized-ptx-{}-{unique}",
            std::process::id()
        ));
        std::fs::create_dir_all(&temp_dir).unwrap();
        let ptx_path = temp_dir.join("demo.ptx");
        let ptx_source = b".version 8.7\n.visible .entry demo() { ret; }\n";

        write_materialized_ptx_sidecar(&ptx_path, ptx_source).unwrap();

        let sidecar = std::fs::read(&ptx_path).unwrap();
        assert_eq!(sidecar, ptx_source);
        assert_ne!(sidecar.last(), Some(&0));
        let _ = std::fs::remove_dir_all(temp_dir);
    }

    #[test]
    fn ordinary_ptx_keeps_legacy_default_bundle_header() {
        let blob = oxide_artifacts::build_artifact_blob(
            &oxide_artifacts::ArtifactBundleSpec::new("demo", "sm_90")
                .with_compile_options(embedded_compile_options(
                    false,
                    llvm_export::export::DebugKind::Full,
                    false,
                ))
                .with_payload(oxide_artifacts::ArtifactPayloadSpec::new(
                    oxide_artifacts::ArtifactPayloadKind::Ptx,
                    "demo.ptx",
                    b"ptx",
                )),
        )
        .unwrap();

        assert_eq!(&blob[..8], &oxide_artifacts::ARTIFACT_MAGIC);
        assert_eq!(u16::from_le_bytes([blob[8], blob[9]]), 1);
        let parsed = oxide_artifacts::parse_artifact_blob(&blob).unwrap();
        assert!(parsed.compile_options.fma_contraction_enabled());
        assert_eq!(
            parsed.compile_options.debug_policy(),
            oxide_artifacts::ArtifactDebugPolicy::None
        );
        assert_eq!(
            parsed.payload(oxide_artifacts::ArtifactPayloadKind::Ptx),
            Some(&b"ptx"[..])
        );
    }

    #[test]
    fn owner_anchor_placeholder_policy_matches_artifact_production() {
        use ArtifactAnchorPlaceholderKind::{SelectedTarget, UnselectedLegacy};

        assert_eq!(
            artifact_anchor_placeholder_kind(true, true, false, 0),
            Some(SelectedTarget)
        );
        assert_eq!(
            artifact_anchor_placeholder_kind(true, false, true, 1),
            Some(UnselectedLegacy)
        );
        assert_eq!(artifact_anchor_placeholder_kind(true, true, true, 1), None);
        assert_eq!(
            artifact_anchor_placeholder_kind(false, true, false, 0),
            None
        );
    }

    #[test]
    fn only_generic_kernel_exports_require_cgu_retention() {
        assert!(generic_kernel_exports_require_cgu_retention([
            "scale_TID_0123456789abcdef0123456789abcdef",
            "map_TID_fedcba9876543210fedcba9876543210",
        ]));
        assert!(!generic_kernel_exports_require_cgu_retention([
            "scale_TID_0123456789abcdef0123456789abcdef",
            "concrete",
        ]));
        assert!(!generic_kernel_exports_require_cgu_retention([]));
    }

    #[test]
    fn rustc_units_from_one_owner_have_distinct_output_names() {
        assert_eq!(
            rustc_unit_output_name("impulse_host", 0x1234),
            "impulse_host.0000000000001234"
        );
        assert_ne!(
            rustc_unit_output_name("impulse_host", 0x1234),
            rustc_unit_output_name("impulse_host", 0x5678)
        );
    }

    #[test]
    fn compiler_component_manifest_is_exact_and_revalidated() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "cuda-codegen-compiler-components-{}-{unique}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let rustc = root.join("rustc");
        let driver = root.join("librustc_driver.so");
        let llvm = root.join("libLLVM.so");
        std::fs::write(&rustc, b"rustc").unwrap();
        std::fs::write(&driver, b"driver-a").unwrap();
        std::fs::write(&llvm, b"llvm").unwrap();
        let manifest = format!(
            "rustc\t{}\t{}\nrustc-driver:test\t{}\t{}\nllvm:test\t{}\t{}\n",
            device_artifact_cache::file_sha256(&rustc).unwrap(),
            rustc.canonicalize().unwrap().display(),
            device_artifact_cache::file_sha256(&driver).unwrap(),
            driver.canonicalize().unwrap().display(),
            device_artifact_cache::file_sha256(&llvm).unwrap(),
            llvm.canonicalize().unwrap().display(),
        );
        let components = parse_compiler_component_provenance(&manifest).unwrap();
        verify_compiler_components(&components).unwrap();

        std::fs::write(&driver, b"driver-b").unwrap();
        assert!(verify_compiler_components(&components).is_err());
        assert!(parse_compiler_component_provenance("rustc\tnot-a-digest\t/tmp/rustc\n").is_err());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn llvm_toolchain_manifest_is_exact_and_revalidated() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "cuda-codegen-llvm-toolchain-components-{}-{unique}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let llc = root.join("llc");
        let opt = root.join("opt");
        let llvm_link = root.join("llvm-link");
        std::fs::write(&llc, b"llc-a").unwrap();
        std::fs::write(&opt, b"opt-a").unwrap();
        std::fs::write(&llvm_link, b"llvm-link-a").unwrap();
        let component = |label: &str, path: &Path| {
            format!(
                "{label}\t{}\t{}\n",
                device_artifact_cache::file_sha256(path).unwrap(),
                path.canonicalize().unwrap().display()
            )
        };
        let manifest = [
            component("llc", &llc),
            component("opt", &opt),
            component("llvm-link", &llvm_link),
        ]
        .concat();
        let components = parse_llvm_toolchain_component_provenance(&manifest).unwrap();
        verify_compiler_components(&components).unwrap();

        std::fs::write(&opt, b"opt-b").unwrap();
        assert!(verify_compiler_components(&components).is_err());

        let llc_only = component("llc", &llc);
        assert!(parse_llvm_toolchain_component_provenance(&llc_only).is_ok());
        assert!(parse_llvm_toolchain_component_provenance(&component("opt", &opt)).is_err());
        assert!(
            parse_llvm_toolchain_component_provenance(
                &[llc_only.clone(), component("llvm-as", &opt)].concat()
            )
            .is_err()
        );
        assert!(
            parse_llvm_toolchain_component_provenance(&[llc_only.clone(), llc_only].concat())
                .is_err()
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let llc_alias = root.join("llc-alias");
            symlink(&llc, &llc_alias).unwrap();
            let noncanonical_llc = component("llc", &llc_alias).replace(
                llc.canonicalize().unwrap().to_string_lossy().as_ref(),
                llc_alias.to_string_lossy().as_ref(),
            );
            assert!(parse_llvm_toolchain_component_provenance(&noncanonical_llc).is_err());
        }
        std::fs::remove_dir_all(root).unwrap();
    }
}
