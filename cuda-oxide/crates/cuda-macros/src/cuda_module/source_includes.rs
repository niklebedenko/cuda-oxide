/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Literal source fragments used by `#[cuda_module]`.

use quote::quote;
use std::path::{Path, PathBuf};
use syn::{Item, ItemMod, LitStr};

/// Expand literal item-level `include!` invocations while their source paths
/// are still available through the procedural-macro bridge.
///
/// Rust expands an attribute macro before the built-in `include!`, so launcher
/// discovery otherwise cannot see kernels in source fragments. Reading only a
/// literal path keeps the supported surface deterministic; generated paths
/// such as `concat!(env!("OUT_DIR"), ...)` remain ordinary Rust includes and
/// are intentionally not claimed as launcher-visible.
pub(super) fn expand_cuda_module_source_includes(module: &mut ItemMod) -> syn::Result<()> {
    let Some((_brace, items)) = module.content.as_mut() else {
        return Ok(());
    };
    let Some(source_file) = module.ident.span().unwrap().local_file() else {
        return Ok(());
    };
    let Some(source_dir) = source_file.parent() else {
        return Err(syn::Error::new_spanned(
            &module.ident,
            "cuda_module could not resolve the source directory for literal include! fragments",
        ));
    };
    expand_literal_item_includes(items, source_dir, &mut Vec::new())
}

fn expand_literal_item_includes(
    items: &mut Vec<Item>,
    source_dir: &Path,
    include_stack: &mut Vec<PathBuf>,
) -> syn::Result<()> {
    let mut expanded = Vec::with_capacity(items.len());
    for mut item in items.drain(..) {
        if let Item::Mod(item_mod) = &mut item
            && let Some((_brace, nested_items)) = item_mod.content.as_mut()
        {
            expand_literal_item_includes(nested_items, source_dir, include_stack)?;
        }

        let Item::Macro(item_macro) = &item else {
            expanded.push(item);
            continue;
        };
        if !item_macro.mac.path.is_ident("include") {
            expanded.push(item);
            continue;
        }
        let Ok(path_literal) = syn::parse2::<LitStr>(item_macro.mac.tokens.clone()) else {
            // Rust itself still expands generated/non-literal include paths.
            // The cuda_module documentation deliberately promises launcher
            // discovery only for one literal path.
            expanded.push(item);
            continue;
        };

        let requested = PathBuf::from(path_literal.value());
        let resolved = if requested.is_absolute() {
            requested
        } else {
            source_dir.join(requested)
        };
        let canonical = resolved.canonicalize().map_err(|error| {
            syn::Error::new_spanned(
                &path_literal,
                format!(
                    "cuda_module could not resolve included source `{}`: {error}",
                    resolved.display()
                ),
            )
        })?;
        if include_stack.contains(&canonical) {
            return Err(syn::Error::new_spanned(
                &path_literal,
                format!(
                    "cuda_module found a recursive include of `{}`",
                    canonical.display()
                ),
            ));
        }
        if proc_macro::is_available() {
            proc_macro::tracked::path(&canonical);
        }
        let source = std::fs::read_to_string(&canonical).map_err(|error| {
            syn::Error::new_spanned(
                &path_literal,
                format!(
                    "cuda_module could not read included source `{}`: {error}",
                    canonical.display()
                ),
            )
        })?;
        let mut file = syn::parse_file(&source).map_err(|error| {
            syn::Error::new_spanned(
                &path_literal,
                format!(
                    "cuda_module could not parse included source `{}`: {error}",
                    canonical.display()
                ),
            )
        })?;
        if !file.attrs.is_empty() {
            return Err(syn::Error::new_spanned(
                &path_literal,
                "cuda_module source fragments cannot begin with inner attributes; attach outer attributes to the included items instead",
            ));
        }

        include_stack.push(canonical.clone());
        let nested_source_dir = canonical
            .parent()
            .expect("canonical include path must have a parent");
        expand_literal_item_includes(&mut file.items, nested_source_dir, include_stack)?;
        include_stack.pop();

        if item_macro.attrs.is_empty() {
            expanded.extend(file.items);
        } else {
            for included_item in file.items {
                let attrs = &item_macro.attrs;
                expanded.push(syn::parse2(quote! { #(#attrs)* #included_item })?);
            }
        }
    }
    *items = expanded;
    Ok(())
}
