// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cuda_device::{cuda_module, kernel};

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    pub fn no_op() {}
}

#[test]
fn plain_cargo_from_modules_links_without_an_artifact_anchor() {
    let result = kernels::from_modules(std::hint::black_box(Vec::new()));
    let error = cuda_core::DriverError(cuda_core::sys::cudaError_enum_CUDA_ERROR_INVALID_VALUE);
    assert_eq!(result.err(), Some(error));
}
