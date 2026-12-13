// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cuda_core::DeviceCopy;

// This enum has no zero discriminant, so `DeviceBuffer::zeroed::<Tag>` would
// create an invalid value.
#[derive(Copy, Clone, DeviceCopy)]
#[repr(u8)]
enum Tag {
    A = 1,
    B = 2,
}

fn main() {
    let _ = Tag::A;
}
