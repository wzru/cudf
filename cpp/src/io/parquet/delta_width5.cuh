/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "parquet_gpu.hpp"

namespace cudf::io::parquet::detail {

constexpr uint32_t width5_bits             = 5;
constexpr uint32_t width5_block_values     = 256;
constexpr uint32_t width5_miniblocks       = 4;
constexpr uint32_t width5_miniblock_values = width5_block_values / width5_miniblocks;
constexpr uint32_t width5_header_bytes     = 1 + width5_miniblocks;
constexpr uint32_t width5_block_bytes = width5_header_bytes + width5_block_values * width5_bits / 8;
constexpr int32_t width5_max_page_bytes = 14 * 1024;

[[nodiscard]] CUDF_HOST_DEVICE constexpr bool can_hold_width5_page(PageInfo const& page)
{
  if (!page.has_nz_map(nz_map_kind::DELTA_FLAT) || page.encoding != Encoding::DELTA_BINARY_PACKED ||
      page.kernel_mask != decode_kernel_mask::DELTA_BINARY ||
      (page.flags & PAGEINFO_FLAGS_DICTIONARY) != 0 || page.num_input_values <= 256 ||
      page.uncompressed_page_size <= 0 || page.uncompressed_page_size > width5_max_page_bytes) {
    return false;
  }
  auto const blocks = (static_cast<uint32_t>(page.num_input_values) - 1) / width5_block_values;
  return blocks * width5_block_bytes + 4 < static_cast<uint32_t>(page.uncompressed_page_size);
}

}  // namespace cudf::io::parquet::detail
