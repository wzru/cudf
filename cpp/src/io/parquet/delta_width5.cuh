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

// Keep this tuning constant private to the producer and consumer. The map has room for
// checkpoints for any supported setting, so changing the split count does not change its ABI.
constexpr uint32_t width5_split_segments = 16;
constexpr uint32_t width5_resident_warps_per_sm = 32;
static_assert(width5_split_segments == 2 || width5_split_segments == 4 ||
              width5_split_segments == 8 || width5_split_segments == 16);
static_assert(width5_split_segments - 1 <= page_nz_map::width5_checkpoint_capacity);

[[nodiscard]] CUDF_HOST_DEVICE constexpr uint32_t width5_complete_blocks(uint32_t value_count)
{
  return (value_count - 1) / width5_block_values;
}

[[nodiscard]] CUDF_HOST_DEVICE constexpr uint32_t width5_segment_boundary(uint32_t value_count,
                                                                          uint32_t segment)
{
  auto const blocks = (value_count - 2) / width5_block_values + 1;
  return blocks * segment / width5_split_segments;
}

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

[[nodiscard]] inline uint32_t width5_split_from(PageInfo const* pages,
                                                uint32_t page_count,
                                                uint32_t sm_count)
{
  auto const resident = sm_count * width5_resident_warps_per_sm;
  if (resident == 0 || page_count <= resident) { return page_count; }

  auto const from = page_count - resident;
  for (uint32_t p = from; p < page_count; ++p) {
    if (can_hold_width5_page(pages[p]) &&
        width5_complete_blocks(static_cast<uint32_t>(pages[p].num_input_values)) >=
          width5_split_segments) {
      return from;
    }
  }
  return page_count;
}

}  // namespace cudf::io::parquet::detail
