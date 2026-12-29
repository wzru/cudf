/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda/std/cstring>
#include <cuda_runtime.h>

#include <cstdint>

namespace cudf::io::parquet::detail::stream_seek {

// Pack the high bits of the four zero-byte tests into a nibble in address order.
__device__ inline uint32_t zero_mask(uint32_t word)
{
  auto const high = ~(((word & 0x7f7f7f7fU) + 0x7f7f7f7fU) | word | 0x7f7f7f7fU);
  return (high * 0x00204081U) >> 28;
}

/**
 * @brief Look for a possible little-endian length in [1, 255] starting in [begin, end).
 *
 * This is only a guess. Payloads can contain the same pattern and real lengths may
 * be zero or wider. The block must validate an unbroken chain starting at byte zero.
 */
__device__ inline uint32_t seek_first(uint8_t const* data,
                                      uint32_t bytes,
                                      uint32_t begin,
                                      uint32_t end)
{
  if (begin >= end || bytes < 4 || begin > bytes - 4) { return bytes; }
  if (begin == 0) { return 0; }

  // Segment starts are multiples of 16. Track the last byte of the candidate prefix
  // so that three bits carried from the previous vector suffice across boundaries.
  auto const lead   = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(data) & 15);
  auto const lower  = begin + lead + 3;
  auto const upper  = min(end - 1, bytes - 4) + lead + 3;
  uint32_t previous = 0;
  for (auto cursor = begin; cursor <= upper; cursor += 16) {
    auto const offset = cursor - lead;  // begin >= 16 here
    uint32_t zeros    = 0;
    if (bytes - offset >= 16) {
      // data + offset is aligned even when the first page byte is not.
      uint4 raw;
      asm("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
          : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
          : "l"(data + offset));
      zeros = zero_mask(raw.x) | (zero_mask(raw.y) << 4) | (zero_mask(raw.z) << 8) |
              (zero_mask(raw.w) << 12);
    } else {
      // Build the mask directly for the partial vector. No page padding is required.
      // Only the final vector can be partial. Keep its byte loads from inflating register use.
#pragma unroll 1
      for (uint32_t i = 0; i < bytes - offset; ++i) {
        zeros |= static_cast<uint32_t>(data[offset + i] == 0) << i;
      }
    }
    auto const bits = (zeros << 3) | previous;
    auto candidates = ((bits >> 1) & (bits >> 2) & (bits >> 3) & ~bits) & 0xffffU;
    if (cursor < lower) { candidates &= 0xffffU << (lower - cursor); }
    if (upper - cursor < 15) { candidates &= (1U << (upper - cursor + 1)) - 1; }
    if (candidates) { return offset + __ffs(candidates) - 1 - 3; }
    previous = zeros >> 13;
  }
  return bytes;
}

template <bool Prefetch>
__device__ inline uint32_t load_word(uint8_t const* ptr)
{
  uint32_t word;
#if __CUDA_ARCH__ >= 750
  if constexpr (Prefetch) {
    asm("ld.global.nc.L2::256B.u32 %0, [%1];" : "=r"(word) : "l"(ptr));
    return word;
  }
#endif
  asm("ld.global.nc.u32 %0, [%1];" : "=r"(word) : "l"(ptr));
  return word;
}

template <bool Prefetch>
__device__ inline uint32_t read_length(uint8_t const* data, uint32_t bytes, uint32_t pos)
{
  auto const shift = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(data + pos) & 3);
  if (pos < shift || bytes - pos + shift < 8) {
    uint32_t length;
    cuda::std::memcpy(&length, data + pos, sizeof(length));
    return length;
  }
  auto const aligned = data + (pos - shift);
  auto const lo      = load_word<Prefetch>(aligned);
  if (shift == 0) { return lo; }
  return __funnelshift_r(lo, load_word<Prefetch>(aligned + 4), shift * 8);
}

/**
 * @brief Decode one page per block. Return false uniformly to restart with the warp reader.
 *
 * Each thread follows length prefixes starting in its segment, even when the last
 * string crosses one or more segments. Only validated tiles may write output.
 */
template <int Threads, int Segment, int Capacity, bool Prefetch>
__device__ inline bool decode(uint8_t const* data, uint32_t bytes, uint32_t rows, uint32_t* output)
{
  static_assert(Threads % 32 == 0 && Segment % 16 == 0);
  constexpr uint32_t tile_bytes = Threads * Segment;
  constexpr uint32_t mask       = 0xffffffffU;
  __shared__ uint32_t offsets[Capacity * Threads];
  __shared__ uint32_t warp_counts[Threads / 32], warp_ends[Threads / 32];
  auto const thread  = threadIdx.x;
  auto const lane    = thread % 32;
  auto const warp    = thread / 32;
  uint32_t row_carry = 0, end_carry = 0;
  // Page byte counts are signed 32-bit, leaving headroom for the last partial tile.
  for (uint32_t tile = 0; tile < bytes; tile += tile_bytes) {
    auto const begin  = tile + thread * Segment;
    auto const end    = min(begin + Segment, bytes);
    auto const first  = seek_first(data, bytes, begin, end);
    uint32_t position = first, count = 0;
    bool failed = false;
    while (position < end) {
      if (count == Capacity || bytes - position < 4) {
        failed = true;
        break;
      }
      auto const length  = read_length<Prefetch>(data, bytes, position);
      auto const payload = position + 4;
      if (length > bytes - payload) {
        failed = true;
        break;
      }
      offsets[count++ * Threads + thread] = payload;
      position                            = payload + length;
    }

    // Scan counts and propagate the last nonempty segment's end over empty lanes.
    uint32_t inclusive = count, last = count ? position : 0;
#pragma unroll
    for (int delta = 1; delta < 32; delta <<= 1) {
      auto const prior_count = __shfl_up_sync(mask, inclusive, delta);
      auto const prior_end   = __shfl_up_sync(mask, last, delta);
      if (lane >= delta) {
        inclusive += prior_count;
        if (!last) { last = prior_end; }
      }
    }
    auto const local_previous = __shfl_up_sync(mask, last, 1);
    if (lane == 31) {
      warp_counts[warp] = inclusive;
      warp_ends[warp]   = last;
    }
    __syncthreads();
    uint32_t prefix = inclusive - count, previous_warp_end = end_carry;
    uint32_t total = 0, final_end = end_carry;
#pragma unroll
    for (int w = 0; w < Threads / 32; ++w) {
      total += warp_counts[w];
      if (warp_ends[w]) { final_end = warp_ends[w]; }
      if (w < warp) {
        prefix += warp_counts[w];
        previous_warp_end = final_end;
      }
    }
    auto const previous = lane && local_previous ? local_previous : previous_warp_end;
    // A missed or spurious prefix breaks continuity, or leaves the tile short.
    if (!__syncthreads_and(!failed && (!count || first == previous) && total <= rows - row_carry &&
                           final_end >= min(tile + tile_bytes, bytes))) {
      return false;
    }

    // Reuse the strided scratch space to pack the tile for coalesced stores.
    uint32_t values[Capacity];
#pragma unroll
    for (int i = 0; i < Capacity; ++i) {
      values[i] = i < count ? offsets[i * Threads + thread] : 0;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < Capacity; ++i) {
      if (i < count) { offsets[prefix + i] = values[i]; }
    }
    __syncthreads();
    auto* const base = output + row_carry;
    auto const head =
      min(total, (0U - static_cast<uint32_t>(reinterpret_cast<uintptr_t>(base) / 4)) & 7U);
    if (thread < head) { base[thread] = offsets[thread]; }
    for (auto i = head + thread; i < total; i += Threads) {
      base[i] = offsets[i];
    }
    // A later tile can fail. Order earlier writes before the warp restarts the page.
    __syncthreads();
    row_carry += total;
    end_carry = final_end;
  }
  if (row_carry != rows || end_carry != bytes) { return false; }
  if (thread == 0) { output[rows] = bytes + 4; }
  return true;
}
}  // namespace cudf::io::parquet::detail::stream_seek
