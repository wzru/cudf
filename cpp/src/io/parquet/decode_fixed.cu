/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "page_data.cuh"
#include "page_decode.cuh"
#include "page_state_composed.cuh"
#include "page_string_utils.cuh"
#include "parquet_gpu.hpp"
#include "rle_stream.cuh"

#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/cuda.hpp>

#include <cooperative_groups.h>
#include <cuda/cmath>
#include <cuda/std/algorithm.max.h>
#include <cuda/std/bit>
#include <cuda/std/cstring>
#include <cuda/std/iterator>
#include <cuda/std/memory>

namespace cudf::io::parquet::detail {

namespace {

// Unlike cub's algorithm, this provides warp-wide and block-wide results simultaneously.
// Also, this provides the ability to compute warp_bits & lane_mask manually, which we need for
// lists.
struct block_scan_results {
  uint32_t warp_bits;
  int thread_count_within_warp;
  int warp_count;

  int thread_count_within_block;
  int block_count;
};

template <int decode_block_size>
using block_scan_temp_storage = int[decode_block_size / cudf::detail::warp_size];

// Similar to CUB, must __syncthreads() after calling if reusing temp_storage
template <int decode_block_size>
__device__ inline static void scan_block_exclusive_sum(
  int thread_bit,
  block_scan_results& results,
  block_scan_temp_storage<decode_block_size>& temp_storage)
{
  int const t              = threadIdx.x;
  int const warp_index     = t / cudf::detail::warp_size;
  int const warp_lane      = t % cudf::detail::warp_size;
  uint32_t const lane_mask = (uint32_t(1) << warp_lane) - 1;

  uint32_t warp_bits = ballot(thread_bit);
  scan_block_exclusive_sum<decode_block_size>(
    warp_bits, warp_lane, warp_index, lane_mask, results, temp_storage);
}

// Similar to CUB, must __syncthreads() after calling if reusing temp_storage
template <int decode_block_size>
__device__ static void scan_block_exclusive_sum(
  uint32_t warp_bits,
  int warp_lane,
  int warp_index,
  uint32_t lane_mask,
  block_scan_results& results,
  block_scan_temp_storage<decode_block_size>& temp_storage)
{
  // Compute # warps
  constexpr int num_warps = decode_block_size / cudf::detail::warp_size;

  // Compute the warp-wide results
  results.warp_bits                = warp_bits;
  results.warp_count               = __popc(results.warp_bits);
  results.thread_count_within_warp = __popc(results.warp_bits & lane_mask);

  // Share the warp counts amongst the block threads
  if (warp_lane == 0) { temp_storage[warp_index] = results.warp_count; }
  __syncthreads();  // Sync to share counts between threads/warps

  // Compute block-wide results
  results.block_count               = 0;
  results.thread_count_within_block = results.thread_count_within_warp;
  for (int warp_idx = 0; warp_idx < num_warps; ++warp_idx) {
    results.block_count += temp_storage[warp_idx];
    if (warp_idx < warp_index) { results.thread_count_within_block += temp_storage[warp_idx]; }
  }
}

/**
 * @brief Write a batch of decoded dictionary indices directly as INT32 output values.
 *
 * Used by the Parquet-dict → DICTIONARY32 transcode path: instead of materializing the dictionary
 * keys, the per-row dictionary indices are emitted verbatim as the INT32 indices child of the
 * output DICTIONARY32 column.
 *
 * @tparam block_size Number of threads per block
 * @tparam has_lists_t Whether the column has a list (repetition) level
 * @tparam copy_mode_t Whether destination positions are direct or indirect (nz_idx) mapped
 * @tparam state_buf Page state buffer type providing the decoded dictionary indices
 * @param s Page decode state for the current page
 * @param sb Page state buffers holding the decoded dictionary indices
 * @param start First value position (within the page) to write in this batch
 * @param end One-past-the-last value position to write in this batch
 * @param t Thread index within the block
 */
template <int block_size, bool has_lists_t, copy_mode copy_mode_t, typename state_buf>
__device__ void decode_dict_indices_as_int32(
  auto* s, state_buf* const sb, int start, int end, int t)
{
  constexpr int num_warps      = block_size / cudf::detail::warp_size;
  constexpr int max_batch_size = num_warps * cudf::detail::warp_size;

  int const leaf_level_index = s->setup.col.max_nesting_depth - 1;
  auto const data_out        = s->nesting.nesting_info[leaf_level_index].data_out;

  int const skipped_leaf_values = s->setup.page.skipped_leaf_values;

  int pos = start;
  while (pos < end) {
    int const batch_size = min(max_batch_size, end - pos);
    int const target_pos = pos + batch_size;
    int const thread_pos = pos + t;

    int const dst_pos = [&]() {
      if constexpr (copy_mode_t == copy_mode::DIRECT) {
        return thread_pos - s->setup.first_row;
      } else {
        int dst_pos = sb->nz_idx[rolling_index<state_buf::nz_buf_size>(thread_pos)];
        if constexpr (!has_lists_t) { dst_pos -= s->setup.first_row; }
        return dst_pos;
      }
    }();

    if (thread_pos < target_pos && dst_pos >= 0) {
      int const src_pos = [&]() {
        if constexpr (has_lists_t) { return thread_pos + skipped_leaf_values; }
        return thread_pos;
      }();

      auto* dst           = reinterpret_cast<int32_t*>(data_out) + dst_pos;
      auto const num_keys = static_cast<uint32_t>(s->stream.dict_size / sizeof(string_index_pair));
      auto const idx      = sb->dict_idx[rolling_index<state_buf::dict_buf_size>(src_pos)];
      if (idx >= num_keys) {
        s->set_error_code(decode_error::DATA_STREAM_OVERRUN);
      } else {
        *dst = idx;
      }
    }

    pos += batch_size;
    __syncthreads();
  }
}

template <int block_size, bool has_lists_t, copy_mode copy_mode_t, typename state_buf>
__device__ void decode_fixed_width_values(auto* s, state_buf* const sb, int start, int end, int t)
{
  constexpr int num_warps      = block_size / cudf::detail::warp_size;
  constexpr int max_batch_size = num_warps * cudf::detail::warp_size;

  // nesting level that is storing actual leaf values
  int const leaf_level_index = s->setup.col.max_nesting_depth - 1;
  auto const data_out        = s->nesting.nesting_info[leaf_level_index].data_out;

  Type const dtype         = s->setup.col.physical_type;
  uint32_t const dtype_len = s->output_cvt.dtype_len;

  int const skipped_leaf_values = s->setup.page.skipped_leaf_values;

  // decode values
  int thread_pos = start + t;
  while (thread_pos < end) {
    // Index from value buffer (doesn't include nulls) to final array (has gaps for nulls)
    int const dst_pos = [&]() {
      if constexpr (copy_mode_t == copy_mode::DIRECT) {
        return thread_pos - s->setup.first_row;
      } else {
        int dst_pos = sb->nz_idx[rolling_index<state_buf::nz_buf_size>(thread_pos)];
        if constexpr (!has_lists_t) { dst_pos -= s->setup.first_row; }
        return dst_pos;
      }
    }();

    // nesting level that is storing actual leaf values

    // src_pos represents the logical row position we want to read from. But in the case of
    // nested hierarchies (lists), there is no 1:1 mapping of rows to values. So src_pos
    // has to take into account the # of values we have to skip in the page to get to the
    // desired logical row.  For flat hierarchies, skipped_leaf_values will always be 0.
    int const src_pos = [&]() {
      if constexpr (has_lists_t) { return thread_pos + skipped_leaf_values; }
      return thread_pos;
    }();

    void* const dst = data_out + (static_cast<size_t>(dst_pos) * dtype_len);

    if (s->setup.col.logical_type.has_value() &&
        s->setup.col.logical_type->type == LogicalType::DECIMAL) {
      read_fixed_width_decimal(s, sb, src_pos, dst);
    } else if (dtype == Type::BOOLEAN) {
      read_boolean(sb, src_pos, static_cast<uint8_t*>(dst));
    } else if (dtype == Type::INT96) {
      read_int96_timestamp(s, sb, src_pos, static_cast<int64_t*>(dst));
    } else if (dtype_len == 8) {
      if (s->output_cvt.dtype_len_in == 4) {
        // Reading INT32 TIME_MILLIS into 64-bit DURATION_MILLISECONDS
        // TIME_MILLIS is the only duration type stored as int32:
        // https://github.com/apache/parquet-format/blob/master/LogicalTypes.md#deprecated-time-convertedtype
        auto const dst_ptr = static_cast<uint32_t*>(dst);
        read_fixed_width_value_fast(s, sb, src_pos, dst_ptr);
        // zero out most significant bytes
        cuda::std::memset(dst_ptr + 1, 0, sizeof(int32_t));
      } else if (s->output_cvt.ts_scale) {
        read_int64_timestamp(s, sb, src_pos, static_cast<int64_t*>(dst));
      } else {
        read_fixed_width_value_fast(s, sb, src_pos, static_cast<uint2*>(dst));
      }
    } else if (dtype_len == 4) {
      read_fixed_width_value_fast(s, sb, src_pos, static_cast<uint32_t*>(dst));
    } else {
      read_nbyte_fixed_width_value(s, sb, src_pos, static_cast<uint8_t*>(dst), dtype_len);
    }

    thread_pos += max_batch_size;
  }
}

template <int block_size, bool has_lists_t, copy_mode copy_mode_t, typename state_buf>
__device__ inline void decode_fixed_width_split_values(
  auto* s, state_buf* const sb, int start, int end, int t)
{
  using cudf::detail::warp_size;
  constexpr int num_warps      = block_size / warp_size;
  constexpr int max_batch_size = num_warps * warp_size;

  // nesting level that is storing actual leaf values
  int const leaf_level_index = s->setup.col.max_nesting_depth - 1;
  auto const data_out        = s->nesting.nesting_info[leaf_level_index].data_out;

  auto const data_len = cuda::std::distance(s->stream.data_start, s->stream.data_end);

  int const skipped_leaf_values = s->setup.page.skipped_leaf_values;

  // Check malformed BYTE_STREAM_SPLIT pages. Values decoded in this batch must be within the data
  // stream, which is empty for pages without non-null values.
  auto const end_value_pos = end + (has_lists_t ? skipped_leaf_values : 0);
  if (s->output_cvt.dtype_len_in <= 0 or
      (start < end and end_value_pos > data_len / s->output_cvt.dtype_len_in)) {
    if (t == 0) { s->set_error_code(decode_error::INVALID_BYTE_STREAM_SPLIT_SIZE); }
    return;
  }

  auto const num_values = data_len / s->output_cvt.dtype_len_in;

  // decode values
  int thread_pos = start + t;
  while (thread_pos < end) {
    // Index from value buffer (doesn't include nulls) to final array (has gaps for nulls)
    int const dst_pos = [&]() {
      if constexpr (copy_mode_t == copy_mode::DIRECT) {
        return thread_pos - s->setup.first_row;
      } else {
        int dst_pos = sb->nz_idx[rolling_index<state_buf::nz_buf_size>(thread_pos)];
        if constexpr (!has_lists_t) { dst_pos -= s->setup.first_row; }
        return dst_pos;
      }
    }();

    // src_pos represents the logical row position we want to read from. But in the case of
    // nested hierarchies (lists), there is no 1:1 mapping of rows to values. So src_pos
    // has to take into account the # of values we have to skip in the page to get to the
    // desired logical row.  For flat hierarchies, skipped_leaf_values will always be 0.
    int const src_pos = [&]() {
      if constexpr (has_lists_t) {
        return thread_pos + skipped_leaf_values;
      } else {
        return thread_pos;
      }
    }();

    uint32_t const dtype_len = s->output_cvt.dtype_len;
    uint8_t const* const src = s->stream.data_start + src_pos;
    uint8_t* const dst       = data_out + static_cast<size_t>(dst_pos) * dtype_len;
    auto const is_decimal    = s->setup.col.logical_type.has_value() and
                            s->setup.col.logical_type->type == LogicalType::DECIMAL;

    // Note: non-decimal FIXED_LEN_BYTE_ARRAY will be handled in the string reader
    if (is_decimal) {
      read_byte_stream_split_decimal(s, src, num_values, dst);
    } else if (dtype_len == 8) {
      if (s->output_cvt.dtype_len_in == 4) {
        // Reading INT32 TIME_MILLIS into 64-bit DURATION_MILLISECONDS
        // TIME_MILLIS is the only duration type stored as int32:
        // https://github.com/apache/parquet-format/blob/master/LogicalTypes.md#deprecated-time-convertedtype
        gpuOutputByteStreamSplit<int32_t>(dst, src, num_values);
        // zero out most significant bytes
        cuda::std::memset(dst + sizeof(int32_t), 0, sizeof(int32_t));
      } else if (s->output_cvt.ts_scale) {
        if (gpuOutputSplitInt64Timestamp(reinterpret_cast<int64_t*>(dst),
                                         src,
                                         num_values,
                                         s->output_cvt.ts_scale,
                                         s->setup.col.ts_overflow_policy)) {
          s->set_error_code(decode_error::TIMESTAMP_OVERFLOW);
        }
      } else {
        gpuOutputByteStreamSplit<int64_t>(dst, src, num_values);
      }
    } else if (dtype_len == 4) {
      gpuOutputByteStreamSplit<int32_t>(dst, src, num_values);
    } else if (s->output_cvt.dtype_len_in == sizeof(int32_t)) {
      // 8- and 16-bit integers are stored as INT32, so keep the low-order bytes of each value,
      // which are in the first byte streams
      if (dtype_len == sizeof(int16_t)) {
        gpuOutputByteStreamSplit<int16_t>(dst, src, num_values);
      } else if (dtype_len == sizeof(int8_t)) {
        gpuOutputByteStreamSplit<int8_t>(dst, src, num_values);
      } else {
        s->set_error_code(decode_error::UNSUPPORTED_ENCODING);
      }
    } else {
      s->set_error_code(decode_error::UNSUPPORTED_ENCODING);
    }

    thread_pos += max_batch_size;
  }
}

/**
 * @brief Skip validity and row indices for non-list types
 *
 * @tparam decode_block_size Size of the thread block
 * @tparam level_t Definition level type
 *
 * @param target_value_count The target value count to process
 * @param s Pointer to page state
 * @param def Pointer to the definition levels
 * @param is_nested Whether the column is nested
 * @param t Thread index
 *
 * @return Maximum depth valid count after skipping
 */
template <int decode_block_size, typename level_t>
__device__ int skip_validity_and_row_indices_nonlist(
  int32_t target_value_count, auto* s, level_t const* const def, bool is_nested, int t)
{
  int const max_def_level =
    is_nested ? s->nesting.nesting_info[s->setup.col.max_nesting_depth - 1].max_def_level : 1;

  int max_depth_valid_count = 0;
  int value_count           = 0;
  while (value_count < target_value_count) {
    int const batch_size = min(decode_block_size, target_value_count - value_count);

    // definition level
    int const is_valid = (t >= batch_size) ? 0 : ((def[value_count + t] >= max_def_level) ? 1 : 0);

    // thread and block validity count
    using block_scan = cub::BlockScan<int, decode_block_size>;
    __shared__ typename block_scan::TempStorage scan_storage;
    int thread_valid_count = 0, block_valid_count = 0;
    block_scan(scan_storage).ExclusiveSum(is_valid, thread_valid_count, block_valid_count);

    value_count += batch_size;
    max_depth_valid_count += block_valid_count;

    // Required before the next iteration reuses `scan_storage`: CUB needs a barrier between the
    // last read of a collective's TempStorage and its reuse.
    __syncthreads();
  }  // end loop

  return max_depth_valid_count;
}

/**
 * @brief Update validity and row indices for nested types
 *
 * @tparam decode_block_size Size of the thread block
 * @tparam level_t Definition level type
 * @tparam state_buf State buffer type
 *
 * @param target_value_count The target value count to process
 * @param s Pointer to  page state
 * @param sb Pointer to  state buffer
 * @param def Pointer to the definition levels
 * @param t Thread index
 *
 * @return Maximum depth valid count after processing
 */
template <int decode_block_size, typename level_t, typename state_buf>
__device__ int update_validity_and_row_indices_nested(
  int32_t target_value_count, auto* s, state_buf* sb, level_t const* const def, int t)
{
  constexpr int num_warps      = decode_block_size / cudf::detail::warp_size;
  constexpr int max_batch_size = num_warps * cudf::detail::warp_size;

  // how many (input) values we've processed in the page so far
  int value_count = s->progress.input_value_count;

  // cap by last row so that we don't process any rows past what we want to output.
  int const first_row                 = s->setup.first_row;
  int const last_row                  = first_row + s->setup.num_rows;
  int const capped_target_value_count = min(target_value_count, last_row);

  int const max_depth       = s->setup.col.max_nesting_depth - 1;
  auto& max_depth_ni        = s->nesting.nesting_info[max_depth];
  int max_depth_valid_count = max_depth_ni.valid_count;

  __syncthreads();

  while (value_count < capped_target_value_count) {
    int const batch_size = min(max_batch_size, capped_target_value_count - value_count);

    // definition level
    int const def_level = (t >= batch_size) ? -1 : def[value_count + t];

    int const thread_value_count = t;
    int const block_value_count  = batch_size;

    // compute our row index, whether we're in row bounds, and validity
    // This ASSUMES that s->progress.row_index_lower_bound is always -1!
    // Its purpose is to handle rows than span page boundaries, which only happen for lists.
    int const row_index                     = thread_value_count + value_count;
    int const in_row_bounds                 = (row_index < last_row);
    bool const in_write_row_bounds          = in_row_bounds && (row_index >= first_row);
    uint32_t const in_write_row_bounds_mask = ballot(in_write_row_bounds);
    // NOTE: The below CANNOT be std::countr_zero(), because for zero start must be 0 not 32
    int const write_start = __ffs(in_write_row_bounds_mask) - 1;  // first bit in the warp to store

    // iterate by depth
    for (int d_idx = 0; d_idx <= max_depth; d_idx++) {
      auto& ni = s->nesting.nesting_info[d_idx];

      int const is_valid = ((def_level >= ni.max_def_level) && in_row_bounds) ? 1 : 0;

      // thread and block validity count
      using block_scan = cub::BlockScan<int, decode_block_size>;
      __shared__ typename block_scan::TempStorage scan_storage;
      int thread_valid_count, block_valid_count;
      block_scan(scan_storage).ExclusiveSum(is_valid, thread_valid_count, block_valid_count);

      // validity is processed per-warp
      //
      // nested schemas always read and write to the same bounds (that is, read and write
      // positions are already pre-bounded by first_row/num_rows). flat schemas will start reading
      // at the first value, even if that is before first_row, because we cannot trivially jump to
      // the correct position to start reading. since we are about to write the validity vector
      // here we need to adjust our computed mask to take into account the write row bounds.
      if (ni.valid_map != nullptr) {
        uint32_t const warp_validity_mask = ballot(is_valid);
        // lane 0 from each warp writes out validity
        if ((write_start >= 0) && ((t % cudf::detail::warp_size) == 0)) {
          int const valid_map_offset = ni.valid_map_offset;
          int const vindex     = value_count + thread_value_count;  // absolute input value index
          int const bit_offset = (valid_map_offset + vindex + write_start) -
                                 first_row;  // absolute bit offset into the output validity map
          int const write_end = cudf::detail::warp_size -
                                __clz(in_write_row_bounds_mask);  // last bit in the warp to store
          int const bit_count = write_end - write_start;

          store_validity(bit_offset, ni.valid_map, warp_validity_mask >> write_start, bit_count);
        }
      }

      if (t == 0) { ni.null_count += (block_value_count - block_valid_count); }

      // if this is valid and we're at the leaf, output dst_pos
      if (d_idx == max_depth) {
        if (is_valid) {
          int const dst_pos = value_count + thread_value_count;
          int const src_pos = max_depth_valid_count + thread_valid_count;

          sb->nz_idx[rolling_index<state_buf::nz_buf_size>(src_pos)] = dst_pos;
        }
        // update stuff
        max_depth_valid_count += block_valid_count;
      }

      // Required before `scan_storage` is reused: CUB needs a barrier between the last read of a
      // collective's TempStorage and its reuse. At the end of the depth loop it also covers the
      // enclosing value loop's back edge, since the depth loop always runs at least once.
      __syncthreads();
    }  // end depth loop

    value_count += block_value_count;
  }  // end loop

  if (t == 0) {
    // update valid value count for decoding and total # of values we've processed
    max_depth_ni.valid_count      = max_depth_valid_count;
    max_depth_ni.value_count      = value_count;  // Needed AT LEAST for strings!
    s->progress.nz_count          = max_depth_valid_count;
    s->progress.input_value_count = value_count;
    s->progress.input_row_count   = value_count;
  }

  return max_depth_valid_count;
}

/**
 * @brief Update validity and row indices for flat types
 *
 * @tparam decode_block_size Size of the thread block
 * @tparam level_t Definition level type
 * @tparam state_buf State buffer type
 *
 * @param target_value_count The target value count to process
 * @param s Pointer to  page state
 * @param sb Pointer to  state buffer
 * @param def Pointer to the definition levels
 * @param t Thread index
 *
 * @return Maximum depth valid count after processing
 */
template <int decode_block_size, typename level_t, typename state_buf>
__device__ int update_validity_and_row_indices_flat(
  int32_t target_value_count, auto* s, state_buf* sb, level_t const* const def, int t)
{
  constexpr int num_warps      = decode_block_size / cudf::detail::warp_size;
  constexpr int max_batch_size = num_warps * cudf::detail::warp_size;

  auto& ni = s->nesting.nesting_info[0];

  // how many (input) values we've processed in the page so far
  int value_count = s->progress.input_value_count;
  int valid_count = ni.valid_count;

  // cap by last row so that we don't process any rows past what we want to output.
  int const first_row                 = s->setup.first_row;
  int const last_row                  = first_row + s->setup.num_rows;
  int const capped_target_value_count = min(target_value_count, last_row);

  int const valid_map_offset = ni.valid_map_offset;

  __syncthreads();

  while (value_count < capped_target_value_count) {
    int const batch_size = min(max_batch_size, capped_target_value_count - value_count);

    int const thread_value_count = t;
    int const block_value_count  = batch_size;

    // compute our row index, whether we're in row bounds, and validity
    // This ASSUMES that s->progress.row_index_lower_bound is always -1!
    // Its purpose is to handle rows than span page boundaries, which only happen for lists.
    int const row_index     = thread_value_count + value_count;
    int const in_row_bounds = (row_index < last_row);

    // use definition level & row bounds to determine if is valid
    int const is_valid =
      ((t >= batch_size) || !in_row_bounds) ? 0 : ((def[value_count + t] > 0) ? 1 : 0);

    // thread and block validity count
    using block_scan = cub::BlockScan<int, decode_block_size>;
    __shared__ typename block_scan::TempStorage scan_storage;
    int thread_valid_count, block_valid_count;
    block_scan(scan_storage).ExclusiveSum(is_valid, thread_valid_count, block_valid_count);
    uint32_t const warp_validity_mask = ballot(is_valid);

    // validity is processed per-warp
    //
    // nested schemas always read and write to the same bounds (that is, read and write
    // positions are already pre-bounded by first_row/num_rows). flat schemas will start reading
    // at the first value, even if that is before first_row, because we cannot trivially jump to
    // the correct position to start reading. since we are about to write the validity vector
    // here we need to adjust our computed mask to take into account the write row bounds.
    bool const in_write_row_bounds     = in_row_bounds && (row_index >= first_row);
    int const in_write_row_bounds_mask = ballot(in_write_row_bounds);
    // NOTE: The below CANNOT be std::countr_zero(), because for zero start must be 0 not 32
    int const write_start = __ffs(in_write_row_bounds_mask) - 1;  // first bit in the warp to store
    // lane 0 from each warp writes out validity
    if ((write_start >= 0) && ((t % cudf::detail::warp_size) == 0)) {
      int const vindex     = value_count + thread_value_count;  // absolute input value index
      int const bit_offset = (valid_map_offset + vindex + write_start) -
                             first_row;  // absolute bit offset into the output validity map
      int const write_end =
        cudf::detail::warp_size - __clz(in_write_row_bounds_mask);  // last bit in the warp to store
      int const bit_count = write_end - write_start;

      store_validity(bit_offset, ni.valid_map, warp_validity_mask >> write_start, bit_count);
    }

    if (t == 0) { ni.null_count += block_value_count - block_valid_count; }

    // output offset
    if (is_valid) {
      int const dst_pos = value_count + thread_value_count;
      int const src_pos = valid_count + thread_valid_count;

      sb->nz_idx[rolling_index<state_buf::nz_buf_size>(src_pos)] = dst_pos;
    }

    // update stuff
    value_count += block_value_count;
    valid_count += block_valid_count;

    // Required before the next iteration reuses `scan_storage`: CUB needs a barrier between the
    // last read of a collective's TempStorage and its reuse.
    __syncthreads();
  }

  if (t == 0) {
    // update valid value count for decoding and total # of values we've processed
    ni.valid_count                = valid_count;
    ni.value_count                = value_count;
    s->progress.nz_count          = valid_count;
    s->progress.input_value_count = value_count;
    s->progress.input_row_count   = value_count;
  }

  return valid_count;
}

// Keep natural loads and interior covering loads, but never require a padded dictionary.
template <typename T>
__device__ __forceinline__ T compact_dictionary_entry(uint8_t const* dict,
                                                      uint32_t entries,
                                                      uint32_t index)
{
  if (index >= entries) { return T{}; }
  auto const addr = reinterpret_cast<size_t>(dict);
  if ((addr & (alignof(T) - 1)) == 0) { return reinterpret_cast<T const*>(dict)[index]; }

  uint32_t const skew = addr & 3u;
  auto const entry    = dict + index * sizeof(T);
  if constexpr (sizeof(T) == 8) {
    // An entry aligned to four bytes needs exactly two words, even at the end.
    if (!skew) {
      auto const ptr = reinterpret_cast<uint32_t const*>(entry);
      return T{ptr[0], ptr[1]};
    }
  }
  if (index == 0 || index + 1 == entries) { return cudf::io::unaligned_load<T>(entry); }
  auto const p = reinterpret_cast<uint32_t const*>(entry - skew);
  if constexpr (sizeof(T) == 4) {
    return __funnelshift_r(p[0], p[1], skew * 8);
  } else {
    // Of the three covering words, two form a naturally aligned pair. Which
    // pair to read is uniform across the interior of the dictionary.
    bool const leading = (addr & 4u) != 0;
    auto const pair    = *reinterpret_cast<uint2 const*>(p + (leading ? 1 : 0));
    auto const single  = p[leading ? 0 : 2];
    auto const middle  = leading ? pair.x : pair.y;
    return T{__funnelshift_r(leading ? single : pair.x, middle, skew * 8),
             __funnelshift_r(middle, leading ? pair.y : single, skew * 8)};
  }
}

// Compact the valid row positions first. A warp can then unpack up to 32 consecutive
// dictionary indices even when the corresponding output rows are far apart.
template <int block_size, typename state_buf, typename level_t>
__device__ inline bool try_decode_bounded_compact_dictionary(full_page_decode_state* s,
                                                             state_buf* sb,
                                                             level_t const* def,
                                                             int t)
{
  constexpr int batch_size = state_buf::nz_buf_size;
  constexpr int lanes      = cudf::detail::warp_size;
  constexpr int warps      = block_size / lanes;
  constexpr int stripes    = batch_size / block_size;
  constexpr int words      = batch_size / lanes;
  static_assert(block_size % lanes == 0 && batch_size % block_size == 0);
  static_assert(lanes == 32 && words > 0 && words <= lanes && words <= state_buf::dict_buf_size);

  if (s->setup.error != 0 || !def || s->setup.first_row != 0 ||
      s->setup.num_rows != s->setup.page.num_input_values || s->setup.col.max_nesting_depth != 1) {
    return false;
  }
  auto const type  = s->setup.col.physical_type;
  auto const width = s->output_cvt.dtype_len;
  if ((type != Type::INT32 && type != Type::INT64 && type != Type::FLOAT && type != Type::DOUBLE) ||
      (width != 4 && width != 8) || width != s->output_cvt.dtype_len_in ||
      s->output_cvt.ts_scale != 0) {
    return false;
  }

  auto& ni             = s->nesting.nesting_info[0];
  auto const out       = ni.data_out;
  auto const dict      = s->stream.dict_base;
  auto const dict_size = s->stream.dict_size;
  auto const bits      = s->stream.dict_bits;
  auto cur             = s->stream.data_start;
  auto const end       = s->stream.data_end;
  uint32_t const rows  = s->setup.num_rows;
  if (!out || !ni.valid_map || !dict || dict_size <= 0 || dict_size % width != 0 || !cur || !end ||
      cur >= end || end - cur > 0x7fffffff || bits <= 0 || bits > 32 ||
      rows > 0x7fffffffu - static_cast<uint32_t>(ni.valid_map_offset)) {
    return false;
  }

  uint32_t const entries    = dict_size / width;
  uint32_t const index_mask = 0xffffffffu >> (32 - bits);
  int const warp            = t / lanes;
  int const lane            = t % lanes;

  // A complete literal layout can be addressed by non-null ordinal. Validate
  // it before storing any rows. Irregular streams keep the compact run decoder.
  uint32_t const length = end - cur;
  uint32_t groups, header, full, tail, tail_header;
  auto regular = [&]() {
    auto literal_groups = [&](uint8_t const* start, uint32_t& size) {
      auto p         = start;
      auto const vlq = get_vlq32(p, end);
      size           = p - start;
      if (!(vlq & 1u) || (p[-1] & 0x80u) || !p[-1] || (size == 5 && p[-1] > 15)) { return 0u; }
      return static_cast<uint32_t>(vlq >> 1);
    };
    uint32_t const bound = (rows + 7) / 8;
    groups               = literal_groups(cur, header);
    if (!groups || groups > bound || groups > (length - header) / bits) { return false; }
    uint32_t const stride = header + groups * bits;
    // Leave at least one byte for the last header even for a full-sized tail.
    full = (length - 1) / stride;
    tail = literal_groups(cur + full * stride, tail_header);
    if (!tail || tail > groups || full * groups > bound - tail ||
        tail_header + tail * bits != length - full * stride) {
      return false;
    }
    // A sparse bitmap would run the literal loop with most lanes disabled.
    // Count complete encoded groups, allowing for padding in the last group.
    if (full * groups + tail < (bound + 1) / 2) { return false; }
    if (full > 1) {
      int mismatch = 0;
      for (uint32_t run = t + 1; run < full; run += block_size) {
        for (uint32_t j = 0; j < header; ++j) {
          mismatch |= cur[run * stride + j] != cur[j];
        }
      }
      if (__syncthreads_or(mismatch)) { return false; }
    }
    return true;
  };

  if (regular()) {
    // Each lane retains one bitmap word, so a warp covers up to 32 * 32
    // rows. Only warp totals cross shared memory, once per tile.
    constexpr int tile_rows = block_size * lanes;
    static_assert(2 * warps <= state_buf::dict_buf_size && tile_rows < 65536);
    uint32_t const slots   = (full * groups + tail) * 8;
    uint32_t const inverse = 0xffffffffu / groups;
    uint32_t const bit     = 1u << lane;
    uint32_t valid         = 0;
    auto sum               = [](uint32_t x) {
#if __CUDA_ARCH__ >= 800
      return __reduce_add_sync(0xffffffffu, x);
#else
#pragma unroll
      for (int delta = lanes / 2; delta; delta /= 2) {
        x += __shfl_xor_sync(0xffffffffu, x, delta);
      }
      return x;
#endif
    };
    for (uint32_t row = 0, bank = 0; row < rows; row += tile_rows, bank ^= 1u) {
      uint32_t const base = row + warp * lanes * lanes;
      int const count     = base < rows ? min(lanes, static_cast<int>((rows - base + 31) / 32)) : 0;
      uint32_t bitmap     = 0;
      // Four adjacent levels per lane give each group of eight lanes
      // one complete validity word. Transpose to word order only once.
      struct alignas(4 * sizeof(level_t)) Quad {
        level_t x, y, z, w;
      };
      if (base + lanes * lanes <= rows &&
          (reinterpret_cast<size_t>(def) & (alignof(Quad) - 1)) == 0) {
        // Preserve the original level_t array type for pointer arithmetic.
        // Every group of four starts at the alignment checked above.
        static_assert(sizeof(Quad) == 4 * sizeof(level_t));
        auto read_levels = [&](int group) {
          auto const src = cuda::std::assume_aligned<alignof(Quad)>(def + base + 4 * group);
          Quad q;
          cuda::std::memcpy(&q, src, sizeof(q));
          return q;
        };
        auto fold = [&](Quad q, int j) {
          uint32_t flags = (q.x > 0) | ((q.y > 0) << 1) | ((q.z > 0) << 2) | ((q.w > 0) << 3);
          flags <<= 4 * (lane & 7);
#pragma unroll
          for (int step = 1; step < 8; step *= 2) {
            flags |= __shfl_xor_sync(0xffffffffu, flags, step);
          }
          if ((lane & 7) == j) { bitmap = flags; }
        };
#pragma unroll
        for (int j = 0; j < lanes / 4; j += 2) {
          auto const first  = read_levels(j * lanes + lane);
          auto const second = read_levels((j + 1) * lanes + lane);
          fold(first, j);
          fold(second, j + 1);
        }
        bitmap = __shfl_sync(0xffffffffu, bitmap, 8 * (lane & 3) + (lane >> 2));
      } else {
#pragma unroll 4
        for (int j = 0; j < count; ++j) {
          uint32_t const at = base + j * lanes + lane;
          auto const word   = ballot(at < rows && def[at] > 0);
          if (lane == j) { bitmap = word; }
        }
      }
      auto* const totals = sb->dict_idx + bank * warps;
      auto const in_warp = sum(__popc(bitmap));
      if (lane == 0) { totals[warp] = in_warp; }
      __syncthreads();
      uint32_t const n    = lane < warps ? totals[lane] : 0u;
      uint32_t const both = sum((n << 16) | (lane < warp ? n : 0u));
      uint32_t ordinal    = valid + (both & 0xffffu);
      valid += both >> 16;
      if (valid > slots) { return false; }
      if (lane < count) {
        uint32_t const at = base + lane * lanes;
        store_validity(
          ni.valid_map_offset + at, ni.valid_map, bitmap, min(lanes, static_cast<int>(rows - at)));
      }

      if (!in_warp) { continue; }
      auto write = [&](int j, uint32_t index) {
        uint32_t const dst = base + j * lanes + lane;
        if (width == 4) {
          reinterpret_cast<uint32_t*>(out)[dst] =
            compact_dictionary_entry<uint32_t>(dict, entries, index);
        } else {
          reinterpret_cast<uint2*>(out)[dst] =
            compact_dictionary_entry<uint2>(dict, entries, index);
        }
      };

      // Each ordinal contributes at least one bit. Leaving 24 ordinals
      // before this warp and 64 after guarantees an aligned two-word
      // window even at the one-past ordinal of a trailing null lane.
      uint32_t const warp_end = ordinal + in_warp;
      if (count == lanes && ordinal >= 24 && slots - warp_end >= 64) {
        struct Window {
          uint32_t low, high, shift;
        };
        auto issue = [&](uint32_t rank) {
          uint32_t const group = rank >> 3;
          uint32_t run         = __umulhi(group, inverse);
          run += group - run * groups >= groups;
          uint32_t const phase = (rank & 7u) * bits;
          uint32_t const pos =
            group * bits + run * header + (run == full ? tail_header : header) + (phase >> 3);
          auto const p        = cur + pos;
          uint32_t const skew = reinterpret_cast<size_t>(p) & 3u;
          auto const src      = reinterpret_cast<uint32_t const*>(p - skew);
          return Window{src[0], src[1], 8u * skew + (phase & 7u)};
        };
#pragma unroll 1
        for (int j = 0; j < lanes; j += 2) {
          uint32_t const a = __shfl_sync(0xffffffffu, bitmap, j);
          uint32_t const b = __shfl_sync(0xffffffffu, bitmap, j + 1);
          auto const x     = issue(ordinal + __popc(a & (bit - 1u)));
          ordinal += __popc(a);
          auto const y = issue(ordinal + __popc(b & (bit - 1u)));
          ordinal += __popc(b);
          // Both windows are outstanding before either masked gather.
          auto const ix = __funnelshift_r(x.low, x.high, x.shift) & index_mask;
          auto const iy = __funnelshift_r(y.low, y.high, y.shift) & index_mask;
          if (a & bit) { write(j, ix); }
          if (b & bit) { write(j + 1, iy); }
        }
        continue;
      }

#pragma unroll 2
      for (int j = 0; j < count; ++j) {
        uint32_t const word = __shfl_sync(0xffffffffu, bitmap, j);
        uint32_t const rank = ordinal + __popc(word & (bit - 1u));
        ordinal += __popc(word);
        if (!(word & bit)) { continue; }
        uint32_t const group = rank >> 3;
        uint32_t run         = __umulhi(group, inverse);
        run += group - run * groups >= groups;
        uint32_t const phase = (rank & 7u) * bits;
        uint32_t const pos =
          group * bits + run * header + (run == full ? tail_header : header) + (phase >> 3);
        auto const p        = cur + pos;
        uint32_t const skew = reinterpret_cast<size_t>(p) & 3u;
        uint32_t index;
        if (pos >= skew && pos - skew + 8 <= length) {
          auto const src = reinterpret_cast<uint32_t const*>(p - skew);
          index          = __funnelshift_r(src[0], src[1], 8 * skew + (phase & 7u)) & index_mask;
        } else {
          // At most five bytes cover a misaligned index through 32 bits.
          uint32_t low = *p;
#pragma unroll
          for (int k = 1; k < 4; ++k) {
            if (pos + k < length) { low |= uint32_t{p[k]} << (8 * k); }
          }
          uint32_t const high = pos + 4 < length ? p[4] : 0u;
          index               = __funnelshift_r(low, high, phase & 7u) & index_mask;
        }
        write(j, index);
      }
    }
    if (slots - valid > 7u) { return false; }
    if (t == 0) {
      ni.null_count                 = rows - valid;
      ni.valid_count                = valid;
      ni.value_count                = rows;
      s->progress.nz_count          = valid;
      s->progress.input_value_count = rows;
      s->progress.input_row_count   = rows;
    }
    return true;
  }

  // The two existing rings hold disjoint scratch arrays. The first barrier orders
  // the previous batch's row reads before reuse, the second protects the bitmap.
  auto* const map    = sb->dict_idx;
  uint32_t valid     = 0;
  uint32_t run_first = 0;
  uint32_t run_end   = 0;
  bool literal       = false;
  auto payload       = cur;
  uint32_t bytes     = 0;
  uint32_t repeated  = 0;
  // Assign consecutive bitmap words to one warp. It needs only its own
  // ballot ranks plus a single packed reduction of the warp populations.
  constexpr int warp_rows = stripes * lanes;
  uint32_t const bit      = 1u << lane;
  int const local         = warp * warp_rows + lane;
  level_t levels[stripes];
#pragma unroll
  for (int j = 0; j < stripes; ++j) {
    uint32_t const i = local + j * lanes;
    levels[j]        = i < rows ? def[i] : level_t{0};
  }
  for (uint32_t row = 0; row < rows; row += batch_size) {
    uint32_t bitmap = 0;
    uint32_t size   = 0;
    uint32_t ranks[stripes];
#pragma unroll
    for (int j = 0; j < stripes; ++j) {
      uint32_t const mask = ballot(levels[j] > 0);
      ranks[j]            = size + __popc(mask & (bit - 1u));
      size += __popc(mask);
      if (lane == j) { bitmap = mask; }
    }
    if (lane == 0) { map[warp] = size; }
    __syncthreads();
    uint32_t const n = lane < warps ? map[lane] : 0u;
    uint32_t sums    = (n << 16) | (lane < warp ? n : 0u);
#if __CUDA_ARCH__ >= 800
    sums = __reduce_add_sync(0xffffffffu, sums);
#else
#pragma unroll
    for (int delta = lanes / 2; delta; delta /= 2) {
      sums += __shfl_xor_sync(0xffffffffu, sums, delta);
    }
#endif
    uint32_t const base      = valid;
    uint32_t const batch_end = base + (sums >> 16);
    uint32_t const first     = sums & 0xffffu;
    uint32_t const at        = row + warp * warp_rows + lane * lanes;
    if (lane < stripes && at < rows) {
      store_validity(
        ni.valid_map_offset + at, ni.valid_map, bitmap, min(lanes, static_cast<int>(rows - at)));
    }

    // The first barrier retired the prior row list. Publish this list
    // while fetching the next tile's contiguous definition stripes.
#pragma unroll
    for (int j = 0; j < stripes; ++j) {
      uint32_t const dst  = row + local + j * lanes;
      uint32_t const next = dst + batch_size;
      if (levels[j] > 0) { sb->nz_idx[first + ranks[j]] = dst; }
      levels[j] = next < rows ? def[next] : level_t{0};
    }
    __syncthreads();

    // Run positions are absolute non-null ordinals. A run may span multiple batches,
    // even when an entire intervening batch contains no values.
    while (valid < batch_end) {
      if (valid == run_end) {
        if (cur >= end) { return false; }
        auto const start = cur;
        auto const head  = get_vlq32(cur, end);
        auto const units = head >> 1;
        literal          = (head & 1u) != 0;
        if (!units || (cur[-1] & 0x80) || (cur - start == 5 && cur[-1] > 15) ||
            units > (literal ? (rows - valid + 7) / 8 : rows - valid)) {
          return false;
        }
        run_first         = valid;
        run_end           = valid + (literal ? units * 8 : units);
        auto const length = literal ? static_cast<size_t>(units) * bits : (bits + 7) / 8;
        if (length > static_cast<size_t>(end - cur)) { return false; }
        bytes   = static_cast<uint32_t>(length);
        payload = cur;
        cur += bytes;
        // Let the generic decoder schedule streams of sub-warp runs.
        if (run_end - valid < lanes && cur != end) { return false; }
        if (!literal) {
          repeated = payload[0];
          if (bits > 8) { repeated |= uint32_t{payload[1]} << 8; }
          if (bits > 16) { repeated |= uint32_t{payload[2]} << 16; }
          if (bits > 24) { repeated |= uint32_t{payload[3]} << 24; }
        }
      }
      uint32_t const stop = min(batch_end, run_end);
      uint32_t const span = stop - valid;
      // A CTA stride advances by a whole number of words. Compute the lane's
      // phase once, in groups of 32 values so long runs cannot overflow a bit offset.
      uint32_t const skew  = reinterpret_cast<size_t>(payload) & 3u;
      uint32_t const start = (valid - run_first) + t;
      uint32_t const bit   = (start & 31u) * bits + 8 * skew;
      uint32_t const shift = bit & 31u;
      uint32_t const step  = (block_size / 8) * bits;
      uint32_t const pairs = bytes > 7 ? bytes - 7 : 0u;
      uint32_t offset      = ((start >> 5) * bits + (bit >> 5)) * 4 - skew;

      // The first aligned word may start before this run. Such unsigned offsets
      // fail the whole-word check, and wrap to zero at the first valid byte.
      auto edge = [&](uint32_t at) {
        if (bytes >= 4 && at <= bytes - 4) {
          return *reinterpret_cast<uint32_t const*>(payload + at);
        }
        uint32_t value = 0;
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
          if (at + j < bytes) { value |= uint32_t{payload[at + j]} << (8 * j); }
        }
        return value;
      };

      // Compacted ordinals are consecutive even for sparse definitions. Each
      // lane now issues both loads without waiting for a producer lane or shuffle.
      for (uint32_t rank = t; rank < span; rank += block_size, offset += step) {
        auto const dst = sb->nz_idx[valid - base + rank];
        uint32_t index = repeated;
        if (literal) {
          uint32_t low, high;
          if (offset < pairs) {
            auto const src = reinterpret_cast<uint32_t const*>(payload + offset);
            low            = src[0];
            high           = src[1];
          } else {
            low  = edge(offset);
            high = edge(offset + 4);
          }
          index = __funnelshift_r(low, high, shift) & index_mask;
        }
        if (width == 4) {
          reinterpret_cast<uint32_t*>(out)[dst] =
            compact_dictionary_entry<uint32_t>(dict, entries, index);
        } else {
          reinterpret_cast<uint2*>(out)[dst] =
            compact_dictionary_entry<uint2>(dict, entries, index);
        }
      }
      valid = stop;
    }
  }

  // Only the final literal group may have padding. The original stream and all
  // progress fields remain intact if any check above or this final check fails.
  if (cur != end || run_end - valid > (literal ? 7u : 0u)) { return false; }
  if (t == 0) {
    ni.null_count                 = rows - valid;
    ni.valid_count                = valid;
    ni.value_count                = rows;
    s->progress.nz_count          = valid;
    s->progress.input_value_count = rows;
    s->progress.input_row_count   = rows;
  }
  return true;
}

/**
 * @brief Update validity and row indices for list types
 *
 * @tparam decode_block_size Size of the thread block
 * @tparam level_t Definition level type
 * @tparam state_buf State buffer type
 *
 * @param target_value_count The target value count to process
 * @param s Pointer to page state
 * @param sb Pointer to state buffer
 * @param def Pointer to the definition levels
 * @param rep Repetition level decoder
 * @param t Thread index
 *
 * @return Maximum depth valid count after processing
 */
template <int decode_block_size, bool nullable, typename level_t, typename state_buf>
__device__ int update_validity_and_row_indices_lists(int32_t target_value_count,
                                                     auto* s,
                                                     state_buf* sb,
                                                     level_t const* const def,
                                                     level_t const* const rep,
                                                     int t)
{
  constexpr int num_warps      = decode_block_size / cudf::detail::warp_size;
  constexpr int max_batch_size = num_warps * cudf::detail::warp_size;

  // how many (input) values we've processed in the page so far, prior to this loop iteration
  int value_count = s->progress.input_value_count;

  // how many rows we've processed in the page so far
  int input_row_count = s->progress.input_row_count;

  // cap by last row so that we don't process any rows past what we want to output.
  int const first_row = s->setup.first_row;
  int const last_row  = first_row + s->setup.num_rows;

  int const row_index_lower_bound = s->progress.row_index_lower_bound;
  int const max_depth             = s->setup.col.max_nesting_depth - 1;
  int max_depth_valid_count       = s->nesting.nesting_info[max_depth].valid_count;

  int const warp_index     = t / cudf::detail::warp_size;
  int const warp_lane      = t % cudf::detail::warp_size;
  bool const is_first_lane = (warp_lane == 0);

  __syncthreads();
  __shared__ block_scan_temp_storage<decode_block_size> temp_storage;

  while (value_count < target_value_count) {
    bool const within_batch = value_count + t < target_value_count;

    // get definition level, use repetition level to get start/end depth
    // different for each thread, as each thread has a different r/d
    auto const [def_level, start_depth, end_depth] = [&]() {
      if (!within_batch) { return cuda::std::make_tuple(-1, -1, -1); }

      auto const rep_level  = rep[value_count + t];
      int const start_depth = s->nesting.nesting_info[rep_level].start_depth;

      if constexpr (!nullable) {
        return cuda::std::make_tuple(-1, start_depth, max_depth);
      } else {
        int const def_level = def[value_count + t];
        return cuda::std::make_tuple(
          def_level, start_depth, s->nesting.nesting_info[def_level].end_depth);
      }
    }();

    // Determine value count & row index
    //  track (page-relative) row index for the thread so we can compare against input bounds
    //  keep track of overall # of rows we've read.
    int const is_new_row = start_depth == 0 ? 1 : 0;
    int num_prior_new_rows, total_num_new_rows;
    {
      block_scan_results new_row_scan_results;
      scan_block_exclusive_sum<decode_block_size>(is_new_row, new_row_scan_results, temp_storage);
      __syncthreads();
      num_prior_new_rows = new_row_scan_results.thread_count_within_block;
      total_num_new_rows = new_row_scan_results.block_count;
    }

    int const row_index = input_row_count + ((num_prior_new_rows + is_new_row) - 1);
    input_row_count += total_num_new_rows;
    int const in_row_bounds = (row_index >= row_index_lower_bound) && (row_index < last_row);

    // VALUE COUNT:
    // in_nesting_bounds: if at a nesting level where we need to add value indices
    // the bounds: from current rep to the rep AT the def depth
    int in_nesting_bounds = ((0 >= start_depth && 0 <= end_depth) && in_row_bounds) ? 1 : 0;
    int thread_value_count_within_warp, warp_value_count, thread_value_count, block_value_count;
    {
      block_scan_results value_count_scan_results;
      scan_block_exclusive_sum<decode_block_size>(
        in_nesting_bounds, value_count_scan_results, temp_storage);
      __syncthreads();

      thread_value_count_within_warp = value_count_scan_results.thread_count_within_warp;
      warp_value_count               = value_count_scan_results.warp_count;
      thread_value_count             = value_count_scan_results.thread_count_within_block;
      block_value_count              = value_count_scan_results.block_count;
    }

    // iterate by depth
    for (int d_idx = 0; d_idx <= max_depth; d_idx++) {
      auto& ni = s->nesting.nesting_info[d_idx];

      // everything up to the max_def_level is a non-null value
      int const is_valid = [&](int input_def_level) {
        if constexpr (nullable) {
          return ((input_def_level >= ni.max_def_level) && in_nesting_bounds) ? 1 : 0;
        } else {
          return in_nesting_bounds;
        }
      }(def_level);

      // VALID COUNT:
      // Not all values visited by this block will represent a value at this nesting level.
      // the validity bit for thread t might actually represent output value t-6.
      // the correct position for thread t's bit is thread_value_count.
      uint32_t const warp_valid_mask = warp_reduce_or<cudf::detail::warp_size>(
        static_cast<uint32_t>(is_valid) << thread_value_count_within_warp);
      int thread_valid_count, block_valid_count;
      {
        auto thread_mask = (uint32_t(1) << thread_value_count_within_warp) - 1;

        block_scan_results valid_count_scan_results;
        scan_block_exclusive_sum<decode_block_size>(warp_valid_mask,
                                                    warp_lane,
                                                    warp_index,
                                                    thread_mask,
                                                    valid_count_scan_results,
                                                    temp_storage);
        __syncthreads();
        thread_valid_count = valid_count_scan_results.thread_count_within_block;
        block_valid_count  = valid_count_scan_results.block_count;
      }

      // compute warp and thread value counts for the -next- nesting level. we need to
      // do this for lists so that we can emit an offset for the -current- nesting level.
      // the offset for the current nesting level == current length of the next nesting level
      int next_thread_value_count_within_warp = 0, next_warp_value_count = 0;
      int next_thread_value_count = 0, next_block_value_count = 0;
      int next_in_nesting_bounds = 0;
      if (d_idx < max_depth) {
        // NEXT DEPTH VALUE COUNT:
        next_in_nesting_bounds =
          ((d_idx + 1 >= start_depth) && (d_idx + 1 <= end_depth) && in_row_bounds) ? 1 : 0;
        {
          block_scan_results next_value_count_scan_results;
          scan_block_exclusive_sum<decode_block_size>(
            next_in_nesting_bounds, next_value_count_scan_results, temp_storage);
          __syncthreads();

          next_thread_value_count_within_warp =
            next_value_count_scan_results.thread_count_within_warp;
          next_warp_value_count   = next_value_count_scan_results.warp_count;
          next_thread_value_count = next_value_count_scan_results.thread_count_within_block;
          next_block_value_count  = next_value_count_scan_results.block_count;
        }

        // STORE OFFSET TO THE LIST LOCATION
        // if we're -not- at a leaf column and we're within nesting/row bounds
        // and we have a valid data_out pointer, it implies this is a list column, so
        // emit an offset.
        if (in_nesting_bounds && ni.data_out != nullptr) {
          auto const& next_ni = s->nesting.nesting_info[d_idx + 1];
          int const idx       = ni.value_count + thread_value_count;
          cudf::size_type const ofs =
            next_ni.value_count + next_thread_value_count + next_ni.page_start_value;

          (reinterpret_cast<cudf::size_type*>(ni.data_out))[idx] = ofs;
        }
      }

      // validity is processed per-warp (on lane 0's)
      // thi is because when atomic writes are needed, they are 32-bit operations
      //
      // lists always read and write to the same bounds
      // (that is, read and write positions are already pre-bounded by first_row/num_rows).
      // since we are about to write the validity vector
      // here we need to adjust our computed mask to take into account the write row bounds.
      if constexpr (nullable) {
        if (is_first_lane && (ni.valid_map != nullptr) && (warp_value_count > 0)) {
          // absolute bit offset into the output validity map
          // is cumulative sum of warp_value_count at the given nesting depth
          // DON'T subtract by first_row: since it's lists it's not 1-row-per-value
          int const bit_offset = ni.valid_map_offset + thread_value_count;

          store_validity(bit_offset, ni.valid_map, warp_valid_mask, warp_value_count);
        }

        if (t == 0) { ni.null_count += block_value_count - block_valid_count; }
      }

      // if this is valid and we're at the leaf, output dst_pos
      // Read value_count before the sync, so that when thread 0 modifies it we've already read its
      // value
      int const current_value_count = ni.value_count;
      __syncthreads();  // guard against modification of ni.value_count below
      if (d_idx == max_depth) {
        if (is_valid) {
          int const dst_pos      = current_value_count + thread_value_count;
          int const src_pos      = max_depth_valid_count + thread_valid_count;
          int const output_index = rolling_index<state_buf::nz_buf_size>(src_pos);

          // Index from rolling buffer of values (which doesn't include nulls) to final array (which
          // includes gaps for nulls)
          sb->nz_idx[output_index] = dst_pos;
        }
        max_depth_valid_count += block_valid_count;
      }

      // update stuff
      if (t == 0) {
        ni.value_count += block_value_count;
        ni.valid_map_offset += block_value_count;
      }
      __syncthreads();  // sync modification of ni.value_count

      // propagate value counts for the next depth level
      block_value_count              = next_block_value_count;
      thread_value_count             = next_thread_value_count;
      in_nesting_bounds              = next_in_nesting_bounds;
      warp_value_count               = next_warp_value_count;
      thread_value_count_within_warp = next_thread_value_count_within_warp;
    }  // END OF DEPTH LOOP

    int const batch_size = min(max_batch_size, target_value_count - value_count);
    value_count += batch_size;
  }

  if (t == 0) {
    // update valid value count for decoding and total # of values we've processed
    s->nesting.nesting_info[max_depth].valid_count = max_depth_valid_count;
    s->progress.nz_count                           = max_depth_valid_count;
    s->progress.input_value_count                  = value_count;

    // If we have lists # rows != # values
    s->progress.input_row_count = input_row_count;
  }

  return max_depth_valid_count;
}

template <typename state_buf, typename thread_group>
inline __device__ void bool_plain_decode(auto* s,
                                         state_buf* sb,
                                         int target_pos,
                                         thread_group const& group)
{
  int const pos = s->progress.dict_pos;
  int const t   = group.thread_rank();
  // Ensure all threads have the dict_pos
  group.sync();

  for (auto bit_pos = pos + t; bit_pos < target_pos; bit_pos += group.size()) {
    int const byte_offset       = bit_pos >> 3;
    int const bit_in_byte_index = bit_pos & 7;

    uint8_t const* const read_from = s->stream.data_start + byte_offset;
    bool const read_bit            = (*read_from) & (1 << bit_in_byte_index);

    int const write_to_index     = rolling_index<state_buf::dict_buf_size>(bit_pos);
    sb->dict_idx[write_to_index] = read_bit;
  }
}

template <int rolling_buf_size, typename stream_type>
__device__ int skip_decode(stream_type& parquet_stream, int num_to_skip, int t)
{
  // skip_decode() skips whole runs, and starts decoding partway through the run holding the
  // first value to decode. Only decode here if the stream ends early
  int num_skipped = parquet_stream.skip_decode(t, num_to_skip);
  while (num_skipped < num_to_skip) {
    auto const to_decode = min(rolling_buf_size, num_to_skip - num_skipped);
    num_skipped += parquet_stream.decode_next(t, to_decode);
    __syncthreads();
  }

  return num_skipped;
}

template <int decode_block_size_t,
          int rolling_buf_size,
          bool has_lists_t,
          bool has_dict_t,
          bool has_bools_t,
          bool has_nesting_t,
          typename level_t,
          typename dict_stream_t,
          typename bool_stream_t>
__device__ void skip_ahead_in_decoding(auto* s,
                                       dict_stream_t& dict_stream,
                                       bool_stream_t& bool_stream,
                                       bool bools_are_rle_stream,
                                       bool process_nulls,
                                       level_t const* const def,
                                       int& processed_count,
                                       int& valid_count)
{
  auto const block = cg::this_thread_block();
  int const t      = block.thread_rank();

  auto skip_bools = [&](int num_to_skip) {
    if (bools_are_rle_stream) {
      skip_decode<rolling_buf_size>(bool_stream, num_to_skip, t);
    } else {
      if (t == 0) { s->progress.dict_pos = num_to_skip; }
      // For non-lists don't sync: we'll sync at the end of the lambda instead
      if constexpr (has_lists_t) { block.sync(); }
    }
  };

  if constexpr (has_lists_t) {
    auto const skipped_leaf_values = s->setup.page.skipped_leaf_values;
    if (skipped_leaf_values > 0) {
      processed_count = skipped_leaf_values;
      if constexpr (has_dict_t) {
        skip_decode<rolling_buf_size>(dict_stream, skipped_leaf_values, t);
      } else if constexpr (has_bools_t) {
        skip_bools(skipped_leaf_values);
      }
    }
    return;
  }

  // Non-lists
  int const first_row = s->setup.first_row;
  if (first_row <= 0) { return; }  // Nothing to skip

  // Count the number of valids we're skipping.
  processed_count = first_row;
  valid_count     = !process_nulls
                      ? first_row
                      : skip_validity_and_row_indices_nonlist<decode_block_size_t, level_t>(
                      first_row, s, def, has_nesting_t, t);

  if constexpr (has_dict_t) {
    skip_decode<rolling_buf_size>(dict_stream, valid_count, t);
  } else if constexpr (has_bools_t) {
    skip_bools(valid_count);
  }

  if (t == 0) {
    int const max_depth = s->setup.col.max_nesting_depth - 1;
    auto& ni            = s->nesting.nesting_info[max_depth];

    // update valid value count for decoding and total # of values we've processed
    ni.valid_count                = valid_count;
    ni.value_count                = processed_count;
    s->progress.nz_count          = valid_count;
    s->progress.input_value_count = processed_count;
    s->progress.input_row_count   = processed_count;
  }
  block.sync();
}

/**
 * @brief Check if the kernel mask decodes dictionary-encoded data (has a dictionary stream).
 *
 * @tparam kernel_mask_t The decode kernel mask to test
 * @return True for fixed-width, string and INT32-index dictionary masks
 */
template <decode_kernel_mask kernel_mask_t>
CUDF_HOST_DEVICE constexpr bool has_dict()
{
  return (kernel_mask_t == decode_kernel_mask::FIXED_WIDTH_DICT) ||
         (kernel_mask_t == decode_kernel_mask::FIXED_WIDTH_DICT_NESTED) ||
         (kernel_mask_t == decode_kernel_mask::FIXED_WIDTH_DICT_LIST) ||
         (kernel_mask_t == decode_kernel_mask::STRING_DICT) ||
         (kernel_mask_t == decode_kernel_mask::STRING_DICT_NESTED) ||
         (kernel_mask_t == decode_kernel_mask::STRING_DICT_LIST) ||
         (kernel_mask_t == decode_kernel_mask::DICT_INT32);
}

/**
 * @brief Check whether the kernel mask decodes parquet dictionary indices directly to an INT32
 * column.
 *
 * @tparam kernel_mask_t The decode kernel mask to test
 * @return True for the DICT_INT32 mask
 */
template <decode_kernel_mask kernel_mask_t>
CUDF_HOST_DEVICE constexpr bool is_dict_int32_output()
{
  return (kernel_mask_t == decode_kernel_mask::DICT_INT32);
}

template <decode_kernel_mask kernel_mask_t>
CUDF_HOST_DEVICE constexpr bool has_bools()
{
  return (kernel_mask_t == decode_kernel_mask::BOOLEAN) ||
         (kernel_mask_t == decode_kernel_mask::BOOLEAN_NESTED) ||
         (kernel_mask_t == decode_kernel_mask::BOOLEAN_LIST);
}

/**
 * @brief Check if the kernel mask decodes a (non-list) nested column.
 *
 * @tparam kernel_mask_t The decode kernel mask to test
 * @return True for the `*_NESTED` masks
 */
template <decode_kernel_mask kernel_mask_t>
CUDF_HOST_DEVICE constexpr bool has_nesting()
{
  return (kernel_mask_t == decode_kernel_mask::BOOLEAN_NESTED) ||
         (kernel_mask_t == decode_kernel_mask::FIXED_WIDTH_DICT_NESTED) ||
         (kernel_mask_t == decode_kernel_mask::FIXED_WIDTH_NO_DICT_NESTED) ||
         (kernel_mask_t == decode_kernel_mask::BYTE_STREAM_SPLIT_FIXED_WIDTH_NESTED) ||
         (kernel_mask_t == decode_kernel_mask::STRING_NESTED) ||
         (kernel_mask_t == decode_kernel_mask::STRING_DICT_NESTED) ||
         (kernel_mask_t == decode_kernel_mask::STRING_STREAM_SPLIT_NESTED);
}

// Reuse the two idle index rings as a byte tile and a double-buffered queue.
// Warp zero parses variable-sized runs while the other warps consume the
// previous queue. No rolling index expansion or additional shared allocation.
template <int block_size, typename state_buf>
__device__ inline bool try_decode_queued_runs(full_page_decode_state const* s,
                                              state_buf* sb,
                                              uint32_t t)
{
  constexpr uint32_t warp      = cudf::detail::warp_size;
  constexpr uint32_t warps     = block_size / warp;
  constexpr uint32_t capacity  = state_buf::dict_buf_size * sizeof(uint32_t);
  constexpr uint32_t runs      = 2 * warp;
  constexpr uint32_t slot_size = 2 + runs;  // uint2 entries, including metadata
  static_assert(slot_size % 2 == 0);
  constexpr uint32_t packed = 0x80000000u;
  static_assert(block_size % warp == 0 && warps > 1 && warp == 32);
  static_assert(4 * slot_size <= state_buf::nz_buf_size && capacity <= 0xffffffffu / 32);
  static_assert(state_buf::nz_buf_size % 4 == 0 && capacity % 16 == 0);

  auto const type      = s->setup.col.physical_type;
  auto const width     = s->output_cvt.dtype_len;
  auto const dict      = s->stream.dict_base;
  auto const dict_size = s->stream.dict_size;
  auto const bits      = s->stream.dict_bits;
  auto begin           = s->stream.data_start;
  auto const end       = s->stream.data_end;
  if (s->setup.error != 0 || s->setup.first_row != 0 || s->setup.num_rows <= 0 ||
      s->setup.num_rows != s->setup.page.num_input_values || s->setup.col.max_nesting_depth != 1 ||
      (type != Type::INT32 && type != Type::INT64 && type != Type::FLOAT && type != Type::DOUBLE) ||
      (width != 4 && width != 8) || width != s->output_cvt.dtype_len_in ||
      s->output_cvt.ts_scale != 0 || !dict || dict_size <= 0 || dict_size % width != 0 || !begin ||
      !end || begin >= end || end - begin > 0x7fffffff || bits <= 0 || bits > 32) {
    return false;
  }
  auto const out = s->nesting.nesting_info[0].data_out;
  if (!out) { return false; }
  uint32_t const rows    = s->setup.num_rows;
  uint32_t const entries = dict_size / width;
  uint32_t const mask    = 0xffffffffu >> (32 - bits);
  uint32_t const bytes   = (bits + 7) / 8;
  uint32_t const rank    = t / warp;
  uint32_t const lane    = t % warp;
  auto* const tile       = sb->dict_idx;
  auto const raw         = reinterpret_cast<uint8_t const*>(tile);
  auto lookup            = [&](uint32_t index) {
    uint2 value{};
    if (index < entries) {
      if (width == 4) {
        value.x = (reinterpret_cast<size_t>(dict) & 3u)
                               ? cudf::io::unaligned_load<uint32_t>(dict + 4 * index)
                               : reinterpret_cast<uint32_t const*>(dict)[index];
      } else {
        value = (reinterpret_cast<size_t>(dict) & 7u)
                             ? cudf::io::unaligned_load<uint2>(dict + 8 * index)
                             : reinterpret_cast<uint2 const*>(dict)[index];
      }
    }
    return value;
  };

  auto* const queue = reinterpret_cast<uint2*>(sb->nz_idx);
  uint32_t pos      = 0;
  while (pos < rows && begin < end) {
    // Both rings start on 16-byte boundaries. Transfer aligned interior vectors,
    // and assemble only the two partial vectors from individually checked bytes.
    uint32_t const skew  = reinterpret_cast<size_t>(begin) & 15u;
    uint32_t const limit = skew + min(capacity - skew, static_cast<uint32_t>(end - begin));
    uint32_t const last  = (limit - 1) >> 2;
    for (uint32_t at = 16 * t; at + 16 <= limit; at += 16 * block_size) {
      if (at >= skew) {
        reinterpret_cast<uint4*>(tile)[at / 16] =
          *reinterpret_cast<uint4 const*>(begin + (at - skew));
      }
    }
    auto edge = [&](uint32_t base) {
      uint32_t value = 0;
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        uint32_t const at = base + 4 * t + j;
        if (at >= skew && at < limit) { value |= uint32_t{begin[at - skew]} << (8 * j); }
      }
      tile[base / 4 + t] = value;
    };
    if (t < 4 && skew) { edge(0); }
    if (t < 4 && (limit & 15u) && (limit & ~15u) >= skew) { edge(limit & ~15u); }
    // Order any output prefix from the earlier direct attempt before replay.
    __syncthreads();
    uint32_t offset = skew;
    uint32_t queued = 0;
    uint32_t slot   = 0;
    bool producing  = true;
    do {
      auto* const next = queue + slot * slot_size;
      if (producing && rank == 0) {
        auto const first_row = pos;
        uint32_t size        = 0;
        // Infer two physical spans from the first two short headers.
        // Every lane independently checks its two boundaries and headers,
        // so a prediction can never skip bytes or commit a partial run.
        auto data_bytes = [=](uint32_t code) { return (code & 1u) ? (code >> 1) * bits : bytes; };
        auto values     = [](uint32_t code) { return (code & 1u) ? (code >> 1) * 8 : code >> 1; };
        while (size < runs && offset < limit && pos < rows) {
          uint32_t const c0    = raw[offset];
          uint32_t const delta = 1 + data_bytes(c0);
          uint32_t const c1    = raw[min(offset + delta, limit - 1u)];
          uint32_t const span  = delta + 1 + data_bytes(c1);
          uint32_t const at    = offset + span * lane;
          uint32_t const a     = raw[min(at, limit - 1u)];
          uint32_t const b     = raw[min(at + delta, limit - 1u)];
          uint32_t const n     = values(a);
          uint32_t const m     = values(b);
          bool const match     = a < 128 && b < 128 && n && m && at + span <= limit &&
                             data_bytes(a) + 1 == delta && delta + 1 + data_bytes(b) == span;
          // Predicate row bounds before adding the page offset. At most
          // 32 pairs of short headers participate, including rejected lanes.
          uint32_t sum = n + m;
#pragma unroll
          for (int k = 1; k < warp; k *= 2) {
            auto const left = __shfl_up_sync(0xffffffffu, sum, k);
            if (lane >= k) { sum += left; }
          }
          uint32_t const bad   = __ballot_sync(0xffffffffu, !match || sum > rows - pos);
          uint32_t const pairs = min((runs - size) / 2, bad ? uint32_t(__ffs(bad) - 1) : warp);
          if (pairs < 1) { break; }
          auto const advance = __shfl_sync(0xffffffffu, sum, pairs - 1);
          if (lane < pairs) {
            reinterpret_cast<uint4*>(next + 2)[size / 2 + lane] =
              uint4{(at + 1) | ((a & 1u) ? packed : 0u),
                    pos + sum - m,
                    (at + delta + 1) | ((b & 1u) ? packed : 0u),
                    pos + sum};
          }
          pos += advance;
          size += 2 * pairs;
          offset += pairs * span;
        }
        if (lane == 0) {
          // A full queue with unread bytes is the only way to continue producing.
          // The first byte is available here, including after a slot exchange.
          uint32_t lead = offset < limit ? raw[offset] : 0u;
          // Two short headers can publish two descriptors in one aligned write.
          // Speculative header addresses stay inside the tile. On any mismatch
          // the scalar parser below resumes at the first uncommitted header.
          while (size < runs && offset < limit && pos < rows && !(lead & 0x80u)) {
            uint32_t const units0 = lead >> 1;
            bool const literal0   = (lead & 1u) != 0;
            uint32_t const data0  = offset + 1;
            uint32_t const head1  = data0 + (literal0 ? units0 * bits : bytes);
            uint32_t const code1  = raw[min(head1, limit - 1)];
            uint32_t const middle = pos + (literal0 ? units0 * 8 : units0);
            uint32_t const units1 = code1 >> 1;
            bool const literal1   = (code1 & 1u) != 0;
            uint32_t const data1  = head1 + 1;
            uint32_t const finish = data1 + (literal1 ? units1 * bits : bytes);
            uint32_t const ahead  = raw[min(finish, limit - 1)];
            uint32_t const after  = middle + (literal1 ? units1 * 8 : units1);
            if (!units0 || !units1 || (code1 & 0x80u) || finish > limit || middle >= rows ||
                after > rows + (literal1 ? 7u : 0u)) {
              break;
            }
            pos                                          = min(rows, after);
            reinterpret_cast<uint4*>(next + 2)[size / 2] = uint4{
              data0 | (literal0 ? packed : 0u), middle, data1 | (literal1 ? packed : 0u), pos};
            offset = finish;
            lead   = ahead;
            size += 2;
          }
          while (size < runs && offset < limit && pos < rows) {
            uint32_t payload   = offset + 1;
            uint32_t units     = lead >> 1;
            bool const literal = (lead & 1u) != 0;
            if (lead & 0x80u) {
              // The common single-byte header never walks a pointer or rereads
              // its final byte. Reject truncated, overlong or overflowing VLQs.
              auto ptr          = raw + offset;
              auto const header = get_vlq32(ptr, raw + limit);
              if ((ptr[-1] & 0x80u) || !ptr[-1] || (ptr - (raw + offset) == 5 && ptr[-1] > 15)) {
                break;
              }
              payload = ptr - raw;
              units   = header >> 1;
              if (literal && units > capacity) { break; }
            }
            // A literal consumes at least one byte per group. The capacity bound
            // above makes the length product safe in 32 bits even for bad headers.
            uint32_t const length = literal ? units * bits : bytes;
            if (length > limit - payload) { break; }
            uint32_t const finish = payload + length;
            // Start the next dependent shared load before publishing this run.
            lead                 = raw[min(finish, limit - 1)];
            auto const remaining = rows - pos;
            if (!units || units > (literal ? (remaining + 7) / 8 : remaining)) { break; }
            pos += literal ? min(8 * units, remaining) : units;
            // Each descriptor carries the exclusive output end. Its predecessor
            // supplies the start, allowing one two-word store per parsed run.
            next[2 + size] = uint2{payload | (literal ? packed : 0u), pos};
            offset         = finish;
            ++size;
          }
          next[0] = uint2{size, offset};
          next[1] = uint2{pos, first_row};
        }
      } else if (!producing || rank != 0) {
        auto const previous   = queue + (slot ^ 1u) * slot_size;
        uint32_t const stride = producing ? warps - 1 : warps;
        // Stripe dense queues by output row. On longer runs, broadcast one
        // dictionary value per run and keep it across whole warp iterations.
        // No previous slot has been published when queued is zero.
        if (queued != 0 && previous[1].x - previous[1].y <= 2u * warp * queued) {
          // A warp holds 32 checked descriptors. Convert the run ends
          // within a stripe into a bitmap, then use a per-lane prefix
          // population count to fetch the owner of each consecutive row.
          for (uint32_t group = 0; group < queued; group += warp) {
            uint32_t const num       = min(warp, queued - group);
            uint32_t const first     = previous[1 + group].y;
            uint32_t const stop      = previous[1 + group + num].y;
            auto const desc          = previous[2 + group + min(lane, num - 1)];
            uint32_t const start     = previous[1 + group + min(lane, num - 1)].y;
            uint32_t const begin_row = first + warp * (producing ? rank - 1 : rank);
            auto stream              = [&](uint32_t at) {
              uint32_t const before = __popc(__ballot_sync(0xffffffffu, desc.y <= at));
              uint32_t const delta  = desc.y - at;
              uint32_t const marker = delta > 0 && delta < warp ? 1u << delta : 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
              uint32_t const ends = __reduce_or_sync(0xffffffffu, marker);
#else
              uint32_t ends = marker;
#pragma unroll
              for (int offset = 1; offset < warp; offset *= 2) {
                ends |= __shfl_xor_sync(0xffffffffu, ends, offset);
              }
#endif
              auto const owner =
                min(num - 1, before + __popc(ends & (0xffffffffu >> (31u - lane))));
              auto const source  = __shfl_sync(0xffffffffu, desc.x, owner);
              auto const origin  = __shfl_sync(0xffffffffu, start, owner);
              bool const literal = source & packed;
              uint32_t const bit =
                (source & ~packed) * 8u + (literal ? min(at + lane, stop - 1) - origin : 0u) * bits;
              uint32_t const word = bit >> 5;
              auto const value = __funnelshift_r(tile[word], tile[min(word + 1, last)], bit & 31u);
              return value & (literal ? mask : (0xffffffffu >> (32 - bytes * 8)));
            };
            auto store_value = [&](uint32_t at, uint2 value) {
              if (at + lane < stop) {
                if (width == 4) {
                  reinterpret_cast<uint32_t*>(out)[at + lane] = value.x;
                } else {
                  reinterpret_cast<uint2*>(out)[at + lane] = value;
                }
              }
            };
            for (uint32_t at = begin_row; at < stop; at += warp * stride) {
              auto const index = stream(at);
              store_value(at, lookup(index));
            }
          }
        } else {
          for (uint32_t r = producing ? rank - 1 : rank; r < queued; r += stride) {
            auto const desc    = previous[2 + r];
            auto const first   = previous[1 + r].y;
            auto const count   = desc.y - first;
            auto const payload = (desc.x & ~packed) * 8;
            auto const literal = (desc.x & packed) != 0;
            auto window        = [&](uint32_t bit) {
              uint32_t const word = bit >> 5;
              return __funnelshift_r(tile[word], tile[min(word + 1, last)], bit & 31u);
            };
            // A warp-uniform dictionary address gives a coalesced lookup without
            // a lane-zero branch and two result shuffles. Reuse it for every row.
            uint2 repeated{};
            if (!literal) {
              repeated = lookup(window(payload) & (0xffffffffu >> (32 - bytes * 8)));
            }
            for (uint32_t j = lane; j < count; j += warp) {
              auto const value = literal ? lookup(window(payload + j * bits) & mask) : repeated;
              if (width == 4) {
                reinterpret_cast<uint32_t*>(out)[first + j] = value.x;
              } else {
                reinterpret_cast<uint2*>(out)[first + j] = value;
              }
            }
          }
        }
      }
      // All warps participate in the drain. A successful final drain has no
      // subsequent ring users, so it needs no extra block-wide barrier.
      if (!producing && pos == rows) { return true; }
      __syncthreads();
      if (!producing) { break; }
      queued = next[0].x;
      offset = next[0].y;
      pos    = next[1].x;
      slot ^= 1u;
      producing = queued == runs && offset < limit && pos < rows;
    } while (queued != 0);
    if (offset == skew) { return false; }  // Invalid or larger than a full tile.
    begin += offset - skew;
  }
  return pos == rows;
}

/**
 * @brief Check if the kernel mask decodes a list column (has a repetition level).
 *
 * @tparam kernel_mask_t The decode kernel mask to test
 * @return True for the `*_LIST` masks
 */
template <decode_kernel_mask kernel_mask_t>
CUDF_HOST_DEVICE constexpr bool has_lists()
{
  return (kernel_mask_t == decode_kernel_mask::BOOLEAN_LIST) ||
         (kernel_mask_t == decode_kernel_mask::FIXED_WIDTH_DICT_LIST) ||
         (kernel_mask_t == decode_kernel_mask::FIXED_WIDTH_NO_DICT_LIST) ||
         (kernel_mask_t == decode_kernel_mask::BYTE_STREAM_SPLIT_FIXED_WIDTH_LIST) ||
         (kernel_mask_t == decode_kernel_mask::STRING_LIST) ||
         (kernel_mask_t == decode_kernel_mask::STRING_DICT_LIST) ||
         (kernel_mask_t == decode_kernel_mask::STRING_STREAM_SPLIT_LIST);
}

template <decode_kernel_mask kernel_mask_t>
CUDF_HOST_DEVICE constexpr bool is_split_decode()
{
  return (kernel_mask_t == decode_kernel_mask::BYTE_STREAM_SPLIT_FIXED_WIDTH_FLAT) ||
         (kernel_mask_t == decode_kernel_mask::BYTE_STREAM_SPLIT_FIXED_WIDTH_NESTED) ||
         (kernel_mask_t == decode_kernel_mask::BYTE_STREAM_SPLIT_FIXED_WIDTH_LIST) ||
         (kernel_mask_t == decode_kernel_mask::STRING_STREAM_SPLIT) ||
         (kernel_mask_t == decode_kernel_mask::STRING_STREAM_SPLIT_NESTED) ||
         (kernel_mask_t == decode_kernel_mask::STRING_STREAM_SPLIT_LIST);
}

// Share just the two boundary entries. Interior loads retain the original stride.
struct vector_dictionary {
  uint8_t const* data;
  uint32_t const* edges;
};

template <typename T>
__device__ __forceinline__ T native_dictionary_entry(vector_dictionary source,
                                                     uint32_t entries,
                                                     uint32_t index)
{
  if (index >= entries) { return T{}; }
  auto const dict = source.data;
  auto const addr = reinterpret_cast<size_t>(dict);
  if ((addr & (alignof(T) - 1)) == 0) { return reinterpret_cast<T const*>(dict)[index]; }

  uint32_t const skew = addr & 3u;
  auto const entry    = dict + index * sizeof(T);
  if constexpr (sizeof(T) == 8) {
    // An entry aligned to four bytes needs exactly two words, even at the end.
    if (!skew) {
      auto const ptr = reinterpret_cast<uint32_t const*>(entry);
      return T{ptr[0], ptr[1]};
    }
  }
  if (index == 0 || index + 1 == entries) {
    // A one-entry dictionary uses the first slot only.
    uint32_t const slot = index != 0;
    if constexpr (sizeof(T) == 4) {
      return source.edges[slot];
    } else {
      return T{source.edges[2 * slot], source.edges[2 * slot + 1]};
    }
  }
  auto const p = reinterpret_cast<uint32_t const*>(entry - skew);
  if constexpr (sizeof(T) == 4) {
    return __funnelshift_r(p[0], p[1], skew * 8);
  } else {
    // Of the three covering words, two form a naturally aligned pair. Which
    // pair to read is uniform across the interior of the dictionary.
    bool const leading = (addr & 4u) != 0;
    auto const pair    = *reinterpret_cast<uint2 const*>(p + (leading ? 1 : 0));
    auto const single  = p[leading ? 0 : 2];
    auto const middle  = leading ? pair.x : pair.y;
    return T{__funnelshift_r(leading ? single : pair.x, middle, skew * 8),
             __funnelshift_r(middle, leading ? pair.y : single, skew * 8)};
  }
}

// Coordinates relative to the aligned word containing page[0]. The aligned base
// is never materialized as a pointer, since it may be outside the allocation.
struct bounded_page_words {
  uint8_t const* page;
  uint32_t low;
  uint32_t high;
  uint32_t origin;

  __device__ bounded_page_words(uint8_t const* start, uint8_t const* end, uint8_t const* first)
    : page(start),
      low(reinterpret_cast<size_t>(start) & 3u),
      high(static_cast<uint32_t>(end - start) + low),
      origin((static_cast<uint32_t>(first - start) + low) & ~3u)
  {
  }

  __device__ __forceinline__ uint32_t edge(uint32_t at) const
  {
    if (at >= low && at + 4 <= high) {
      return *reinterpret_cast<uint32_t const*>(page + (at - low));
    }
    uint32_t value = 0;
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      if (at + j >= low && at + j < high) { value |= uint32_t{page[at + j - low]} << (8 * j); }
    }
    return value;
  }

  __device__ __forceinline__ uint2 operator()(uint32_t word) const
  {
    auto const at = origin + word * 4;
    if (at >= low && at + 8 <= high) {
      auto const p = reinterpret_cast<uint32_t const*>(page + (at - low));
      return uint2{p[0], p[1]};
    }
    return uint2{edge(at), edge(at + 4)};
  }
};

template <int block_size, typename T>
__device__ __forceinline__ void decode_native_run(T* out,
                                                  vector_dictionary dict,
                                                  uint32_t entries,
                                                  uint8_t const* cur,
                                                  uint8_t const* page,
                                                  uint8_t const* end,
                                                  uint32_t count,
                                                  uint32_t bits,
                                                  uint32_t mask,
                                                  bool literal,
                                                  uint32_t t)
{
  static_assert(block_size % 32 == 0);
  if (t >= count) { return; }
  if (!literal) {
    // Reuse a single value across every CTA stride in this run.
    uint32_t index = cur[0];
    if (bits > 8) { index |= uint32_t{cur[1]} << 8; }
    if (bits > 16) { index |= uint32_t{cur[2]} << 16; }
    if (bits > 24) { index |= uint32_t{cur[3]} << 24; }
    auto const value = native_dictionary_entry<T>(dict, entries, index);
    for (uint32_t i = t; i < count; i += block_size) {
      out[i] = value;
    }
    return;
  }

  // The payload may be unaligned. Adjacent runs in this page are safe to read.
  uint32_t const skew = reinterpret_cast<size_t>(cur) & 3u;
  bounded_page_words const words{page, end, cur};
  uint32_t const bit    = t * bits + 8 * skew;
  uint32_t const shift  = bit & 31u;
  uint32_t const stride = (block_size / 32) * bits;
  uint32_t word         = bit >> 5;
  uint32_t i            = t;
  for (; i + block_size < count; i += 2 * block_size, word += 2 * stride) {
    auto const a        = words(word);
    auto const b        = words(word + stride);
    auto const ix       = __funnelshift_r(a.x, a.y, shift) & mask;
    auto const iy       = __funnelshift_r(b.x, b.y, shift) & mask;
    auto const x        = native_dictionary_entry<T>(dict, entries, ix);
    auto const y        = native_dictionary_entry<T>(dict, entries, iy);
    out[i]              = x;
    out[i + block_size] = y;
  }
  if (i < count) {
    auto const pair  = words(word);
    auto const index = __funnelshift_r(pair.x, pair.y, shift) & mask;
    out[i]           = native_dictionary_entry<T>(dict, entries, index);
  }
}

// A regular page consists of equal literal runs and one possibly shorter final
// run. The caller already validated the first header and has consumed no rows.
template <int block_size, typename T>
__device__ inline bool try_regular_literals(T* out,
                                            vector_dictionary dict,
                                            uint32_t entries,
                                            uint8_t const* begin,
                                            uint8_t const* page,
                                            uint8_t const* end,
                                            uint32_t rows,
                                            uint32_t groups,
                                            uint32_t header,
                                            uint32_t bits,
                                            uint32_t mask,
                                            uint32_t t)
{
  static_assert(block_size % 32 == 0);
  if (rows > 0x7fffffffu || end - begin > 0x7fffffff) { return false; }
  uint32_t const length      = end - begin;
  uint32_t const page_groups = (rows + 7) / 8;
  uint32_t const inverse     = 0xffffffffu / groups;
  // For a nonzero divisor the high product is exact or one too small.
  auto quotient = [=](uint32_t g) {
    auto const q = __umulhi(g, inverse);
    return q + (g - q * groups >= groups);
  };
  uint32_t const full = quotient(page_groups - 1);
  auto const stride   = header + static_cast<size_t>(groups) * bits;
  auto const offset   = full * stride;
  if (offset >= length) { return false; }
  uint32_t tail_bytes = header;
  if (full == 0) {
    if (stride != length) { return false; }
  } else {
    auto const tail_start = begin + offset;
    auto tail_data        = tail_start;
    auto const tail_code  = get_vlq32(tail_data, end);
    uint32_t const tail   = page_groups - full * groups;
    tail_bytes            = tail_data - tail_start;
    if (tail_code != ((tail << 1) | 1u) || (tail_data[-1] & 0x80u) ||
        (tail_bytes == 5 && tail_data[-1] > 15) ||
        static_cast<size_t>(tail) * bits != static_cast<size_t>(end - tail_data)) {
      return false;
    }
  }

  // All CTA threads reach the same validation barrier before any output store.
  // Each candidate header lies entirely before the already checked tail.
  if (full > 1) {
    int mismatch = 0;
    for (uint32_t run = t + 1; run < full; run += block_size) {
      auto const p = begin + run * stride;
      for (uint32_t j = 0; j < header; ++j) {
        mismatch |= p[j] != begin[j];
      }
    }
    if (__syncthreads_or(mismatch)) { return false; }
  }

  // Both vector shapes divide a physical group of eight. Even a one-group
  // literal run therefore needs no per-run prefix, remainder or header loop.
  uint32_t const skew     = reinterpret_cast<size_t>(begin) & 7u;
  uint32_t const tail_row = full * groups * 8;
  auto decode             = [&]<int items, typename Word, bool natural>() {
    // The storage class is fixed for the whole page. In the natural case
    // every index needs only one bounds predicate and one typed read.
    auto lookup = [&]<typename Value>(uint32_t index) {
      if constexpr (natural) {
        return index < entries ? reinterpret_cast<Value const*>(dict.data)[index] : Value{};
      } else {
        return native_dictionary_entry<Value>(dict, entries, index);
      }
    };
    static_assert(items == 2 || (items == 4 && sizeof(T) == 4));
    constexpr uint32_t step = items * block_size / 8;
    uint32_t const crossed  = quotient(step);
    uint32_t const advance  = step * bits + crossed * header;
    uint32_t const extra    = step - crossed * groups;
    // Peel only the physical groups near the two boundaries. Every group
    // contributes at least bits bytes, including across intervening headers.
    constexpr uint32_t unit = sizeof(Word);
    uint32_t const gap      = (0u - skew) & (unit - 1u);
    uint32_t const lead     = gap > header ? (gap - header + bits - 1) / bits : 0u;
    // An aligned pair fits if its first byte is before floor(end / unit) * unit - unit.
    uint32_t const suffix = unit + (reinterpret_cast<size_t>(end) & (unit - 1u));
    uint32_t const trail  = min(page_groups, (suffix + bits - 1) / bits);
    uint32_t const prefix = min(rows, lead * 8);
    uint32_t const stop   = max(prefix, (page_groups - trail) * 8);
    uint32_t const bit    = ((items * t) & 7u) * bits;
    uint32_t const g      = lead + items * t / 8;
    uint32_t const run    = quotient(g);
    uint32_t rem          = g - run * groups;
    uint32_t cursor       = skew + g * bits + run * header + (bit >> 3);

    // Hold just two raw units per window. Narrow windows use two 32-bit
    // registers, wide ones use four. No dictionary values cross iterations.
    struct packed_window {
      Word a;
      Word b;
    };
    auto read_window = [=](uint32_t byte) {
      auto const p = reinterpret_cast<Word const*>(begin + ((byte & ~(unit - 1u)) - skew));
      return packed_window{p[0], p[1]};
    };
    uint32_t i = lead * 8 + items * t;
    if (i < stop) {
      uint32_t byte = cursor + (i < tail_row ? header : tail_bytes);
      auto current  = read_window(byte);
      // Start four lower-bound strides ahead. A stride includes the
      // payload and only the run crossings guaranteed at every phase.
      uint32_t hint = lead * bits + 1u + 4 * advance + 32u * t;
#pragma unroll 1
      while (true) {
        if constexpr (natural && items == 2 && sizeof(Word) == 4) {
          // Consecutive lanes cover consecutive 32-byte intervals. This
          // secondary cursor does not wait on the per-vector header carry.
          if (32u * t < advance && hint < length) {
            auto const addr = __cvta_generic_to_global(begin + hint);
            asm volatile("prefetch.global.L1 [%0];" : : "l"(addr));
          }
          hint += advance;
        }
        // Advance a single group cursor. Issue the next raw loads before
        // unpacking the current indices, including when a header is crossed.
        uint32_t const next_i = i + items * block_size;
        uint32_t next_byte    = 0;
        packed_window ahead{};
        if (next_i < stop) {
          rem += extra;
          bool const carry = rem >= groups;
          rem -= carry ? groups : 0u;
          cursor += advance + (carry ? header : 0u);
          next_byte = cursor + (next_i < tail_row ? header : tail_bytes);
          ahead     = read_window(next_byte);
        }

        uint32_t const shift = (byte & 3u) * 8 + (bit & 7u);
        uint32_t lo, hi;
        if constexpr (sizeof(Word) == 4) {
          lo = __funnelshift_r(current.a, current.b, shift);
          hi = 0;
        } else {
          bool const upper = (byte & 4u) != 0;
          auto const mid   = upper ? current.b.x : current.a.y;
          lo               = __funnelshift_r(upper ? current.a.y : current.a.x, mid, shift);
          hi               = __funnelshift_r(mid, upper ? current.b.y : current.b.x, shift);
        }

        if constexpr (items == 4) {
          auto const x = lookup.template operator()<uint32_t>(lo & mask);
          // The caller bounds each pair to 32 bits. Clamp the shift at 32
          // instead of wrapping it to zero when the first pair fills a word.
          auto const upper = __funnelshift_rc(lo, hi, 2 * bits);
          auto const y     = lookup.template operator()<uint32_t>((lo >> bits) & mask);
          auto const z     = lookup.template operator()<uint32_t>(upper & mask);
          auto const w     = lookup.template operator()<uint32_t>((upper >> bits) & mask);
          // The index window is independent of output alignment. Store the
          // four words with naturally aligned operations confined to the vector.
          auto const dst = reinterpret_cast<uint32_t*>(out) + i;
          if ((reinterpret_cast<size_t>(out) & 15u) == 0) {
            *reinterpret_cast<uint4*>(dst) = uint4{x, y, z, w};
          } else if ((reinterpret_cast<size_t>(out) & 7u) == 0) {
            auto const pair = reinterpret_cast<uint2*>(dst);
            pair[0]         = uint2{x, y};
            pair[1]         = uint2{z, w};
          } else {
            dst[0]                             = x;
            *reinterpret_cast<uint2*>(dst + 1) = uint2{y, z};
            dst[3]                             = w;
          }
        } else {
          auto const x  = lookup.template operator()<T>(lo & mask);
          auto const iy = __funnelshift_rc(lo, hi, bits) & mask;
          auto const y  = lookup.template operator()<T>(iy);
          if ((reinterpret_cast<size_t>(out) & (2 * sizeof(T) - 1)) != 0) {
            out[i]     = x;
            out[i + 1] = y;
          } else if constexpr (sizeof(T) == 4) {
            reinterpret_cast<uint2*>(out)[i / 2] = uint2{x, y};
          } else {
            reinterpret_cast<uint4*>(out)[i / 2] = uint4{x.x, x.y, y.x, y.y};
          }
        }

        // Drain the last valid vector without touching an edge or the next page.
        if (next_i >= stop) { break; }
        i       = next_i;
        byte    = next_byte;
        current = ahead;
      }
    }

    // Compact the two edge intervals into one pass. This also handles a
    // tiny page with overlapping guards and any partially filled final group.
    uint32_t const edges = prefix + (rows - stop);
    for (uint32_t n = t; n < edges; n += block_size) {
      uint32_t const i   = n < prefix ? n : stop + (n - prefix);
      uint32_t const k   = (i & 7u) * bits;
      uint32_t const pos = (i >> 3) * bits + quotient(i >> 3) * header +
                           (i < tail_row ? header : tail_bytes) + (k >> 3);
      auto const first = begin + pos;
      bounded_page_words const boundary{page, end, first};
      auto const p         = boundary(0);
      uint32_t const shift = (reinterpret_cast<size_t>(first) & 3u) * 8 + (k & 7u);
      auto const ix        = __funnelshift_r(p.x, p.y, shift) & mask;
      out[i]               = native_dictionary_entry<T>(dict, entries, ix);
    }
  };
  auto dispatch = [&]<int items, typename Word>() {
    if ((reinterpret_cast<size_t>(dict.data) & (alignof(T) - 1u)) == 0) {
      decode.template operator()<items, Word, true>();
    } else {
      decode.template operator()<items, Word, false>();
    }
  };
  if constexpr (sizeof(T) == 4) {
    if (4 * bits <= 64) {
      if (4 * bits <= 32) {
        dispatch.template operator()<4, uint32_t>();
      } else {
        dispatch.template operator()<4, uint2>();
      }
      return true;
    }
  }
  if (2 * bits <= 32) {
    dispatch.template operator()<2, uint32_t>();
  } else {
    dispatch.template operator()<2, uint2>();
  }
  return true;
}

// Parse an adjacent prefix of multibyte repeated runs in parallel. Equal
// header *sizes* imply a fixed byte stride, not a fixed number of rows.
template <int block_size>
__device__ __noinline__ uint2 decode_repeated_span(uint8_t* out,
                                                   vector_dictionary dict,
                                                   uint32_t entries,
                                                   uint32_t width,
                                                   uint8_t const* start,
                                                   uint32_t length,
                                                   uint32_t head,
                                                   uint32_t bytes,
                                                   uint32_t remaining,
                                                   uint32_t t)
{
  constexpr uint32_t lanes = 32;
  constexpr uint32_t warps = block_size / lanes;
  static_assert(block_size % lanes == 0);
  uint32_t const lane   = t % lanes;
  uint32_t const warp   = t / lanes;
  uint32_t const stride = head + bytes;
  uint32_t const offset = lane * stride;
  bool good             = offset + stride <= length;
  uint32_t code         = 0;
  uint32_t index        = 0;
  if (good) {
    auto const p = start + offset;
#pragma unroll
    for (uint32_t k = 0; k < 5; ++k) {
      if (k < head) {
        uint32_t const part = p[k];
        bool const last     = k + 1 == head;
        good &= last ? (part && part <= (k == 4 ? 15u : 127u)) : (part >= 128);
        code |= (part & 127u) << (7 * k);
      }
    }
#pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
      if (k < bytes) { index |= uint32_t{p[head + k]} << (8 * k); }
    }
  }
  uint32_t const count = code >> 1;
  good &= count && !(code & 1u);
  // Saturate each partial sum before adding the next one. No two partial
  // sums can overflow as the page row count is bounded by INT_MAX.
  uint32_t through = min(count, remaining);
#pragma unroll
  for (int delta = 1; delta < lanes; delta *= 2) {
    auto const left = __shfl_up_sync(0xffffffffu, through, delta);
    if (lane >= delta) { through = min(remaining, through + left); }
  }
  uint32_t before = __shfl_up_sync(0xffffffffu, through, 1);
  if (!lane) { before = 0; }
  uint32_t const stop = __ballot_sync(0xffffffffu, !good || count > remaining - before);
  uint32_t const runs = stop ? __ffs(stop) - 1 : lanes;
  if (!runs) { return uint2{}; }
  uint32_t const rows = __shfl_sync(0xffffffffu, through, runs - 1);

  // Issue all independent lookups together, then share a run's value across
  // its assigned warps. Fewer runs than warps use multiple warps per run.
  uint2 value{};
  if (lane < runs) {
    if (width == 4) {
      value.x = native_dictionary_entry<uint32_t>(dict, entries, index);
    } else {
      value = native_dictionary_entry<uint2>(dict, entries, index);
    }
  }
  uint32_t const groups = min(runs, warps);
  uint32_t const group  = warp % groups;
  uint32_t const worker = (warp / groups) * lanes + lane;
  uint32_t const step   = ((warps - 1 - group) / groups + 1) * lanes;
  for (uint32_t run = group; run < runs; run += groups) {
    uint32_t const first = __shfl_sync(0xffffffffu, before, run);
    uint32_t const n     = __shfl_sync(0xffffffffu, count, run);
    uint32_t const lo    = __shfl_sync(0xffffffffu, value.x, run);
    uint32_t const hi    = width == 4 ? lo : __shfl_sync(0xffffffffu, value.y, run);
    auto const dst       = out + static_cast<size_t>(first) * width;
    uint32_t const gap   = (0u - static_cast<uint32_t>(reinterpret_cast<size_t>(dst))) & 15u;
    uint32_t const lead  = min(n, width == 4 ? gap / 4 : gap / 8);
    uint32_t const items = width == 4 ? 4 : 2;
    uint32_t const packs = (n - lead) / items;
    auto scatter         = [&](uint32_t i) {
      if (width == 4) {
        reinterpret_cast<uint32_t*>(dst)[i] = lo;
      } else {
        reinterpret_cast<uint2*>(dst)[i] = uint2{lo, hi};
      }
    };
    if (worker < lead) { scatter(worker); }
    auto const bulk = reinterpret_cast<uint4*>(dst + lead * width);
    for (uint32_t i = worker; i < packs; i += step) {
      bulk[i] = uint4{lo, hi, lo, hi};
    }
    uint32_t const tail = lead + packs * items + worker;
    if (tail < n) { scatter(tail); }
  }
  return uint2{rows, runs * stride};
}

// For direct, bit-preserving output, every warp can follow the same immutable run headers.
// Each thread expands its own indices straight into dictionary loads and final stores. No
// shared run descriptors, rolling index buffer, or per-batch block barriers are needed.
template <int block_size>
__device__ inline bool try_decode_direct_dictionary(full_page_decode_state const* s, int t)
{
  if (s->setup.error != 0 || s->setup.first_row != 0 ||
      s->setup.num_rows != s->setup.page.num_input_values) {
    return false;
  }

  auto const type  = s->setup.col.physical_type;
  auto const width = s->output_cvt.dtype_len;
  if ((type != Type::INT32 && type != Type::INT64 && type != Type::FLOAT && type != Type::DOUBLE) ||
      width != s->output_cvt.dtype_len_in || s->output_cvt.ts_scale != 0) {
    return false;
  }

  auto const original  = s->stream.dict_base;
  auto const dict_size = s->stream.dict_size;
  auto const bits      = s->stream.dict_bits;
  // A pair of covering words handles every nonzero dictionary index width.
  if (!original || (width != 4 && width != 8) || dict_size <= 0 || dict_size % width != 0 ||
      bits <= 0 || bits > 32) {
    return false;
  }

  // A four-byte-aligned dictionary already has exact scalar or vector loads.
  // Otherwise warp zero reads each boundary byte once and assembles each
  // little-endian word within four lanes. A singleton has no second slot.
  __shared__ uint32_t endpoints[4];
  if ((reinterpret_cast<size_t>(original) & 3u) != 0) {
    static_assert(cudf::detail::warp_size == 32 && block_size % 32 == 0);
    if (t < cudf::detail::warp_size) {
      int const count = dict_size > width ? 2 * width : width;
      uint32_t part   = 0;
      if (t < count) {
        int const offset = t < width ? t : dict_size - (2 * width - t);
        part             = uint32_t{original[offset]} << (8 * (t & 3));
      }
      part |= __shfl_xor_sync(0xffffffffu, part, 1);
      part |= __shfl_xor_sync(0xffffffffu, part, 2);
      if (t < count && (t & 3) == 0) { endpoints[t / 4] = part; }
    }
    __syncthreads();
  }
  vector_dictionary const dict{original, endpoints};

  auto const out      = s->nesting.nesting_info[s->setup.col.max_nesting_depth - 1].data_out;
  auto const end      = s->stream.data_end;
  auto const mask     = 0xffffffffu >> (32 - bits);
  auto const page     = s->setup.page.page_data;
  auto cur            = s->stream.data_start;
  uint32_t const rows = s->setup.num_rows;
  uint32_t pos        = 0;
  while (pos < rows) {
    if (cur >= end) { return false; }
    auto const start     = cur;
    auto const header    = get_vlq32(cur, end);
    auto const units     = header >> 1;
    auto const literal   = (header & 1u) != 0;
    auto const remaining = rows - pos;
    if (units == 0 || (cur[-1] & 0x80) || (cur - start == 5 && cur[-1] > 15) ||
        units > (literal ? (remaining + 7) / 8 : remaining)) {
      return false;
    }
    // The final literal group can contain up to seven padding indices.
    auto const count = literal ? min(units * 8, remaining) : units;
    auto const bytes = literal ? static_cast<size_t>(units) * bits : (bits + 7) / 8;
    if (bytes > static_cast<size_t>(end - cur)) { return false; }
    if (!literal && cur - start > 1 && cur - start <= 5 && remaining <= 0x7fffffffu &&
        end - start <= 0x7fffffff && out && !(reinterpret_cast<size_t>(out) & (width - 1))) {
      auto const done = decode_repeated_span<block_size>(
        reinterpret_cast<uint8_t*>(out) + static_cast<size_t>(pos) * width,
        dict,
        dict_size / width,
        width,
        start,
        end - start,
        cur - start,
        bytes,
        remaining,
        t);
      if (done.x) {
        pos += done.x;
        cur = start + done.y;
        continue;
      }
    }
    if (pos == 0 && literal) {
      // The regular path changes no state on failure. Resume with the first
      // already-parsed run, including the usual fallback for short mixed runs.
      uint32_t const header_bytes = cur - start;
      if (width == 4) {
        if (try_regular_literals<block_size>(reinterpret_cast<uint32_t*>(out),
                                             dict,
                                             dict_size / 4,
                                             start,
                                             page,
                                             end,
                                             rows,
                                             units,
                                             header_bytes,
                                             bits,
                                             mask,
                                             t)) {
          return true;
        }
      } else {
        if (try_regular_literals<block_size>(reinterpret_cast<uint2*>(out),
                                             dict,
                                             dict_size / 8,
                                             start,
                                             page,
                                             end,
                                             rows,
                                             units,
                                             header_bytes,
                                             bits,
                                             mask,
                                             t)) {
          return true;
        }
      }
    }
    // Once a prefix is decoded, falling back would restart the entire page.
    // The native tail handles partial warps with a checked per-thread bound.
    if (count < cudf::detail::warp_size && count < remaining && (pos == 0 || literal)) {
      return false;
    }

    if (width == 4) {
      decode_native_run<block_size>(reinterpret_cast<uint32_t*>(out) + pos,
                                    dict,
                                    dict_size / 4,
                                    cur,
                                    page,
                                    end,
                                    count,
                                    bits,
                                    mask,
                                    literal,
                                    t);
    } else {
      decode_native_run<block_size>(reinterpret_cast<uint2*>(out) + pos,
                                    dict,
                                    dict_size / 8,
                                    cur,
                                    page,
                                    end,
                                    count,
                                    bits,
                                    mask,
                                    literal,
                                    t);
    }
    pos += count;
    cur += bytes;
  }
  return true;
}

// Only the fields consumed by the three bounded decoders are live here.
// The four producer warps write disjoint fields. If a stream is unsuitable,
// setup_local_page_info reinitializes the full state before generic decoding.
__device__ inline bool prepare_native_dictionary(full_page_decode_state* s,
                                                 PageInfo const* p,
                                                 device_span<ColumnChunkDesc const> chunks,
                                                 size_t min_row,
                                                 size_t num_rows,
                                                 int t)
{
  // Only these page-local conditions precede all four producers. Resolve
  // the independent pointer chains without waiting for the decimal leaf.
  if ((p->flags & PAGEINFO_FLAGS_DICTIONARY) ||
      (p->encoding != Encoding::RLE_DICTIONARY && p->encoding != Encoding::PLAIN_DICTIONARY) ||
      p->num_input_values <= 0 || p->num_rows != p->num_input_values ||
      p->num_output_nesting_levels != 1 ||
      p->nesting_info_size > max_cacheable_nesting_decode_info) {
    return false;
  }
  auto const& col = chunks[p->chunk_idx];
  auto complete   = [&]() {
    auto const first = col.start_row + p->chunk_row;
    return first >= min_row && first - min_row <= num_rows &&
           static_cast<size_t>(p->num_rows) <= num_rows - (first - min_row) &&
           col.max_nesting_depth == 1 && col.max_level[level_type::REPETITION] == 0;
  };
  bool ready = true;
  if (t == 0) {
    ready = complete();
    if (ready) {
      s->reset_error_code();
      s->setup.page.num_input_values          = p->num_input_values;
      s->setup.page.flags                     = p->flags;
      s->setup.page.repetition_level_encoding = p->repetition_level_encoding;
      s->setup.page.definition_level_encoding = p->definition_level_encoding;
      for (int lvl = 0; lvl < level_type::NUM_LEVEL_TYPES; ++lvl) {
        s->setup.page.lvl_bytes[lvl] = p->lvl_bytes[lvl];
        s->setup.col.level_bits[lvl] = col.level_bits[lvl];
        s->setup.col.max_level[lvl]  = col.max_level[lvl];
      }
      auto cur       = p->page_data;
      auto const end = cur + p->uncompressed_page_size;
      cur += InitLevelSection(s, cur, end, level_type::REPETITION);
      cur += InitLevelSection(s, cur, end, level_type::DEFINITION);
      s->stream.dict_bits  = cur < end ? *cur++ : 0;
      s->stream.data_start = cur;
      s->stream.data_end   = end;
    }
  }
  if (t == cudf::detail::warp_size) {
    auto const type   = col.physical_type;
    bool const narrow = type == Type::INT32 || type == Type::FLOAT;
    auto native       = [&]() {
      if ((!narrow && type != Type::INT64 && type != Type::DOUBLE) || !col.column_data_base ||
          !col.valid_map_base || !complete()) {
        return false;
      }
      if (col.logical_type.has_value()) {
        auto const& lt = *col.logical_type;
        // A native decimal needs no data conversion when its output storage
        // matches the physical integer. Use the same leaf type as full setup.
        bool const decimal = lt.type == LogicalType::DECIMAL;
        if ((decimal && (!p->nesting ||
                         !((type == Type::INT32 && p->nesting[0].type == type_id::DECIMAL32) ||
                           (type == Type::INT64 && p->nesting[0].type == type_id::DECIMAL64)))) ||
            (!decimal && type == Type::INT32 &&
             (lt.is_time_millis() || (lt.type == LogicalType::INTEGER && lt.bit_width() != 32)))) {
          return false;
        }
      }
      if (type == Type::INT64 && col.ts_clock_rate &&
          calc_timestamp_scale(col.logical_type, col.ts_clock_rate) != 0) {
        return false;
      }
      return true;
    };
    ready = native();
    if (ready) {
      auto const first           = col.start_row + p->chunk_row;
      auto& ni                   = s->nesting.nesting_decode_cache[0];
      auto const offset          = first - min_row;
      auto const width           = narrow ? 4 : 8;
      auto* const data           = static_cast<uint8_t*>(col.column_data_base[0]);
      auto* const valid          = col.valid_map_base[0];
      ni.data_out                = data ? data + offset * width : nullptr;
      ni.valid_map               = valid ? valid + (offset >> 5) : nullptr;
      ni.valid_map_offset        = static_cast<int32_t>(offset & 31u);
      ni.null_count              = 0;
      s->output_cvt.dtype_len    = width;
      s->output_cvt.dtype_len_in = width;
      s->output_cvt.ts_scale     = 0;
      s->nesting.nesting_info    = &ni;
    }
  }
  if (t == 2 * cudf::detail::warp_size) {
    ready = col.dict_page && !col.str_dict_index && complete();
    if (ready) {
      s->stream.dict_base = col.dict_page->page_data;
      s->stream.dict_size = col.dict_page->uncompressed_page_size;
    }
  }
  if (t == 3 * cudf::detail::warp_size) {
    s->setup.first_row                      = 0;
    s->setup.num_rows                       = p->num_rows;
    s->setup.page.page_data                 = p->page_data;
    s->setup.page.num_output_nesting_levels = 1;
    s->setup.page.nesting_decode            = p->nesting_decode;
    s->setup.col.physical_type              = col.physical_type;
    s->setup.col.max_nesting_depth          = 1;
  }
  // Publish and vote together. Even on rejection all producer writes are
  // ordered before generic setup overwrites the shared state.
  return __syncthreads_and(ready) != 0;
}

/**
 * @brief Kernel for computing fixed width column data stored in the pages
 *
 * This function will write the page data and the page data's validity to the
 * output specified in the page's column chunk. If necessary, additional
 * conversion will be performed to translate from the Parquet datatype to
 * desired output datatype.
 *
 * @param pages List of pages
 * @param chunks List of column chunks
 * @param min_row Row index to start reading at
 * @param num_rows Maximum number of rows to read
 * @param page_mask Boolean vector indicating which pages need to be decoded
 * @param initial_str_offsets Vector to store the initial offsets for large nested string cols
 * @param page_string_offset_indices Device span of offsets, indexed per-page, into the column's
 * string offset buffer
 * @param error_code Error code to set if an error is encountered
 */
template <typename level_t, int decode_block_size_t, decode_kernel_mask kernel_mask_t>
__device__ __forceinline__ void decode_page_body(
  PageInfo* pages,
  device_span<ColumnChunkDesc const> chunks,
  size_t min_row,
  size_t num_rows,
  cudf::device_span<bool const> page_mask,
  cudf::device_span<size_t> initial_str_offsets,
  cudf::device_span<size_t const> page_string_offset_indices,
  kernel_error::pointer error_code)
{
  constexpr bool has_dict_t     = has_dict<kernel_mask_t>();
  constexpr bool has_bools_t    = has_bools<kernel_mask_t>();
  constexpr bool has_nesting_t  = has_nesting<kernel_mask_t>();
  constexpr bool has_lists_t    = has_lists<kernel_mask_t>();
  constexpr bool split_decode_t = is_split_decode<kernel_mask_t>();
  constexpr bool has_strings_t =
    (static_cast<uint32_t>(kernel_mask_t) & STRINGS_MASK_NON_DELTA) != 0;
  constexpr bool is_dict_int32_t = is_dict_int32_output<kernel_mask_t>();

  // Amortize per-batch synchronization over more rows for flat dictionary pages.
  // Keep the validity and dictionary rings large enough for an entire batch.
  constexpr int values_per_thread   = kernel_mask_t == decode_kernel_mask::FIXED_WIDTH_DICT ? 4 : 2;
  constexpr int rolling_buf_size    = decode_block_size_t * values_per_thread;
  constexpr int rle_run_buffer_size = rle_stream_required_run_buffer_size<decode_block_size_t>();

  __shared__ __align__(16) full_page_decode_state state_g;
  constexpr bool use_dict_buffers = has_dict_t || has_bools_t;
  using state_buf_t               = page_state_buffers_s<rolling_buf_size,  // size of nz_idx buffer
                                           use_dict_buffers ? rolling_buf_size : 1,
                                                         1>;
  __shared__ __align__(16) state_buf_t state_buffers;

  auto const block   = cg::this_thread_block();
  auto* const s      = &state_g;
  auto* const sb     = &state_buffers;
  int const page_idx = cg::this_grid().block_rank();
  int const t        = block.thread_rank();
  PageInfo* pp       = &pages[page_idx];

  if (!(BitAnd(pages[page_idx].kernel_mask, kernel_mask_t))) { return; }

  // Exit early if the page is pruned
  if (page_mask.size() > 0 and not page_mask[page_idx]) { return; }

  if constexpr (kernel_mask_t == decode_kernel_mask::FIXED_WIDTH_DICT) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // An L2 hint only. Never round the range out past either page edge.
    if (t < 1 && pp->uncompressed_page_size > 0) {
      constexpr uint32_t stripe = 16384;
      auto const p              = __cvta_generic_to_global(pp->page_data);
      uint32_t const length     = pp->uncompressed_page_size;
      uint32_t const offset     = ((0u - static_cast<uint32_t>(p)) & 15u) + t * stripe;
      if (offset < length) {
        uint32_t const size = min(stripe, length - offset) & ~15u;
        if (size) {
          asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                       :
                       : "l"(p + offset), "r"(size)
                       : "memory");
        }
      }
    }
#endif
  }

  // must come after the kernel mask check
  [[maybe_unused]] null_count_back_copier _{s, t};

  if constexpr (kernel_mask_t == decode_kernel_mask::FIXED_WIDTH_DICT) {
    static_assert(decode_block_size_t >= 4 * cudf::detail::warp_size);
    if (prepare_native_dictionary(s, pp, chunks, min_row, num_rows, t)) {
      if (s->setup.error == 0 && s->nesting.nesting_info[0].data_out) {
        if (should_process_nulls(s)) {
          auto const levels =
            reinterpret_cast<level_t*>(pp->lvl_decode_buf[level_type::DEFINITION]);
          // Cropped reads may predecode fewer levels than the encoded page.
          if (pp->num_decoded_level_values >= pp->num_input_values &&
              try_decode_bounded_compact_dictionary<decode_block_size_t>(s, sb, levels, t)) {
            return;
          }
        } else if (try_decode_direct_dictionary<decode_block_size_t>(s, t) ||
                   try_decode_queued_runs<decode_block_size_t>(s, sb, t)) {
          return;
        }
      }
      // Order scratch reuse and any partial stores before generic replay.
      block.sync();
    }
  }

  // Setup local page info
  if (!setup_local_page_info(s,
                             pp,
                             chunks,
                             min_row,
                             num_rows,
                             mask_filter{kernel_mask_t},
                             page_processing_stage::DECODE)) {
    return;
  }

  bool const process_nulls = should_process_nulls(s);

  // shared buffer. all shared memory is suballocated out of here
  constexpr int rle_run_buffer_bytes =
    cuda::round_up(rle_run_buffer_size * sizeof(rle_run), size_t{16});
  constexpr int shared_buf_size = cuda::std::max(
    1, rle_run_buffer_bytes * (static_cast<int>(has_dict_t) + static_cast<int>(has_bools_t)));
  __shared__ __align__(16) uint8_t shared_buf[shared_buf_size];

  // setup all shared memory buffers
  int shared_offset = 0;

  auto dict_runs = reinterpret_cast<rle_run*>(shared_buf + shared_offset);
  if constexpr (has_dict_t) { shared_offset += rle_run_buffer_bytes; }

  auto bool_runs = reinterpret_cast<rle_run*>(shared_buf + shared_offset);

  // get the level data
  auto* const def = reinterpret_cast<level_t*>(pp->lvl_decode_buf[level_type::DEFINITION]);
  auto* const rep = reinterpret_cast<level_t*>(pp->lvl_decode_buf[level_type::REPETITION]);

  rle_stream<uint32_t, decode_block_size_t, rolling_buf_size> dict_stream{dict_runs};
  if constexpr (has_dict_t) {
    dict_stream.init(block,
                     s->stream.dict_bits,
                     s->stream.data_start,
                     s->stream.data_end,
                     sb->dict_idx,
                     s->setup.page.num_input_values);
  }

  // Use dictionary stream memory for bools
  rle_stream<uint32_t, decode_block_size_t, rolling_buf_size> bool_stream{bool_runs};
  bool bools_are_rle_stream = (s->stream.dict_run == 0);
  if constexpr (has_bools_t) {
    if (bools_are_rle_stream) {
      bool_stream.init(block,
                       1,
                       s->stream.data_start,
                       s->stream.data_end,
                       sb->dict_idx,
                       s->setup.page.num_input_values);
    }
  }
  block.sync();

  // We use two counters in the loop below: processed_count and valid_count.
  // - processed_count: number of values out of num_input_values that we have decoded so far.
  //   the definition stream returns the number of total rows it has processed in each call
  //   to decode_next and we accumulate in process_count.
  // - valid_count: number of non-null values we have decoded so far. In each iteration of the
  //   loop below, we look at the number of valid items (which could be all for non-nullable),
  //   and valid_count is that running count.
  int processed_count         = 0;
  int valid_count             = 0;
  size_t string_output_offset = 0;
  int const init_valid_map_offset =
    s->nesting.nesting_info[s->setup.col.max_nesting_depth - 1].valid_map_offset;

  // Skip ahead in the decoding so that we don't repeat work
  skip_ahead_in_decoding<decode_block_size_t,
                         rolling_buf_size,
                         has_lists_t,
                         has_dict_t,
                         has_bools_t,
                         has_nesting_t,
                         level_t>(s,
                                  dict_stream,
                                  bool_stream,
                                  bools_are_rle_stream,
                                  process_nulls,
                                  def,
                                  processed_count,
                                  valid_count);

  // the core loop. decode batches of level stream data using rle_stream objects
  // and pass the results to decode_values
  // For chunked reads we may not process all of the rows on the page; if not stop early
  int const first_row = s->setup.first_row;
  int const last_row  = first_row + s->setup.num_rows;
  // Without lists, rows are values: stop once the last row is decoded, rather than at the end of
  // the page. Lists may still have values of the last row to decode
  auto const has_rows_to_decode = [&] {
    if constexpr (has_lists_t) {
      return s->progress.input_row_count <= last_row;
    } else {
      return s->progress.input_row_count < last_row;
    }
  };
  while ((s->setup.error == 0) && (processed_count < s->setup.page.num_input_values) &&
         has_rows_to_decode()) {
    int next_valid_count;
    block.sync();
    processed_count += min(rolling_buf_size, s->setup.page.num_input_values - processed_count);

    // only need to process definition levels if this is a nullable column
    if (process_nulls) {
      if constexpr (has_lists_t) {
        next_valid_count =
          update_validity_and_row_indices_lists<decode_block_size_t, true, level_t>(
            processed_count, s, sb, def, rep, t);
      } else if constexpr (has_nesting_t) {
        next_valid_count = update_validity_and_row_indices_nested<decode_block_size_t, level_t>(
          processed_count, s, sb, def, t);
      } else {
        next_valid_count = update_validity_and_row_indices_flat<decode_block_size_t, level_t>(
          processed_count, s, sb, def, t);
      }
    }
    // if we wanted to split off the skip_rows/num_rows case into a separate kernel, we could skip
    // this function call entirely since all it will ever generate is a mapping of (i -> i) for
    // nz_idx.  decode_fixed_width_values would be the only work that happens.
    else {
      if constexpr (has_lists_t) {
        next_valid_count =
          update_validity_and_row_indices_lists<decode_block_size_t, false, level_t>(
            processed_count, s, sb, nullptr, rep, t);
      } else {
        // direct copy: no nulls, no lists, no need to update validity or row indices
        // This ASSUMES that s->progress.row_index_lower_bound is always -1!
        // Its purpose is to handle rows than span page boundaries, which only happen for lists.
        int const capped_target_value_count = min(processed_count, last_row);
        if (t == 0) { s->progress.input_row_count = capped_target_value_count; }
        next_valid_count = capped_target_value_count;
      }
    }
    block.sync();

    // We want to limit the number of dictionary/bool/string items we decode,
    // that correspond to the rows we have processed in this iteration that are valid.
    // We know the number of valid rows to process with: next_valid_count - valid_count.
    if constexpr (has_dict_t) {
      dict_stream.decode_next(t, next_valid_count - valid_count);
      block.sync();
    } else if constexpr (has_bools_t) {
      if (bools_are_rle_stream) {
        bool_stream.decode_next(t, next_valid_count - valid_count);
      } else {
        auto const target_pos = next_valid_count + s->setup.page.skipped_leaf_values;
        bool_plain_decode(s, sb, target_pos, block);
        if (t == 0) { s->progress.dict_pos = target_pos; }
      }
      block.sync();
    }

    auto decode_values = [&]<copy_mode copy_mode_t>() {
      if constexpr (is_dict_int32_t) {
        decode_dict_indices_as_int32<decode_block_size_t, has_lists_t, copy_mode_t>(
          s, sb, valid_count, next_valid_count, t);
      } else if constexpr (has_strings_t) {
        uint32_t* const str_offsets =
          s->setup.col.column_string_offset_base + page_string_offset_indices[page_idx];
        string_output_offset =
          decode_strings<decode_block_size_t, has_dict_t, has_lists_t, split_decode_t, copy_mode_t>(
            s, sb, valid_count, next_valid_count, t, str_offsets, string_output_offset);
      } else if constexpr (split_decode_t) {
        decode_fixed_width_split_values<decode_block_size_t, has_lists_t, copy_mode_t>(
          s, sb, valid_count, next_valid_count, t);
      } else {
        decode_fixed_width_values<decode_block_size_t, has_lists_t, copy_mode_t>(
          s, sb, valid_count, next_valid_count, t);
      }
    };

    if constexpr (has_lists_t) {
      decode_values.template operator()<copy_mode::INDIRECT>();
    } else {
      if (process_nulls) {
        decode_values.template operator()<copy_mode::INDIRECT>();
      } else {
        decode_values.template operator()<copy_mode::DIRECT>();
      }
    }

    // A timestamp overflow under THROW is reported per thread from decode_values. Make every thread
    // agree on setup.error before the loop test. The branch is uniform across the block
    if (s->setup.col.ts_overflow_policy == overflow_policy::THROW) { block.sync(); }

    valid_count = next_valid_count;
  }

  // Zero-fill null positions after decoding valid values
  if constexpr (has_strings_t || has_lists_t || is_dict_int32_t) {
    if (process_nulls) {
      uint32_t const dtype_len = [&]() -> uint32_t {
        if constexpr (is_dict_int32_t) { return sizeof(int32_t); }
        if constexpr (has_strings_t) { return sizeof(cudf::size_type); }
        return s->output_cvt.dtype_len;
      }();
      int const num_values = [&]() {
        if constexpr (has_lists_t) {
          auto const& ni = s->nesting.nesting_info[s->setup.col.max_nesting_depth - 1];
          return ni.valid_map_offset - init_valid_map_offset;
        } else {
          return s->setup.num_rows;
        }
      }();
      zero_fill_null_positions_shared<decode_block_size_t>(
        s, dtype_len, init_valid_map_offset, num_values, t);
    }
  }

  if constexpr (has_strings_t) {
    // For large strings, update the initial string buffer offset to be used during large string
    // column construction. Otherwise, convert string sizes to final offsets.

    if constexpr (!has_lists_t) {
      if (!process_nulls) {
        if (t == 0) {
          s->nesting.nesting_info[s->setup.col.max_nesting_depth - 1].value_count =
            s->progress.input_row_count;
        }
        block.sync();
      }
    }

    if (s->setup.col.is_large_string_col) {
      // page.chunk_idx are ordered by input_col_idx and row_group_idx respectively.
      auto const chunks_per_rowgroup = initial_str_offsets.size();
      auto const input_col_idx       = pages[page_idx].chunk_idx % chunks_per_rowgroup;
      compute_initial_large_strings_offset<has_lists_t>(s, initial_str_offsets[input_col_idx]);
    } else {
      convert_small_string_lengths_to_offsets<decode_block_size_t, has_lists_t>(s);
    }
  }

  if (t == 0 and s->setup.error != 0) { set_error(s->setup.error, error_code); }
}

template <typename level_t, int decode_block_size_t, decode_kernel_mask kernel_mask_t>
CUDF_KERNEL void __launch_bounds__(decode_block_size_t,
                                   (kernel_mask_t == decode_kernel_mask::FIXED_WIDTH_DICT
                                      ? 1280 / decode_block_size_t
                                      : 8))
  decode_page_data_generic(PageInfo* pages,
                           device_span<ColumnChunkDesc const> chunks,
                           size_t min_row,
                           size_t num_rows,
                           cudf::device_span<bool const> page_mask,
                           cudf::device_span<size_t> initial_str_offsets,
                           cudf::device_span<size_t const> page_string_offset_indices,
                           kernel_error::pointer error_code)
{
  decode_page_body<level_t, decode_block_size_t, kernel_mask_t>(pages,
                                                                chunks,
                                                                min_row,
                                                                num_rows,
                                                                page_mask,
                                                                initial_str_offsets,
                                                                page_string_offset_indices,
                                                                error_code);
}

// Optional flat columns need both rank and scatter state. Give this
// launch its own register budget without changing the required-page grid.
namespace optional_pages {
template <typename level_t, int decode_block_size_t, decode_kernel_mask kernel_mask_t>
CUDF_KERNEL void __launch_bounds__(decode_block_size_t, 8)
  decode_page_data_generic(PageInfo* pages,
                           device_span<ColumnChunkDesc const> chunks,
                           size_t min_row,
                           size_t num_rows,
                           cudf::device_span<bool const> page_mask,
                           cudf::device_span<size_t> initial_str_offsets,
                           cudf::device_span<size_t const> page_string_offset_indices,
                           kernel_error::pointer error_code)
{
  decode_page_body<level_t, decode_block_size_t, kernel_mask_t>(pages,
                                                                chunks,
                                                                min_row,
                                                                num_rows,
                                                                page_mask,
                                                                initial_str_offsets,
                                                                page_string_offset_indices,
                                                                error_code);
}
}  // namespace optional_pages

}  // anonymous namespace

template <decode_kernel_mask mask>
using kernel_tag_t = std::integral_constant<decode_kernel_mask, mask>;

template <int value>
using int_tag_t = std::integral_constant<int, value>;

/**
 * @copydoc cudf::io::paruquet::detail::decode_page_data
 */
void decode_page_data(cudf::detail::hostdevice_span<PageInfo> pages,
                      cudf::detail::hostdevice_span<ColumnChunkDesc const> chunks,
                      size_t num_rows,
                      size_t min_row,
                      int level_type_size,
                      decode_kernel_mask kernel_mask,
                      cudf::device_span<bool const> page_mask,
                      cudf::device_span<size_t> initial_str_offsets,
                      cudf::device_span<size_t const> page_string_offset_indices,
                      kernel_error::pointer error_code,
                      cuda::stream_ref stream)
{
  // No template parameters on lambdas until C++20, so use type tags instead
  auto launch_kernel = [&](auto block_size_tag, auto kernel_mask_tag) {
    constexpr int decode_block_size   = decltype(block_size_tag)::value;
    constexpr decode_kernel_mask mask = decltype(kernel_mask_tag)::value;

    dim3 dim_block(decode_block_size, 1);
    dim3 dim_grid(pages.size(), 1);  // 1 threadblock per page

    if (level_type_size == 1) {
      decode_page_data_generic<uint8_t, decode_block_size, mask>
        <<<dim_grid, dim_block, 0, stream.get()>>>(pages.device_ptr(),
                                                   chunks,
                                                   min_row,
                                                   num_rows,
                                                   page_mask,
                                                   initial_str_offsets,
                                                   page_string_offset_indices,
                                                   error_code);
      CUDF_CUDA_TRY(cudaGetLastError());
    } else {
      decode_page_data_generic<uint16_t, decode_block_size, mask>
        <<<dim_grid, dim_block, 0, stream.get()>>>(pages.device_ptr(),
                                                   chunks,
                                                   min_row,
                                                   num_rows,
                                                   page_mask,
                                                   initial_str_offsets,
                                                   page_string_offset_indices,
                                                   error_code);
      CUDF_CUDA_TRY(cudaGetLastError());
    }
  };

  switch (kernel_mask) {
    case decode_kernel_mask::FIXED_WIDTH_NO_DICT:
      launch_kernel(int_tag_t<128>{}, kernel_tag_t<decode_kernel_mask::FIXED_WIDTH_NO_DICT>{});
      break;
    case decode_kernel_mask::FIXED_WIDTH_NO_DICT_NESTED:
      launch_kernel(int_tag_t<128>{},
                    kernel_tag_t<decode_kernel_mask::FIXED_WIDTH_NO_DICT_NESTED>{});
      break;
    case decode_kernel_mask::FIXED_WIDTH_NO_DICT_LIST:
      launch_kernel(int_tag_t<128>{}, kernel_tag_t<decode_kernel_mask::FIXED_WIDTH_NO_DICT_LIST>{});
      break;
    case decode_kernel_mask::FIXED_WIDTH_DICT: {
      // Keep one CTA per page. Give a page more independent warps if the entire
      // grid can be resident with the larger CTA on the active device.
      constexpr auto flat = decode_kernel_mask::FIXED_WIDTH_DICT;
      // The host reader already owns the immutable column descriptors.
      // Limit the alternative shape to a homogeneous optional flat launch.
      // Mixed schemas and every page guard use the normal decoder contract.
      bool optional = chunks.size() != 0;
      for (size_t i = 0; optional && i < chunks.size(); ++i) {
        auto const& col = chunks.host_ptr()[i];
        optional = col.max_nesting_depth == 1 && col.max_level[level_type::REPETITION] == 0 &&
                   col.max_level[level_type::DEFINITION] > 0;
      }
      if (optional) {
        auto launch_optional = [&]<typename Level>() {
          optional_pages::decode_page_data_generic<Level, 128, flat>
            <<<dim3(pages.size(), 1), dim3(128, 1), 0, stream.get()>>>(pages.device_ptr(),
                                                                       chunks,
                                                                       min_row,
                                                                       num_rows,
                                                                       page_mask,
                                                                       initial_str_offsets,
                                                                       page_string_offset_indices,
                                                                       error_code);
          CUDF_CUDA_TRY(cudaGetLastError());
        };
        if (level_type_size == 1) {
          launch_optional.template operator()<uint8_t>();
        } else {
          launch_optional.template operator()<uint16_t>();
        }
        break;
      }
      auto const capacity =
        level_type_size == 1
          ? cudf::detail::max_resident_blocks(decode_page_data_generic<uint8_t, 256, flat>, 256)
          : cudf::detail::max_resident_blocks(decode_page_data_generic<uint16_t, 256, flat>, 256);
      if (capacity > 0 && pages.size() <= static_cast<size_t>(capacity)) {
        launch_kernel(int_tag_t<256>{}, kernel_tag_t<flat>{});
      } else {
        launch_kernel(int_tag_t<128>{}, kernel_tag_t<flat>{});
      }
      break;
    }
    case decode_kernel_mask::FIXED_WIDTH_DICT_NESTED:
      launch_kernel(int_tag_t<128>{}, kernel_tag_t<decode_kernel_mask::FIXED_WIDTH_DICT_NESTED>{});
      break;
    case decode_kernel_mask::FIXED_WIDTH_DICT_LIST:
      launch_kernel(int_tag_t<128>{}, kernel_tag_t<decode_kernel_mask::FIXED_WIDTH_DICT_LIST>{});
      break;
    case decode_kernel_mask::BYTE_STREAM_SPLIT_FIXED_WIDTH_FLAT:
      launch_kernel(int_tag_t<128>{},
                    kernel_tag_t<decode_kernel_mask::BYTE_STREAM_SPLIT_FIXED_WIDTH_FLAT>{});
      break;
    case decode_kernel_mask::BYTE_STREAM_SPLIT_FIXED_WIDTH_NESTED:
      launch_kernel(int_tag_t<128>{},
                    kernel_tag_t<decode_kernel_mask::BYTE_STREAM_SPLIT_FIXED_WIDTH_NESTED>{});
      break;
    case decode_kernel_mask::BYTE_STREAM_SPLIT_FIXED_WIDTH_LIST:
      launch_kernel(int_tag_t<128>{},
                    kernel_tag_t<decode_kernel_mask::BYTE_STREAM_SPLIT_FIXED_WIDTH_LIST>{});
      break;
    case decode_kernel_mask::BOOLEAN:
      launch_kernel(int_tag_t<128>{}, kernel_tag_t<decode_kernel_mask::BOOLEAN>{});
      break;
    case decode_kernel_mask::BOOLEAN_NESTED:
      launch_kernel(int_tag_t<128>{}, kernel_tag_t<decode_kernel_mask::BOOLEAN_NESTED>{});
      break;
    case decode_kernel_mask::BOOLEAN_LIST:
      launch_kernel(int_tag_t<128>{}, kernel_tag_t<decode_kernel_mask::BOOLEAN_LIST>{});
      break;
    case decode_kernel_mask::STRING:
      launch_kernel(int_tag_t<128>{}, kernel_tag_t<decode_kernel_mask::STRING>{});
      break;
    case decode_kernel_mask::STRING_NESTED:
      launch_kernel(int_tag_t<128>{}, kernel_tag_t<decode_kernel_mask::STRING_NESTED>{});
      break;
    case decode_kernel_mask::STRING_LIST:
      launch_kernel(int_tag_t<128>{}, kernel_tag_t<decode_kernel_mask::STRING_LIST>{});
      break;
    case decode_kernel_mask::STRING_DICT:
      launch_kernel(int_tag_t<128>{}, kernel_tag_t<decode_kernel_mask::STRING_DICT>{});
      break;
    case decode_kernel_mask::STRING_DICT_NESTED:
      launch_kernel(int_tag_t<128>{}, kernel_tag_t<decode_kernel_mask::STRING_DICT_NESTED>{});
      break;
    case decode_kernel_mask::STRING_DICT_LIST:
      launch_kernel(int_tag_t<128>{}, kernel_tag_t<decode_kernel_mask::STRING_DICT_LIST>{});
      break;
    case decode_kernel_mask::STRING_STREAM_SPLIT:
      launch_kernel(int_tag_t<128>{}, kernel_tag_t<decode_kernel_mask::STRING_STREAM_SPLIT>{});
      break;
    case decode_kernel_mask::STRING_STREAM_SPLIT_NESTED:
      launch_kernel(int_tag_t<128>{},
                    kernel_tag_t<decode_kernel_mask::STRING_STREAM_SPLIT_NESTED>{});
      break;
    case decode_kernel_mask::STRING_STREAM_SPLIT_LIST:
      launch_kernel(int_tag_t<128>{}, kernel_tag_t<decode_kernel_mask::STRING_STREAM_SPLIT_LIST>{});
      break;
    case decode_kernel_mask::DICT_INT32:
      launch_kernel(int_tag_t<128>{}, kernel_tag_t<decode_kernel_mask::DICT_INT32>{});
      break;
    default: CUDF_EXPECTS(false, "Kernel type not handled by this function"); break;
  }
}

}  // namespace cudf::io::parquet::detail
