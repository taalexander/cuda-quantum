/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// Five 32-bit words model a 20-byte input. The handler acknowledges each
/// sample and returns the sum of all words after each group of ten.

#include "cudaq/realtime/daemon/dispatcher/cudaq_realtime.h"
#include "cudaq/realtime/daemon/dispatcher/dispatch_kernel_launch.h"
#include "cudaq/realtime/testing/rpc_frame.h"
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace cudaq::realtime::testing::streaming_sum {

inline constexpr const char *kName = "rpc_streaming_sum";
inline constexpr std::uint32_t kSamplesPerResult = 10;

inline constexpr unsigned kWordsPerSample = 5;

struct Sample {
  std::uint32_t words[kWordsPerSample];
};
static_assert(sizeof(Sample) == 20);

struct Result {
  std::uint64_t sum;
  std::uint64_t handlerNs;
};

inline RequestFields request(std::uint32_t id) {
  return RequestFields{RPC_MAGIC_REQUEST, fnv1a_hash(kName), id};
}

// Each process serves one stream with one synchronous dispatcher.
struct State {
  std::uint32_t seen;
  std::uint64_t sum;
};

// Only differences between timestamps from the same handler are meaningful.
static __host__ __device__ inline std::uint64_t handlerTime() {
#ifdef __CUDA_ARCH__
  std::uint64_t ns;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns)::"memory");
  return ns;
#else
  using namespace std::chrono;
  return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch())
      .count();
#endif
}

static __host__ __device__ inline int accumulateSample(State &state,
                                                       const RPCHeader *request,
                                                       RPCResponse *reply,
                                                       std::size_t slotSize) {
  reply->result_len = 0;
  if (request->request_id != state.seen + 1 ||
      request->arg_len != sizeof(Sample) ||
      slotSize < sizeof(RPCResponse) + sizeof(Result))
    return -1;
  Sample sample;
  std::memcpy(&sample, request + 1, sizeof(sample));
  for (auto word : sample.words)
    state.sum += word;
  if (++state.seen % kSamplesPerResult != 0)
    return 0;

  const Result result{state.sum, handlerTime()};
  state.sum = 0;
  std::memcpy(reply + 1, &result, sizeof(result));
  reply->result_len = sizeof(result);
  return 0;
}

inline cudaq_function_entry_t entry(cudaq_dispatch_mode_t mode) {
  constexpr auto bytes = sizeof(Sample);
  cudaq_function_entry_t result{};
  result.dispatch_mode = mode;
  result.schema.num_args = 1;
  result.schema.args[0].type_id = CUDAQ_TYPE_ARRAY_UINT8;
  result.schema.args[0].size_bytes = bytes;
  result.schema.args[0].num_elements = bytes;
  // Only the final sample in each group produces result bytes.
  result.schema.num_results = 1;
  result.schema.results[0].type_id = CUDAQ_TYPE_ARRAY_UINT8;
  return result;
}

} // namespace cudaq::realtime::testing::streaming_sum
