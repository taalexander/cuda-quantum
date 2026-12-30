/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// The requests of every trial and the handler that serves them.
/// `streaming_host.cpp` and `streaming_device.cu` wrap it for the CPU and GPU.

#include "handlers/handler_registry.h"
#include "cudaq/realtime/daemon/dispatcher/cudaq_realtime.h"
#include "cudaq/realtime/daemon/dispatcher/dispatch_kernel_launch.h"
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>

namespace cudaq::realtime::testing::streaming {

inline constexpr const char *kName = "rpc_streaming";
inline constexpr unsigned kSamplesPerWindow = 10;

// The handler tells requests apart by their size, because a sample has no room
// for an operation field. The GPU path uses one payload size for requests and
// replies, and a larger reply would not fit inside the send request.

/// Five 32-bit words model a 20-byte input. The last sample of each window
/// returns the sum of all words in the window.
struct Sample {
  std::uint32_t words[5];
};

/// Asks the handler to prepare for a window or job before its data arrives.
struct Announcement {
  std::uint32_t seed;
};

/// The data of one job. The seed is zero if the job was announced.
struct Job {
  std::uint32_t value, seed;
};
static_assert(sizeof(Announcement) < sizeof(Job) &&
              sizeof(Job) < sizeof(Sample));

using Result = std::uint64_t;

// Each process serves one stream with one synchronous dispatcher.
struct State {
  std::uint32_t seen;      ///< ID of the last request.
  std::uint32_t announced; ///< Number of announcements so far.
  std::uint64_t sum;
  /// Prepared values that wait to be used, oldest first. Zero is a free entry.
  std::uint64_t prepared[2];
};

// How long it takes to decode one window, or to prepare for one window or job.
inline constexpr std::uint64_t kBusyWaitNs = 25'000;

static __host__ __device__ inline std::uint64_t nowNs() {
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

/// Stands in for a decode or a preparation.
static __host__ __device__ inline void busyWait() {
  const auto start = nowNs();
  while (nowNs() - start < kBusyWaitNs) {
  }
}

/// The value that stands in for a preparation. It is part of the result, so a
/// preparation that was skipped, lost or swapped gives a wrong result.
static __host__ __device__ inline std::uint64_t
preparedValue(std::uint32_t seed) {
  return std::uint64_t{seed} * seed;
}

static __host__ __device__ inline void prepare(State &state,
                                               std::uint32_t seed) {
  busyWait();
  state.prepared[state.prepared[0] ? 1 : 0] = preparedValue(seed);
}

static __host__ __device__ inline std::uint64_t takePrepared(State &state) {
  const auto value = state.prepared[0];
  state.prepared[0] = state.prepared[1];
  state.prepared[1] = 0;
  return value;
}

template <typename Message>
static __host__ __device__ inline Message
readMessage(const RPCHeader *request) {
  Message message;
  std::memcpy(&message, request + 1, sizeof(message));
  return message;
}

static __host__ __device__ inline int handleRequest(State &state,
                                                    const RPCHeader *request,
                                                    RPCResponse *reply,
                                                    std::size_t slotSize) {
  reply->result_len = 0;
  if (request->request_id != state.seen + 1 ||
      slotSize < sizeof(RPCResponse) + sizeof(Result))
    return -1;
  ++state.seen;

  Result result;
  if (request->arg_len == sizeof(Sample)) {
    const auto sample = readMessage<Sample>(request);
    for (auto word : sample.words)
      state.sum += word;
    // Announcements have request IDs too, but they are not part of a window.
    const auto samples = state.seen - state.announced;
    if (samples % kSamplesPerWindow != 0)
      return 0;
    result = state.sum;
    state.sum = 0;
#ifdef STREAMING_BACKLOG
    // A window has to be prepared before it can be decoded.
    result += takePrepared(state);
    busyWait();
#endif
  } else if (request->arg_len == sizeof(Announcement)) {
    ++state.announced;
    prepare(state, readMessage<Announcement>(request).seed);
    return 0;
  } else if (request->arg_len == sizeof(Job)) {
    const auto job = readMessage<Job>(request);
    if (job.seed)
      prepare(state, job.seed);
    result = takePrepared(state) + job.value;
  } else {
    return -1;
  }

  std::memcpy(reply + 1, &result, sizeof(result));
  reply->result_len = sizeof(result);
  return 0;
}

inline cudaq_function_entry_t functionEntry(cudaq_dispatch_mode_t mode) {
  cudaq_function_entry_t entry{};
  entry.dispatch_mode = mode;
  entry.schema.num_args = 1;
  entry.schema.args[0].type_id = CUDAQ_TYPE_ARRAY_UINT8;
  entry.schema.num_results = 1;
  entry.schema.results[0].type_id = CUDAQ_TYPE_ARRAY_UINT8;
  return entry;
}

} // namespace cudaq::realtime::testing::streaming
