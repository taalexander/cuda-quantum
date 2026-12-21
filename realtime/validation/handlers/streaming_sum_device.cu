/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "handlers/handler_registry.h"
#include "handlers/streaming_sum.h"
#include "cudaq/realtime/device_code/device_code.h"
#include <cstddef>
#include <cuda_runtime.h>

namespace streaming_sum = cudaq::realtime::testing::streaming_sum;

static __device__ streaming_sum::State state{};

static __device__ int handleStreamingSum(const void *rxSlot, void *txSlot,
                                         std::size_t slotSize) {
  // Only thread zero updates the sum and supplies the dispatcher's status.
  // The single-thread dispatcher also calls this handler from thread zero.
  if (threadIdx.x != 0)
    return 0;
  const auto *request = static_cast<const cudaq::realtime::RPCHeader *>(rxSlot);
  auto *reply = static_cast<cudaq::realtime::RPCResponse *>(txSlot);
  return streaming_sum::accumulateSample(state, request, reply, slotSize);
}
CUDAQ_REALTIME_EXPORT_DEVICE_FUNCTION(handleStreamingSum)

static cudaq_status_t resolve(cudaq_function_entry_t &entry,
                              cudaq_dispatcher_t *dispatcher,
                              cudaq_kernel_type_t kernelType) {
  auto &handler = entry.handler.device_fn_ptr;
  if (kernelType == CUDAQ_KERNEL_UNIFIED)
    return cudaq_dispatcher_get_device_handler(dispatcher, "handleStreamingSum",
                                               &handler);

  // The ring dispatcher runs in this binary's module, so read the pointer
  // from the global defined by CUDAQ_REALTIME_EXPORT_DEVICE_FUNCTION above.
  return cudaMemcpyFromSymbol(&handler, cudaq_rt_device_fn_handleStreamingSum,
                              sizeof(handler)) == cudaSuccess
             ? CUDAQ_OK
             : CUDAQ_ERR_CUDA;
}

static const cudaq::realtime::testing::HandlerRegistrar registrar{
    streaming_sum::kName, streaming_sum::entry(CUDAQ_DISPATCH_DEVICE_CALL),
    &resolve};
