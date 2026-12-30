/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "streaming_handler.h"
#include "cudaq/realtime/device_code/device_code.h"
#include <cstddef>
#include <cuda_runtime.h>

namespace streaming = cudaq::realtime::testing::streaming;

static __device__ streaming::State state{};

static __device__ int handleStreaming(const void *rxSlot, void *txSlot,
                                      std::size_t slotSize) {
  // The dispatcher calls this on every thread of its block and takes the
  // status from thread zero, which does all the work.
  if (threadIdx.x != 0)
    return 0;
  const auto *request = static_cast<const cudaq::realtime::RPCHeader *>(rxSlot);
  auto *reply = static_cast<cudaq::realtime::RPCResponse *>(txSlot);
  return streaming::handleRequest(state, request, reply, slotSize);
}
CUDAQ_REALTIME_EXPORT_DEVICE_FUNCTION(handleStreaming)

static cudaq_status_t resolve(cudaq_function_entry_t &entry,
                              cudaq_dispatcher_t *dispatcher,
                              cudaq_kernel_type_t kernelType) {
  auto &handler = entry.handler.device_fn_ptr;
  if (kernelType == CUDAQ_KERNEL_UNIFIED)
    return cudaq_dispatcher_get_device_handler(dispatcher, "handleStreaming",
                                               &handler);

  // The ring dispatcher runs in this binary's module, so read the pointer
  // from the global defined by CUDAQ_REALTIME_EXPORT_DEVICE_FUNCTION above.
  return cudaMemcpyFromSymbol(&handler, cudaq_rt_device_fn_handleStreaming,
                              sizeof(handler)) == cudaSuccess
             ? CUDAQ_OK
             : CUDAQ_ERR_CUDA;
}

// With `CUDAQ_DISPATCH_DEVICE_CALL` the dispatcher waits for the handler, so
// later requests are held up while it decodes or prepares.
// TODO: Also measure the GPU ring path with `CUDAQ_DISPATCH_GRAPH_LAUNCH`,
// where the dispatcher starts a CUDA graph and goes on to the next request.
static const cudaq::realtime::testing::HandlerRegistrar registrar{
    streaming::kName, streaming::functionEntry(CUDAQ_DISPATCH_DEVICE_CALL),
    &resolve};
