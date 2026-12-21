/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "handlers/handler_registry.h"
#include "handlers/streaming_sum.h"
#include <cstddef>

namespace streaming_sum = cudaq::realtime::testing::streaming_sum;

static streaming_sum::State state{};

static void handleStreamingSum(const void *rxSlot, void *txSlot,
                               std::size_t slotSize) {
  const auto *request = static_cast<const cudaq::realtime::RPCHeader *>(rxSlot);
  auto *reply = static_cast<cudaq::realtime::RPCResponse *>(txSlot);

  reply->magic = cudaq::realtime::RPC_MAGIC_RESPONSE;
  reply->request_id = request->request_id;
  reply->ptp_timestamp = request->ptp_timestamp;
  reply->status =
      streaming_sum::accumulateSample(state, request, reply, slotSize);
}

static const cudaq::realtime::testing::HandlerRegistrar registrar{
    streaming_sum::kName, [] {
      auto entry = streaming_sum::entry(CUDAQ_DISPATCH_HOST_CALL);
      entry.handler.host_fn = &handleStreamingSum;
      return entry;
    }()};
