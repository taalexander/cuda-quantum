/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "streaming_handler.h"
#include <cstddef>

namespace streaming = cudaq::realtime::testing::streaming;

static streaming::State state{};

static void handleStreaming(const void *rxSlot, void *txSlot,
                            std::size_t slotSize) {
  const auto *request = static_cast<const cudaq::realtime::RPCHeader *>(rxSlot);
  auto *reply = static_cast<cudaq::realtime::RPCResponse *>(txSlot);

  reply->magic = cudaq::realtime::RPC_MAGIC_RESPONSE;
  reply->request_id = request->request_id;
  reply->ptp_timestamp = request->ptp_timestamp;
  reply->status = streaming::handleRequest(state, request, reply, slotSize);
}

static const cudaq::realtime::testing::HandlerRegistrar registrar{
    streaming::kName, [] {
      auto entry = streaming::functionEntry(CUDAQ_DISPATCH_HOST_CALL);
      entry.handler.host_fn = &handleStreaming;
      return entry;
    }()};
