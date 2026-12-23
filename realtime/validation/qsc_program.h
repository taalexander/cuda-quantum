/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "cudaq/realtime/testing/ring_client.h"
#include <algorithm>
#include <chrono>
#include <concepts>
#include <cstdint>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace cudaq::realtime::testing {

template <typename Payload>
  requires std::is_trivially_copyable_v<Payload>
struct QscRequest {
  RequestFields fields;
  Payload payload;
};

/// A software quantum system controller (QSC) issues a finite sequence of
/// RPCs. Times are relative to the start of the program. Request IDs start at
/// `offset + 1`. `oldest` is the index of the first unanswered request.
template <typename Program>
concept QscProgram =
    std::default_initializable<typename Program::Result> &&
    requires(Program &program, unsigned posted, unsigned oldest,
             const RPCResponse &reply, const std::uint8_t *data) {
      { program.count } -> std::convertible_to<unsigned>;
      { program.offset } -> std::convertible_to<unsigned>;
      {
        program.dueAfter(posted)
      } -> std::convertible_to<std::chrono::steady_clock::duration>;
      { program.canPost(posted, oldest) } -> std::same_as<bool>;
      QscRequest{program.next(posted)};
      {
        program.onReply(reply, data)
      } -> std::same_as<typename Program::Result>;
    };

template <typename Result>
struct QscObservation {
  std::chrono::steady_clock::time_point due, post, reply;
  Result result{};

  bool replied() const {
    return reply != std::chrono::steady_clock::time_point{};
  }
};

/// Drive a software QSC on a connected endpoint and drain its replies.
/// Call `next` only when the request is due and the slot is free, so post
/// delay includes generation. `onReply` must check the result length and copy
/// any data it needs before the endpoint releases the slot.
///
/// The five-second progress timeout includes waits between requests.
/// After a failure or cancellation, restart with a fresh server and ring.
/// A request may still be in flight.
template <QscProgram Program, typename Endpoint>
auto runSoftwareQsc(Endpoint &endpoint, Program program,
                    std::stop_token stop = {}) {
  using namespace std::chrono_literals;
  using Clock = std::chrono::steady_clock;
  const unsigned count = program.count;
  const unsigned offset = program.offset;
  std::vector<QscObservation<typename Program::Result>> trace(count);
  // Leave time to fill in the schedule before the first request is due.
  const auto start = Clock::now() + 1ms;
  for (unsigned i = 0; i < count; ++i)
    trace[i].due = start + program.dueAfter(i);

  unsigned oldest = 0, sent = 0;
  constexpr auto progressTimeout = 5s;
  auto deadline = start + progressTimeout;
  while (oldest < count) {
    if (stop.stop_requested())
      throw std::runtime_error("QSC program canceled");
    const auto now = Clock::now();
    if (const auto *slot = endpoint.try_response()) {
      const auto received = Clock::now();
      const auto reply = read_response(slot);
      const auto index = reply.request_id - offset - 1;
      if (reply.magic != RPC_MAGIC_RESPONSE || index >= sent ||
          trace[index].replied())
        throw std::runtime_error("Invalid reply for request " +
                                 std::to_string(reply.request_id));
      if (reply.status != 0)
        throw std::runtime_error("Request " + std::to_string(reply.request_id) +
                                 " failed with status " +
                                 std::to_string(reply.status));
      trace[index].reply = received;
      trace[index].result = program.onReply(reply, response_result(slot));
      endpoint.release_response();
      while (oldest < sent && trace[oldest].replied())
        ++oldest;
      deadline = received + progressTimeout;
      continue;
    }
    if (now > deadline) {
      const auto received =
          std::count_if(trace.begin(), trace.begin() + sent,
                        [](const auto &s) { return s.replied(); });
      throw std::runtime_error(
          "No progress for " + std::to_string(progressTimeout.count()) +
          " s at request " + std::to_string(offset + oldest + 1) + ", " +
          std::to_string(sent) + " posted, " + std::to_string(received) +
          " replies");
    }
    if (sent < count && program.canPost(sent, oldest) &&
        now >= trace[sent].due &&
        endpoint.request_slot_available(sent - oldest)) {
      const QscRequest message = program.next(sent);
      if (message.fields.request_id != offset + sent + 1)
        throw std::logic_error("Expected request " +
                               std::to_string(offset + sent + 1) + ", got " +
                               std::to_string(message.fields.request_id));
      const std::string_view payload{
          reinterpret_cast<const char *>(&message.payload),
          sizeof(message.payload)};
      trace[sent].post = Clock::now();
      if (!endpoint.post(message.fields, payload))
        throw std::runtime_error("Request exceeds the slot size");
      ++sent;
    }
  }
  return trace;
}

} // namespace cudaq::realtime::testing
