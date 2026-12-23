/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.
 * All rights reserved.
 *
 * This source code and the accompanying materials are made available under
 * the terms of the Apache License 2.0 which accompanies this distribution.
 ******************************************************************************/

#pragma once

#include "cudaq/realtime/daemon/dispatcher/dispatch_kernel_launch.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ratio>
#include <stdexcept>
#include <string>

namespace cudaq::realtime::testing::hsb {

constexpr std::uint64_t nanoseconds_per_second = 1'000'000'000;
constexpr unsigned ila_timestamp_bit_offset = 521 % 32;
constexpr std::uint32_t player_timestamp_enable_mask = std::uint32_t{1} << 3;

// The player's ptp_bram_ena bit controls request timestamp insertion.
constexpr bool timestamp_insertion_enabled(std::uint32_t player_enable) {
  return (player_enable & player_timestamp_enable_mask) != 0;
}

// Match the playback tools' {seconds[31:0], nanoseconds[31:0]} encoding.
constexpr std::uint64_t pack_timestamp(std::uint64_t nanoseconds) {
  return (std::uint64_t(std::uint32_t(nanoseconds / nanoseconds_per_second))
          << 32) |
         (nanoseconds % nanoseconds_per_second);
}

// Request and response timestamps use the same host monotonic clock.
inline std::uint64_t monotonic_timestamp() {
  const auto elapsed = std::chrono::steady_clock::now().time_since_epoch();
  return pack_timestamp(
      std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
}

// Stamp the outgoing copy, never the cached BRAM image. Like the FPGA player,
// replace any programmed timestamp on every transmission, including replay.
inline void stamp_request(std::uint8_t *data, std::size_t size,
                          std::uint64_t timestamp) {
  if (size >= sizeof(RPCHeader))
    std::memcpy(data + offsetof(RPCHeader, ptp_timestamp), &timestamp,
                sizeof(timestamp));
}

// ILA bits [584:521] span words 16-18. Word 16's low nine bits are controls.
constexpr std::array<std::uint32_t, 3>
ila_timestamp_words(std::uint64_t timestamp) {
  return {std::uint32_t(timestamp << ila_timestamp_bit_offset),
          std::uint32_t(timestamp >> (32 - ila_timestamp_bit_offset)),
          std::uint32_t(timestamp >> (64 - ila_timestamp_bit_offset))};
}

// The RFSoC player starts the timer when the downstream endpoint accepts
// a window. Reply arrival has no bearing on the next transfer.
struct RfsocTimer {
  using Clock = std::chrono::steady_clock;
  std::uint32_t ticks;
  Clock::time_point due{};

  bool ready(Clock::time_point now) const { return now >= due; }

  void accepted(Clock::time_point now) {
    // Match RF_SOC_TIMER_SCALE in hsb_playback_io.h (322 ticks per us).
    using Tick = std::chrono::duration<std::int64_t, std::ratio<1, 322000000>>;
    due = now + std::chrono::ceil<Clock::duration>(Tick(ticks));
  }
};

// The caller reserves distinct local and remote slots for the entire pass.
// Neither send completions nor received corrections pace the RAM player.
template <typename Send, typename PollSend, typename Receive, typename Stop>
void play_single_pass(unsigned count, std::uint32_t timer, Send send,
                      PollSend poll_send, Receive receive, Stop stop) {
  using Clock = RfsocTimer::Clock;
  constexpr auto timeout = std::chrono::seconds(10);
  RfsocTimer pacing{timer};
  auto deadline = Clock::now() + timeout;
  unsigned sent = 0, completed = 0, received = 0;
  while (completed < count || received < count) {
    if (stop())
      throw std::runtime_error("RFSoC playback canceled");
    const auto now = Clock::now();
    if (now > deadline)
      throw std::runtime_error(
          "RFSoC playback timed out after " + std::to_string(sent) +
          " sends, " + std::to_string(completed) + " send completions and " +
          std::to_string(received) + " replies");
    if (sent < count && pacing.ready(now)) {
      send(sent++);
      pacing.accepted(Clock::now());
      deadline = (sent < count ? pacing.due : Clock::now()) + timeout;
    }
    if (completed < sent && poll_send())
      ++completed;
    if (received < sent && receive(received))
      ++received;
  }
}

// RFSoC ILA bits 520:514 hold the highest valid byte index in this beat.
// Preserve transport padding and mark only the final beat with tlast.
inline std::array<std::uint32_t, 19> capture_beat(const std::uint8_t *data,
                                                  std::size_t remaining,
                                                  std::uint64_t timestamp) {
  std::array<std::uint32_t, 19> words{};
  const auto size = std::min<std::size_t>(remaining, 64);
  std::memcpy(words.data(), data, size);
  const auto stamp = ila_timestamp_words(timestamp);
  std::copy(stamp.begin(), stamp.end(), words.begin() + 16);
  words[16] |= 1u | (remaining <= 64 ? 2u : 0u) |
               (static_cast<std::uint32_t>(size - 1) << 2);
  return words;
}

} // namespace cudaq::realtime::testing::hsb
