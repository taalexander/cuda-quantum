/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "handlers/increment.h"
#include "qsc_program.h"
#include <chrono>
#include <cstdint>
#include <cstring>
#include <gtest/gtest.h>
#include <stdexcept>
#include <stop_token>
#include <thread>

using namespace cudaq::realtime::testing;

namespace {
struct IncrementProgram {
  using Result = char;
  unsigned count;
  unsigned offset = 0;

  auto dueAfter(unsigned posted) const {
    return std::chrono::microseconds(posted);
  }

  bool canPost(unsigned posted, unsigned oldest) const {
    return posted - oldest < 2;
  }

  QscRequest<char> next(unsigned posted) const {
    return {increment::request(offset + posted + 1), char('a' + posted)};
  }

  char onReply(const cudaq::realtime::RPCResponse &reply,
               const std::uint8_t *bytes) const {
    EXPECT_EQ(reply.result_len, 1u);
    return *bytes;
  }
};

class StreamingRunner : public ::testing::Test {
protected:
  static constexpr unsigned slots = 3, stride = 64;
  std::uint64_t tx[slots]{}, rx[slots]{};
  std::uint8_t requests[slots * stride]{}, replies[slots * stride]{};
  cudaq_ringbuffer_t rings{.rx_stride_sz = stride,
                           .tx_stride_sz = stride,
                           .rx_flags_host = rx,
                           .tx_flags_host = tx,
                           .rx_data_host = replies,
                           .tx_data_host = requests};
  RingClient ring{rings, slots};
  const std::uint64_t txFlags = reinterpret_cast<std::uint64_t>(tx);
  const std::uint64_t rxFlags = reinterpret_cast<std::uint64_t>(rx);

  void replyTo(unsigned sample, unsigned slot) {
    const auto *in = requests + (sample - 1) * stride;
    cudaq::realtime::RPCHeader header;
    std::memcpy(&header, in, sizeof(header));
    auto *out = replies + slot * stride;
    cudaq::realtime::RPCResponse reply{};
    reply.magic = cudaq::realtime::RPC_MAGIC_RESPONSE;
    reply.request_id = header.request_id;
    reply.result_len = 1;
    std::memcpy(out, &reply, sizeof(reply));
    out[sizeof(reply)] = in[sizeof(header)] + 1;
    store_flag(rxFlags, slot, reinterpret_cast<std::uint64_t>(out));
  }
};
} // namespace

TEST_F(StreamingRunner, DepthCountsFromOldestUnansweredRequest) {
  using namespace std::chrono_literals;
  std::jthread peer([&] {
    // Hold the first reply until the third request is overdue.
    ASSERT_TRUE(wait_for_flag(txFlags, 1));
    replyTo(2, 0);
    ASSERT_TRUE(wait_for_flag_clear(rxFlags, 0));
    std::this_thread::sleep_for(1ms);
    replyTo(1, 1);
    ASSERT_TRUE(wait_for_flag(txFlags, 2));
    replyTo(3, 2);
  });
  auto trace = runSoftwareQsc(ring, IncrementProgram{slots, 10});
  EXPECT_EQ(trace[0].result, 'b');
  EXPECT_EQ(trace[1].result, 'c');
  EXPECT_EQ(trace[2].result, 'd');
  for (const auto &sample : trace)
    EXPECT_GE(sample.post, sample.due);
  EXPECT_EQ(trace[2].due - trace[0].due, 2us);
  EXPECT_GE(trace[2].post, trace[0].reply);
  EXPECT_EQ(rx[2], 0u);
}

TEST_F(StreamingRunner, ProgramUsesReplyToGenerateNextRequest) {
  struct Feedback : IncrementProgram {
    char value = 'm';
    bool canPost(unsigned posted, unsigned oldest) const {
      return posted == oldest;
    }
    QscRequest<char> next(unsigned posted) const {
      return {increment::request(posted + 1), value};
    }
    char onReply(const cudaq::realtime::RPCResponse &reply,
                 const std::uint8_t *bytes) {
      value = IncrementProgram::onReply(reply, bytes);
      return value;
    }
  };
  std::jthread peer([&] {
    ASSERT_TRUE(wait_for_flag(txFlags, 0));
    replyTo(1, 0);
    ASSERT_TRUE(wait_for_flag(txFlags, 1));
    replyTo(2, 1);
  });
  auto trace = runSoftwareQsc(ring, Feedback{{2}});
  EXPECT_GE(trace[1].post, trace[0].reply);
  EXPECT_EQ(trace[1].result, 'o');
}

TEST_F(StreamingRunner, LocalSendCompletionDoesNotReleasePeerSlot) {
  using namespace std::chrono_literals;
  struct Unrestricted : IncrementProgram {
    bool canPost(unsigned, unsigned) const { return true; }
  };
  std::jthread peer([&] {
    ASSERT_TRUE(wait_for_flag(txFlags, slots - 1));
    store_flag(txFlags, 0, 0);
    replyTo(2, 0);
    ASSERT_TRUE(wait_for_flag_clear(rxFlags, 0));
    std::this_thread::sleep_for(1ms);
    replyTo(1, 1);
    ASSERT_TRUE(wait_for_flag(txFlags, 0));
    replyTo(3, 2);
    replyTo(1, 0);
  });
  auto trace = runSoftwareQsc(ring, Unrestricted{{slots + 1}});
  EXPECT_GE(trace[3].post, trace[0].reply);
  EXPECT_EQ(trace[3].result, 'e');
}

TEST_F(StreamingRunner, RejectsDuplicateReply) {
  std::jthread peer([&] {
    ASSERT_TRUE(wait_for_flag(txFlags, 1));
    replyTo(1, 0);
    replyTo(1, 1);
  });
  try {
    runSoftwareQsc(ring, IncrementProgram{2});
    FAIL() << "A duplicate counted as the second reply";
  } catch (const std::runtime_error &error) {
    EXPECT_STREQ(error.what(), "Invalid reply for request 1");
  }
}

TEST_F(StreamingRunner, CancellationLeavesBusySlotAlone) {
  using namespace std::chrono_literals;
  tx[1] = reinterpret_cast<std::uint64_t>(requests + stride);
  std::stop_source stop;
  std::jthread peer([&] {
    ASSERT_TRUE(wait_for_flag(txFlags, 0));
    std::this_thread::sleep_for(1ms);
    stop.request_stop();
  });
  try {
    runSoftwareQsc(ring, IncrementProgram{slots}, stop.get_token());
    FAIL() << "The program ignored cancellation";
  } catch (const std::runtime_error &error) {
    EXPECT_STREQ(error.what(), "QSC program canceled");
  }
  EXPECT_EQ(ring.tx_cursor(), 1u);
  EXPECT_EQ(requests[stride], 0u);
}
