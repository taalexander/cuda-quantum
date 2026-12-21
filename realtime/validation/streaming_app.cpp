/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "handlers/streaming_sum.h"
#include "cudaq/realtime/testing/links/udp_link.h"
#ifdef STREAMING_CPU_ROCE
#include "cudaq/realtime/testing/links/cpu_roce_link.h"
#include "cudaq/realtime/testing/links/gpu_roce_link.h"
#endif
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace cudaq::realtime::testing;
namespace stream = cudaq::realtime::testing::streaming_sum;
using Clock = std::chrono::steady_clock;

static constexpr unsigned warmup = 500;
static constexpr unsigned samples = warmup + 2000;
static_assert(warmup % stream::kSamplesPerResult == 0 &&
              samples % stream::kSamplesPerResult == 0);
// One 64 KiB page on GB200, with room for more than 64 outstanding RPCs.
static constexpr unsigned slots = 256;
static constexpr unsigned slotBytes = 256;

static void connectService(ServiceLink &link, const std::string &transport,
                           const std::string &dispatch) {
  const auto kernel =
      dispatch == "ring" ? CUDAQ_KERNEL_REGULAR : CUDAQ_KERNEL_UNIFIED;
  LinkConfig config{STREAMING_HOST, kernel,    "",
                    slots,          slotBytes, {stream::kName}};
  std::string error;
  if (transport == "udp") {
    if (!bring_up_udp(link, config, error))
      throw std::runtime_error(error);
    return;
  }
#ifdef STREAMING_CPU_ROCE
  const auto topology = roce_test_topology();
  if (auto reason = probe_roce_topology(topology); !reason.empty())
    throw std::runtime_error(reason);
  if (transport == "cpu_roce") {
    if (!bring_up_cpu_roce(link, config, topology, error))
      throw std::runtime_error(error);
    return;
  }
#ifdef STREAMING_DEVICE
  if (transport == "gpu_roce") {
    config.server_binary = STREAMING_DEVICE;
    // Match the GPU bridge validation frame size, including its padding.
    if (!bring_up_gpu_roce(link, config, topology, /*payload_size=*/64, error))
      throw std::runtime_error(error);
    return;
  }
#endif
#endif
  throw std::invalid_argument("Unknown or unavailable transport " + transport);
}

struct Observation {
  Clock::time_point due, post, reply;
  stream::Result result{};
};

static void saveTrace(const std::filesystem::path &path,
                      const std::vector<Observation> &trace) {
  std::ofstream out;
  out.exceptions(std::ios::failbit | std::ios::badbit);
  auto temporary = path;
  temporary += ".part";
  out.open(temporary);
  out << "sample,due_ns,post_ns,reply_ns,handler_ns\n";
  auto ns = [start = trace.front().due](Clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(t - start)
        .count();
  };
  unsigned id = 0;
  for (const auto &s : trace)
    out << ++id << ',' << ns(s.due) << ',' << ns(s.post) << ',' << ns(s.reply)
        << ',' << s.result.handlerNs << '\n';
  out.close();
  std::filesystem::rename(temporary, path);
}

static void recordReply(std::vector<Observation> &trace,
                        const std::uint8_t *slot, Clock::time_point received,
                        unsigned offset, unsigned sent) {
  const auto reply = read_response(slot);
  const auto index = reply.request_id - offset - 1;
  const bool hasSum = reply.request_id % stream::kSamplesPerResult == 0;
  if (reply.magic != cudaq::realtime::RPC_MAGIC_RESPONSE || reply.status != 0 ||
      index >= sent || trace[index].reply != Clock::time_point{} ||
      reply.result_len != (hasSum ? sizeof(stream::Result) : 0))
    throw std::runtime_error("Invalid reply for request " +
                             std::to_string(reply.request_id));
  auto &s = trace[index];
  s.reply = received;
  if (hasSum)
    std::memcpy(&s.result, response_result(slot), sizeof(s.result));
}

// Each group contains consecutive words. Check the sum independently using
// the first and last values, after the timed loop has finished.
static void checkResults(const std::vector<Observation> &trace,
                         unsigned offset) {
  std::uint64_t previous = 0;
  for (unsigned i = stream::kSamplesPerResult; i <= trace.size();
       i += stream::kSamplesPerResult) {
    const auto &result = trace[i - 1].result;
    constexpr auto count = stream::kSamplesPerResult * stream::kWordsPerSample;
    const std::uint64_t last = (offset + i) * stream::kWordsPerSample;
    const auto first = last - count + 1;
    const auto expectedSum = (first + last) * count / 2;
    if (result.sum != expectedSum || result.handlerNs <= previous)
      throw std::runtime_error("Incorrect sum or timestamp at request " +
                               std::to_string(offset + i));
    previous = result.handlerNs;
  }
}

static void runTrial(RingClient &ring, unsigned offset, unsigned periodUs,
                     unsigned depth, const std::filesystem::path &path) {
  using namespace std::chrono_literals;
  std::vector<Observation> trace(samples);
  const auto start = Clock::now() + 1ms;
  for (unsigned i = 0; i < samples; ++i)
    trace[i].due = start + i * std::chrono::microseconds(periodUs);

  // Keep the original schedule under backpressure. Depth limits how far we
  // can post ahead of the oldest unanswered request. A later reply alone
  // does not let us reuse its slot.
  unsigned oldest = 0, sent = 0;
  auto deadline = start + 5s;
  while (oldest < samples) {
    const auto now = Clock::now();
    if (now > deadline) {
      const auto received = std::count_if(
          trace.begin(), trace.begin() + sent,
          [](const Observation &s) { return s.reply != Clock::time_point{}; });
      throw std::runtime_error("No progress for 5 s at sample " +
                               std::to_string(oldest + 1) + " (request " +
                               std::to_string(offset + oldest + 1) + "), " +
                               std::to_string(sent) + " posted, " +
                               std::to_string(received) + " replies");
    }
    if (const auto *slot = ring.try_response()) {
      const auto received = Clock::now();
      recordReply(trace, slot, received, offset, sent);
      ring.release_response();
      while (oldest < sent && trace[oldest].reply != Clock::time_point{})
        ++oldest;
      deadline = received + 5s;
    } else if (sent < samples && sent - oldest < depth &&
               now >= trace[sent].due && ring.request_slot_available()) {
      stream::Sample sample;
      auto value = (offset + sent) * stream::kWordsPerSample;
      for (auto &word : sample.words)
        word = ++value;
      trace[sent].post = Clock::now();
      if (!ring.post(stream::request(offset + sent + 1),
                     {reinterpret_cast<const char *>(&sample), sizeof(sample)}))
        throw std::runtime_error("Sample exceeds the request slot");
      ++sent;
    }
  }
  checkResults(trace, offset);
  saveTrace(path, trace);
}

static unsigned positiveNumber(std::string_view text, unsigned limit) {
  unsigned n = 0;
  const auto end = text.data() + text.size();
  auto parsed = std::from_chars(text.data(), end, n);
  if (parsed.ec != std::errc{} || parsed.ptr != end || !n || n > limit)
    throw std::invalid_argument("Expected 1 to " + std::to_string(limit) +
                                ", got " + std::string(text));
  return n;
}

int main(int argc, char **argv) try {
  if (argc != 3 && argc != 5) {
    std::cout
        << "Usage: streaming_app <udp|cpu_roce|gpu_roce> <ring|unified> "
           "[interval_us depth]\n"
           "Omit both numbers to sweep all intervals and depths. Set "
           "CUDAQ_REALTIME_STREAMING_OUTPUT to choose the CSV directory.\n";
    return argc == 2 && std::string_view(argv[1]) == "--help" ? 0 : 2;
  }
  std::vector<unsigned> intervals{100, 20, 10, 5, 2, 1};
  std::vector<unsigned> depths{1, 3, 8, 16, 32, 64};
  if (argc == 5) {
    // Keep a single trial within the server's 120 second lifetime.
    intervals = {positiveNumber(argv[3], 10000)};
    depths = {positiveNumber(argv[4], slots - 1)};
  }
  const std::string transport = argv[1], dispatch = argv[2];
  if (transport != "udp" && transport != "cpu_roce" && transport != "gpu_roce")
    throw std::invalid_argument("Choose udp, cpu_roce or gpu_roce");
  if (dispatch != "ring" && dispatch != "unified")
    throw std::invalid_argument("Choose ring or unified");

  const char *dir = std::getenv("CUDAQ_REALTIME_STREAMING_OUTPUT");
  const std::filesystem::path output = dir ? dir : ".";
  std::filesystem::create_directories(output);
  struct Trial {
    unsigned interval, depth;
    std::filesystem::path path;
  };
  std::vector<Trial> trials;
  for (auto interval : intervals) {
    for (auto depth : depths) {
      const auto file = transport + "-" + dispatch + "-" +
                        std::to_string(interval) + "us-" +
                        std::to_string(depth) + ".csv";
      trials.push_back({interval, depth, output / file});
    }
  }
  // If setup or a trial fails, later settings must not show old results.
  for (const auto &trial : trials)
    if (std::filesystem::is_regular_file(trial.path))
      std::filesystem::remove(trial.path);

  ServiceLink link;
  connectService(link, transport, dispatch);
  unsigned offset = 0;
  for (const auto &trial : trials) {
    std::cout << "Measuring " << trial.path.filename().string() << std::endl;
    runTrial(link.ring(), offset, trial.interval, trial.depth, trial.path);
    offset += samples;
  }
  if (link.stop_and_read_processed() != offset)
    throw std::runtime_error("Unexpected server request count\n" +
                             link.server().output());
  return 0;
} catch (const std::exception &error) {
  std::cerr << "Streaming failed: " << error.what() << '\n';
  return 1;
}
