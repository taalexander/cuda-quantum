/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

/// @file streaming_app.cpp
/// @brief Measure how an RPC path handles requests sent on a fixed schedule.
///
/// README.md describes the trials and the CSV files. A trial builds its
/// requests first. One thread then sends each of them when it is due and reads
/// every reply. The file is written only after the last reply.

#include "streaming_handler.h"
#include "cudaq/realtime/testing/links/udp_link.h"
#ifdef STREAMING_ROCE
#include "cudaq/realtime/testing/links/cpu_roce_link.h"
#include "cudaq/realtime/testing/links/gpu_roce_link.h"
#endif
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace cudaq::realtime::testing;
using Clock = std::chrono::steady_clock;

// The GPU path uses one payload size for requests and replies, so this is the
// larger of the two. Its frames are the RPC header and this many bytes. All
// other frames are whole slots.
static constexpr std::size_t payloadBytes =
    std::max(sizeof(streaming::Sample), sizeof(streaming::Result));
static constexpr unsigned slotBytes = 128;
// The pinned HSB copies frames up to these sizes into the send request. The NIC
// has to fetch a larger frame from memory, which adds to every round trip.
static_assert(sizeof(cudaq::realtime::RPCHeader) + payloadBytes <= 44);
static_assert(slotBytes <= 220);
// gpu_roce needs a ring of whole host pages. This one fills a single 64 KiB
// page, the page size on GB200, and has more slots than the sweep needs.
static constexpr unsigned slots = 64 * 1024 / slotBytes;
static constexpr std::chrono::seconds replyTimeout{5};

// Readers of the CSV files skip the first 50 windows, or the first 16 jobs.
static constexpr unsigned windowsPerTrial = 50 + 200;
static constexpr unsigned jobsPerTrial = 16 + 1000;

//===----------------------------------------------------------------------===//
// Trials
//===----------------------------------------------------------------------===//

/// The settings of one trial.
struct Trial {
  std::string name;    ///< Last part of the CSV file name.
  unsigned intervalUs; ///< Time between samples, or between jobs.
  unsigned depth = 16; ///< How far to send ahead of the oldest missing reply.
  /// Backlog trials only. Announce every window ahead of its samples.
  bool prepare = false;
  /// Control trials only. How long before its data each job is announced. Zero
  /// still sends two messages. Without a value, one message carries everything.
  std::optional<unsigned> leadUs = std::nullopt;
};

static Trial sampleTrial(unsigned intervalUs, unsigned depth) {
  return {.name = std::to_string(intervalUs) + "us-" + std::to_string(depth),
          .intervalUs = intervalUs,
          .depth = depth};
}

static std::vector<Trial> sweepTrials() {
  std::vector<Trial> trials;
  for (unsigned intervalUs : {100, 20, 10, 5, 2, 1})
    for (unsigned depth : {1, 3, 8, 16, 32, 64})
      trials.push_back(sampleTrial(intervalUs, depth));
  return trials;
}

static std::vector<Trial> controlTrials() {
  // Leaves room for the longest lead and the job itself.
  constexpr unsigned jobIntervalUs = 200;
  std::vector<Trial> trials;
  for (unsigned leadUs : {0, 5, 10, 15, 20, 25, 30, 50, 100})
    trials.push_back({.name = std::to_string(leadUs) + "us",
                      .intervalUs = jobIntervalUs,
                      .leadUs = leadUs});
  trials.push_back({.name = "inline", .intervalUs = jobIntervalUs});
  return trials;
}

static std::vector<Trial> backlogTrials() {
  std::vector<Trial> trials;
  for (bool prepare : {false, true})
    for (unsigned intervalUs : {20, 12, 10, 8, 7, 6, 5, 4, 3, 2}) {
      auto trial = sampleTrial(intervalUs, /*depth=*/16);
      if (prepare)
        trial.name = "prepare-" + trial.name;
      trial.prepare = prepare;
      trials.push_back(trial);
    }
  return trials;
}

//===----------------------------------------------------------------------===//
// Connection, requests and files, shared by all trials
//===----------------------------------------------------------------------===//

/// One request and what the caller recorded about it. Times count from when the
/// first sample or data is due, so an announcement can be due before zero.
struct Request {
  std::string args;
  std::chrono::nanoseconds due;
  /// The value that the reply must return. Most samples and all announcements
  /// have an empty reply.
  std::optional<std::uint64_t> expected = std::nullopt;
  std::chrono::nanoseconds posted{};
  std::optional<std::chrono::nanoseconds> replied = std::nullopt;
};

static void connectService(ServiceLink &link, const std::string &transport,
                           const LinkConfig &config) {
  std::string error;
  if (transport == "udp") {
    if (!bring_up_udp(link, config, error))
      throw std::runtime_error(error);
    return;
  }
#ifdef STREAMING_ROCE
  const auto topology = roce_test_topology();
  if (auto reason = probe_roce_topology(topology); !reason.empty())
    throw std::runtime_error(reason);
  if (transport == "cpu_roce") {
    if (!bring_up_cpu_roce(link, config, topology, error))
      throw std::runtime_error(error);
    return;
  }
  if (transport == "gpu_roce") {
    if (!bring_up_gpu_roce(link, config, topology, payloadBytes, error))
      throw std::runtime_error(error);
    return;
  }
#endif
  throw std::invalid_argument(
      transport + " needs a build with CUDAQ_REALTIME_ENABLE_HSB_TOOLS=ON");
}

template <typename Message>
static std::string bytes(const Message &message) {
  return {reinterpret_cast<const char *>(&message), sizeof(message)};
}

static void recordReply(std::vector<Request> &requests, unsigned firstId,
                        unsigned sent, const std::uint8_t *slot,
                        std::chrono::nanoseconds received) {
  const auto reply = read_response(slot);
  const auto index = reply.request_id - firstId;
  if (index >= sent)
    throw std::runtime_error("Reply to unknown request " +
                             std::to_string(reply.request_id));
  auto &request = requests[index];
  if (request.replied)
    throw std::runtime_error("Duplicate reply to request " +
                             std::to_string(reply.request_id));
  streaming::Result result{};
  const auto resultSize = request.expected ? sizeof(result) : 0;
  if (reply.magic != cudaq::realtime::RPC_MAGIC_RESPONSE || reply.status != 0 ||
      reply.result_len != resultSize)
    throw std::runtime_error("Invalid reply to request " +
                             std::to_string(reply.request_id) + " (magic " +
                             std::to_string(reply.magic) + ", status " +
                             std::to_string(reply.status) + ", result length " +
                             std::to_string(reply.result_len) + ", expected " +
                             std::to_string(resultSize) + ")");
  std::memcpy(&result, response_result(slot), resultSize);
  if (request.expected && result != *request.expected)
    throw std::runtime_error("Request " + std::to_string(reply.request_id) +
                             " returned a wrong result");
  request.replied = received;
}

/// Send every request when it is due and wait for all replies. `firstId` is the
/// ID of the first request.
static void runRequests(RingClient &ring, unsigned firstId,
                        std::vector<Request> &requests, unsigned depth) {
  unsigned sent = 0;
  // Requests before this one all have replies. `depth` counts from here, so
  // replies to later requests do not let the caller send further ahead.
  unsigned oldest = 0;
  // The first request is due now.
  const auto start = Clock::now() - requests.front().due;
  std::chrono::nanoseconds deadline = replyTimeout;
  // Each pass reads one reply or sends one request. Replies come first, so that
  // the time recorded for a reply is close to when it arrived.
  while (oldest < requests.size()) {
    const auto now = Clock::now() - start;
    if (now > deadline)
      throw std::runtime_error(
          "No reply for " + std::to_string(replyTimeout.count()) +
          " s. The caller sent " + std::to_string(sent) +
          " requests and has replies to the first " + std::to_string(oldest) +
          ". The next is request " + std::to_string(firstId + oldest));
    if (const auto *slot = ring.try_response()) {
      const auto received = Clock::now() - start;
      recordReply(requests, firstId, sent, slot, received);
      ring.release_response();
      while (oldest < sent && requests[oldest].replied)
        ++oldest;
      deadline = received + replyTimeout;
    } else if (sent < requests.size() && sent - oldest < depth &&
               now >= requests[sent].due && ring.can_post()) {
      auto &request = requests[sent];
      request.posted = Clock::now() - start;
      if (!ring.post({cudaq::realtime::RPC_MAGIC_REQUEST,
                      cudaq::realtime::fnv1a_hash(streaming::kName),
                      firstId + sent},
                     request.args))
        throw std::runtime_error("Payload exceeds the request argument limit");
      ++sent;
    }
  }
}

/// A result that comes back sooner than one wait is from a server that did not
/// decode or prepare.
static void checkWait(const std::string &name,
                      std::chrono::nanoseconds elapsed) {
  if (elapsed < std::chrono::nanoseconds(streaming::kBusyWaitNs))
    throw std::runtime_error("The result of " + name +
                             " came back before the server could have finished "
                             "its wait");
}

static void saveCsv(const std::filesystem::path &path,
                    const std::string &rows) {
  std::ofstream out(path);
  out << rows << std::flush;
  if (!out)
    throw std::runtime_error("Could not write " + path.string());
}

//===----------------------------------------------------------------------===//
// Samples, for the sweep and the backlog mode
//===----------------------------------------------------------------------===//

static std::vector<Request> sampleRequests(const Trial &trial) {
  std::vector<Request> requests;
  // Only backlog trials with `prepare` announce their windows. The number of
  // the window is its seed.
  auto announce = [&](unsigned window, std::chrono::nanoseconds due) {
    if (trial.prepare && window <= windowsPerTrial)
      requests.push_back({bytes(streaming::Announcement{window}), due});
  };

  // Announce windows 1 and 2 before the first sample. After the last sample of
  // window n, announce window n + 2.
  std::chrono::nanoseconds due{};
  announce(1, due);
  announce(2, due);
  std::uint32_t word = 0;
  for (unsigned window = 1; window <= windowsPerTrial; ++window) {
    std::uint64_t result = trial.prepare ? streaming::preparedValue(window) : 0;
    for (unsigned i = 0; i < streaming::kSamplesPerWindow; ++i) {
      streaming::Sample sample;
      for (auto &value : sample.words) {
        value = ++word;
        result += value;
      }
      requests.push_back({bytes(sample), due});
      due += std::chrono::microseconds(trial.intervalUs);
    }
    requests.back().expected = result;
    announce(window + 2, requests.back().due);
  }
  return requests;
}

static void saveSamples(const std::filesystem::path &path,
                        const std::vector<Request> &requests, bool backlog) {
  std::ostringstream out;
  out << "sample,due_ns,post_ns,reply_ns\n";
  unsigned number = 0;
  for (const auto &request : requests) {
    if (request.args.size() == sizeof(streaming::Announcement))
      continue;
    ++number;
    if (backlog && request.expected)
      checkWait("sample " + std::to_string(number),
                *request.replied - request.posted);
    out << number << ',' << request.due.count() << ',' << request.posted.count()
        << ',' << request.replied->count() << '\n';
  }
  saveCsv(path, out.str());
}

//===----------------------------------------------------------------------===//
// Jobs, for the control mode
//===----------------------------------------------------------------------===//

static std::vector<Request> jobRequests(const Trial &trial) {
  std::vector<Request> requests;
  for (unsigned job = 1; job <= jobsPerTrial; ++job) {
    const auto due = (job - 1) * std::chrono::microseconds(trial.intervalUs);
    // The number of the job is both its data and its seed. Only one of its
    // messages carries the seed.
    if (trial.leadUs)
      requests.push_back({bytes(streaming::Announcement{job}),
                          due - std::chrono::microseconds(*trial.leadUs)});
    requests.push_back(
        {bytes(streaming::Job{.value = job, .seed = trial.leadUs ? 0 : job}),
         due, streaming::preparedValue(job) + job});
  }
  return requests;
}

static void saveJobs(const std::filesystem::path &path,
                     const std::vector<Request> &requests, bool announced) {
  std::ostringstream out;
  out << "job,due_ns,announce_ns,ack_ns,data_ns,result_ns\n";
  // The first request of a job carries its seed and the last one its data.
  const unsigned requestsPerJob = announced ? 2 : 1;
  for (unsigned job = 1; job <= jobsPerTrial; ++job) {
    const auto &first = requests[(job - 1) * requestsPerJob];
    const auto &data = requests[job * requestsPerJob - 1];
    checkWait("job " + std::to_string(job), *data.replied - first.posted);
    out << job << ',' << data.due.count() << ',';
    if (announced)
      out << first.posted.count() << ',' << first.replied->count();
    else
      out << ',';
    out << ',' << data.posted.count() << ',' << data.replied->count() << '\n';
  }
  saveCsv(path, out.str());
}

//===----------------------------------------------------------------------===//
// Command line
//===----------------------------------------------------------------------===//

static unsigned positiveNumber(const std::string &name, const std::string &text,
                               unsigned limit) {
  std::uint64_t number = 0;
  if (!parse_caller_number(text, limit, number) || number == 0)
    throw std::invalid_argument(name + " must be a whole number from 1 to " +
                                std::to_string(limit) + ", got " + text);
  return number;
}

int main(int argc, char **argv) try {
  // An empty mode is the sweep, or the single trial given by two numbers.
  const std::string mode = argc == 4 ? argv[3] : "";
  const bool backlog = mode == "backlog", control = mode == "control";
  if (argc != 3 && argc != 5 && !backlog && !control) {
    std::cout
        << "Usage: streaming_app <udp|cpu_roce|gpu_roce> <ring|unified> "
           "[interval_us depth | control | backlog]\n"
           "With no mode, sweep all intervals and depths. With control, jobs "
           "are announced before their data. With backlog, samples arrive "
           "while the server decodes and prepares. CSV files go to "
           "CUDAQ_REALTIME_STREAMING_OUTPUT, "
           "or to the current directory if it is not set.\n";
    return argc == 2 && std::string_view(argv[1]) == "--help" ? 0 : 2;
  }
  const std::string transport = argv[1], dispatch = argv[2];
  if (transport != "udp" && transport != "cpu_roce" && transport != "gpu_roce")
    throw std::invalid_argument("Choose udp, cpu_roce or gpu_roce");
  const auto kernel =
      dispatch == "unified" ? CUDAQ_KERNEL_UNIFIED : CUDAQ_KERNEL_REGULAR;
  if (dispatch != dispatch_name(kernel))
    throw std::invalid_argument("Choose ring or unified");

  std::vector<Trial> trials;
  if (argc == 5) {
    // The interval limit keeps the trial within the server's 120 second
    // lifetime. The depth limit is the number of receives that gpu_roce keeps
    // posted. A request that arrives when none are left is lost.
    const auto intervalUs = positiveNumber("interval_us", argv[3], 10000);
    trials = {sampleTrial(intervalUs, positiveNumber("depth", argv[4], 64))};
  } else if (control) {
    trials = controlTrials();
  } else if (backlog) {
    trials = backlogTrials();
  } else {
    trials = sweepTrials();
  }

  const char *dir = std::getenv("CUDAQ_REALTIME_STREAMING_OUTPUT");
  const std::filesystem::path output = dir ? dir : ".";
  auto csvPath = [&](const Trial &trial) {
    return output / (transport + "-" + dispatch + "-" +
                     (mode.empty() ? "" : mode + "-") + trial.name + ".csv");
  };
  std::filesystem::create_directories(output);
  // Remove old files first. If a trial fails, the ones after it must not show
  // results from an earlier run.
  for (const auto &trial : trials)
    std::filesystem::remove(csvPath(trial));

  const auto serverBinary = std::string(STREAMING_SERVER_DIR "/streaming_") +
                            (backlog ? "backlog_" : "") +
                            (transport == "gpu_roce" ? "device" : "host");
  ServiceLink link;
  connectService(link, transport,
                 {.server_binary = serverBinary,
                  .kernel_type = kernel,
                  .num_slots = slots,
                  .slot_size = slotBytes,
                  .handlers = {streaming::kName}});

  // The server counts requests from 1 across all trials.
  unsigned nextId = 1;
  for (const auto &trial : trials) {
    const auto path = csvPath(trial);
    std::cout << "Measuring " << path.filename().string() << std::endl;
    auto requests = control ? jobRequests(trial) : sampleRequests(trial);
    runRequests(link.ring(), nextId, requests, trial.depth);
    if (control)
      saveJobs(path, requests, /*announced=*/trial.leadUs.has_value());
    else
      saveSamples(path, requests, backlog);
    nextId += requests.size();
  }
  const auto processed = link.stop_and_read_processed();
  if (processed != nextId - 1)
    throw std::runtime_error(
        "The caller sent " + std::to_string(nextId - 1) +
        " requests, but the server reported " +
        (processed ? std::to_string(*processed) : "no count") +
        ". Server output:\n" + link.server().output());
  return 0;
} catch (const std::exception &error) {
  std::cerr << "Streaming failed: " << error.what() << '\n';
  return 1;
}
