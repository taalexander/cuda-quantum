# Streaming benchmarks

A decoder for a quantum computer receives a steady stream of measurement data.
While it decodes one window of data, the next one keeps arriving, and it may
also have to prepare for a later one. [streaming_app](streaming_app.cpp)
measures how well a CPU or GPU RPC path copes with that. It starts a test
server, connects a software caller over `UDP` or RoCE and checks every reply.

There are three tests:

- [Throughput](#throughput) measures whether a path keeps up with samples sent
  at a fixed rate.
- [Control ahead of data](#control-ahead-of-data) measures the time saved by
  announcing a job before its data.
- [Decoding backlog](#decoding-backlog) measures whether a path keeps up when the
  handler also has to decode and prepare.

## Run over `UDP`

The `UDP` test needs the CUDA toolkit but runs on the CPU. From `realtime`:

```bash
cmake -S . -B build -DCUDAQ_REALTIME_BUILD_TESTS=ON \
  -DCUDAQ_REALTIME_STREAMING_BENCHMARKS=ON
cmake --build build --target streaming_app
export CUDAQ_REALTIME_STREAMING_OUTPUT="$PWD/build/streaming"
ctest --test-dir build -R '^streaming_udp_' --no-tests=error --output-on-failure
```

Expect six passes and 132 [output files](#read-the-output-files). The tests cover
both dispatch modes. `ring` receives requests and runs handlers in separate
loops, and `unified` does both in one loop.

To run a single trial, give an interval and a depth. This one sends a sample
every 1 µs, with at most 16 waiting for a reply:

```bash
build/unittests/validation/streaming/streaming_app udp ring 1 16
```

## Run over RoCE

Configure the [RoCE test endpoints][probe] and
[build Holoscan Sensor Bridge (HSB)][hsb] with the CUDA-Q Realtime patches. Set
`HSB_DIR` and `HSB_BUILD_DIR` to its source and build directories:

```bash
cmake -S . -B build -DCUDAQ_REALTIME_BUILD_TESTS=ON \
  -DCUDAQ_REALTIME_STREAMING_BENCHMARKS=ON \
  -DCUDAQ_REALTIME_ENABLE_HSB_TOOLS=ON \
  -DHOLOSCAN_SENSOR_BRIDGE_SOURCE_DIR="$HSB_DIR" \
  -DHOLOSCAN_SENSOR_BRIDGE_BUILD_DIR="$HSB_BUILD_DIR"
cmake --build build
export CUDAQ_REALTIME_STREAMING_OUTPUT="$PWD/build/streaming-roce"
ctest --test-dir build -R '^streaming_(cpu|gpu)_roce_' --no-tests=error --output-on-failure
```

Expect 12 passes and 264 output files.

On a host with more than one CPU, use the CPU and GPU next to the NIC. Pin the
run with `taskset` and choose the GPU with `CUDA_VISIBLE_DEVICES`.
`nvidia-smi topo -m` shows which ones are close to each other.

## Throughput

The sweep sends samples every 100, 20, 10, 5, 2 and 1 µs at depths 1, 3, 8, 16,
32 and 64. Depth limits how far the caller can send ahead of the oldest
unanswered sample. A late sample does not push back the next one.

Each sample carries five integers. Every tenth reply returns the sum of the last
ten samples.

The round trip is `reply_ns` minus `post_ns`. If the gap between `due_ns` and
`post_ns` keeps growing, the caller is falling behind.

## Control ahead of data

Pass `control` in place of the interval and depth. The handler needs 25 µs to
prepare each job. An announcement lets it start before the data arrives:

```mermaid
sequenceDiagram
    participant C as Caller
    participant H as Handler
    C->>H: Announcement
    Note right of H: Prepare for 25 µs
    H-->>C: Reply
    C->>H: Data
    H-->>C: Result
```

Nine trials announce each job from 0 to 100 µs before its data. The tenth sends
the job and its data in one message, called inline.

The time to a result is `result_ns` minus `data_ns`. Compare its median with the
one from `control-inline.csv`. An announcement can save at most the 25 µs of
preparation. A short lead can be slower than inline because of the extra message.

## Decoding backlog

Pass `backlog` in place of the interval and depth. Ten samples make a window, and
there are two sets of trials:

- **Decode only.** The handler waits 25 µs before it returns each window's sum,
  to stand in for decoding it.
- **Decode and preparation.** Right after window 1, the caller also announces
  window 3, which takes the handler another 25 µs to prepare.

Samples that arrive in the meantime wait:

```mermaid
sequenceDiagram
    participant C as Caller
    participant H as Handler
    C->>H: Last sample of window 1
    C->>H: Announce window 3
    C->>H: Samples of window 2
    Note right of H: Decode window 1 for 25 µs
    H-->>C: Sum of window 1
    Note right of H: Prepare window 3 for 25 µs
    H-->>C: Replies to the announcement and samples
```

Both sets run at intervals from 20 down to 2 µs with depth 16. A path keeps up if
it handles ten samples and waits 25 µs within ten intervals. An announcement adds
one more request and another 25 µs. No path keeps up at 2 µs, because the decode
alone takes longer than ten intervals.

The backlog is the number of samples that are due but not answered yet. It keeps
growing on a path that falls behind. That does not fail the test, but a lost
message does. Latency is `reply_ns` minus `due_ns`, which includes any delay in
sending.

## Read the output files

Each trial writes one `.csv` file to `CUDAQ_REALTIME_STREAMING_OUTPUT`, or to the
current directory if it is not set. Names start with the transport and dispatch
mode, such as `udp-ring-`:

| Rest of the name | Trial |
|---|---|
| `1us-16.csv` | Throughput, 1 µs interval, depth 16 |
| `control-30us.csv` | Control, announced 30 µs ahead |
| `control-inline.csv` | Control, sent inline |
| `backlog-5us-16.csv` | Decode only, 5 µs interval, depth 16 |
| `backlog-prepare-5us-16.csv` | Decode and preparation, 5 µs interval, depth 16 |

Skip the first 16 rows of a control file and the first 500 of any other, which are
there to warm up. Times are in nanoseconds on the caller's clock. Zero is when the
first sample or job is due, so the first announcement can have a negative time.

Throughput and backlog files have one row per sample. Announcements are left out:

| Column | Meaning |
|---|---|
| `sample` | Position in the trial, starting at 1 |
| `due_ns` | When the sample was due |
| `post_ns` | Just before the caller sent it |
| `reply_ns` | When the caller found the reply |

Control files have one row per job. Inline files leave `announce_ns` and
`ack_ns` empty:

| Column | Meaning |
|---|---|
| `job` | Position in the trial, starting at 1 |
| `due_ns` | When the job's data was due |
| `announce_ns` | Just before the caller sent the announcement |
| `ack_ns` | When the caller found the reply to the announcement |
| `data_ns` | Just before the caller sent the data, or the inline message |
| `result_ns` | When the caller found the result |

[hsb]: ../../docs/building.md#build-holoscan-sensor-bridge
[probe]: ../../include/cudaq/realtime/testing/roce_probe.h
