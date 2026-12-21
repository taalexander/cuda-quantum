# Streaming RPCs with a running sum

Can a CPU or GPU handler keep up with one sample per microsecond? This
benchmark sends samples on a fixed schedule and varies how many requests
the caller can have in flight. A run can return every sum correctly and
still fall behind. The timing trace lets you check both outcomes.

## How the test works

The [caller](streaming_app.cpp) starts a separate test server, generates
samples on the CPU and checks each reply. On both RoCE paths,
`CpuRoceCaller` plays the role of the FPGA. The test runs without an FPGA
or the FPGA emulator.

The [host handler](sum/streaming_sum_host.cpp) runs on the CPU.
The [device handler](sum/streaming_sum_device.cu) runs on the GPU.
Both use the same [sample format and sum calculation](sum/streaming_sum.h).
Each request carries five consecutive 32-bit words. The handler processes
requests in order and replies to each one.

The diagram shows one possible exchange at depth 2. The caller can post
sample 2 before it observes the first reply. The handler still processes
one request at a time.

```mermaid
sequenceDiagram
    participant C as Caller (CPU)
    participant H as Handler (CPU or GPU)
    C->>H: Sample 1 (words 1 to 5)
    C->>H: Sample 2 (words 6 to 10)
    H-->>C: Acknowledge 1
    H-->>C: Acknowledge 2
    loop Samples 3 through 9
        C->>H: Five more words
        H-->>C: Acknowledge sample
    end
    C->>H: Sample 10 (words 46 to 50)
    H-->>C: Sum 1275 and handler timestamp
    Note over H: Start a new sum
    C->>H: Sample 11 (words 51 to 55)
    H-->>C: Acknowledge 11
```

The first ten samples contain the integers 1 through 50. The caller checks
the sum independently using `(1 + 50) × 50 / 2 = 1275`. The group size of
ten belongs to this example. Changing the depth changes when the caller
can send the next sample, regardless of where a group ends.

## Run a trial

Start in the `realtime` directory with the [build prerequisites](../../docs/building.md).
Try a local loopback trial first.

```bash
cmake -S . -B build -G Ninja -DCUDAQ_REALTIME_BUILD_TESTS=ON \
  -DCUDAQ_REALTIME_STREAMING_BENCHMARKS=ON
cmake --build build --target streaming_app
export CUDAQ_REALTIME_STREAMING_OUTPUT="$PWD/build/streaming"
build/unittests/validation/streaming_app udp ring 1 2
```

The last two arguments are the interval in microseconds and the depth.
At depth 1 the caller waits for each reply. At depth 2 it can post two
requests, then it needs the reply to the oldest one before posting a
third. If a reply arrives late, the original schedule still applies.
Compare the two depths by repeating the command with `1 1`.

Choose `ring` or `unified` for dispatch. With Holoscan Sensor Bridge
support and RoCE test endpoints configured, replace `udp` with `cpu_roce`
or `gpu_roce`. If you set `CMAKE_RUNTIME_OUTPUT_DIRECTORY`, run the
executable from that directory.

Omit both numbers to sweep intervals of 100, 20, 10, 5, 2 and 1 µs at
depths of 1, 3, 8, 16, 32 and 64. To list the available sweeps and run
both local loopback cases, use the following commands.

```bash
ctest --test-dir build -N -L streaming
ctest --test-dir build --output-on-failure -R '^streaming_udp_(ring|unified)$'
```

## Read the trace

The single trial above writes `udp-ring-1us-2.csv` in the output directory.
The caller clears previous files for the selected settings before startup
and renames each `.part` file after a successful write. It defaults to the
current directory. Use separate directories for concurrent runs or to
keep previous results.

Use the first 500 samples to warm up and the next 2,000 for timing.
The first three timestamps use the caller's clock, relative to the first
scheduled sample. The handler uses its own clock.

| Field | Meaning |
| --- | --- |
| `sample` | Sample number within the trial, starting at 1 |
| `due_ns` | Scheduled time to send the sample |
| `post_ns` | Time the caller starts building and posting the request |
| `reply_ns` | Time the caller observes the reply |
| `handler_ns` | Time the handler records a sum, or zero for an acknowledgment |

At a 1 µs interval, `due_ns` advances by 1,000 ns per sample. If
`post_ns - due_ns` keeps growing, the caller is falling behind schedule.
Compare `reply_ns - post_ns` to see how long each call took. This includes
building the request and observing the reply. The trace does not measure
when a packet reached the network interface.

To measure handler throughput, subtract `handler_ns` at sample 500 from
its value at sample 2,500. Divide 2,000 by that elapsed time in seconds.
Only compare timestamps from the same clock.

The test checks request order, replies, sums, handler timestamps and the
server's final request count. A timeout fails the run. There is no minimum
throughput required to pass.
