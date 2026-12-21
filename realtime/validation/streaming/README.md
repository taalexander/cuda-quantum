# Streaming RPCs

Suppose a controller produces a sample every microsecond, but an RPC takes
three microseconds to complete. By the time the first reply arrives, two
more samples are ready. Waiting for each reply makes the caller fall
further behind with every sample.

The streaming tests vary how many requests the caller can have in flight
to see when it can keep up. A CPU [caller](streaming_app.cpp) generates
the samples on a fixed schedule. No FPGA or FPGA emulator is required.

## Running sum

The [CPU](sum/streaming_sum_host.cpp) and [GPU](sum/streaming_sum_device.cu)
handlers both [add five integers](sum/streaming_sum.h) per sample.
Every tenth call returns the sum and starts a fresh group. The first
group sums 1 through 50 to get 1,275. The next sums 51 through 100 to
get 3,775. This checks that the sum carries over between calls and
resets between groups.

At depth 2, the caller can send sample 10 while it waits for the reply
to sample 9. The handler still processes the samples in order.

```mermaid
sequenceDiagram
    participant C as Caller
    participant H as Handler
    Note over H: Sum after 8 samples is 820
    C->>H: Sample 9 (41 to 45)
    C->>H: Sample 10 (46 to 50)
    H-->>C: Acknowledge 9
    H-->>C: Return 1275 (sum of 1 to 50)
    C->>H: Sample 11 (51 to 55)
    Note over H: Begin the next group
    H-->>C: Acknowledge 11
```

With the [benchmark enabled](../../docs/building.md), run a local trial
from `realtime` at a 1 µs interval and depth 2.

```bash
build/unittests/validation/streaming_app udp ring 1 2
```

Compare with depth 1, where each call waits for its reply. In the
`.csv` trace, a growing gap between `due_ns` and `post_ns` means the caller
is falling behind, even if every sum is correct.
