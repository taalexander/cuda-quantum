# Building CUDA-Q Realtime from Source

To build the CUDA-Q Realtime source code locally,
fork this repository and follow the instructions (from the `realtime` directory)
to build the code:

```bash
mkdir build && cd build
cmake -G Ninja .. -DCUDAQ_REALTIME_BUILD_TESTS=ON
# Build
ninja 
# Install
ninja install
```

## Requirements

- CMake 4.0+

- CUDA toolkit (12.6+ and 13.0+)

In the above `cmake` command, we enabled unit testing with `-DCUDAQ_REALTIME_BUILD_TESTS=ON`.
To execute those unit tests, run the `ctest` command from the `build` directory:

```bash
# Test CUDA-Q realtime
ctest 
```

Please check out the tests in the `unittests` folder
for more information about these tests.

> **_NOTE:_** The above build instructions and tests only cover
the basic CUDA-Q Realtime library, e.g., the dispatch library
and host API; no networking transport layer is included.

## Using the build script

`realtime/scripts/build_realtime.sh` wraps the steps above: it configures,
builds and installs CUDA-Q Realtime, mirroring the options of the top-level
`scripts/build_cudaq.sh`. Run it from anywhere in the CUDA-Q source tree:

```bash
# Release build, installed into $HOME/.cudaq_realtime
bash realtime/scripts/build_realtime.sh

# Debug build with Address and Undefined Behavior Sanitizers
bash realtime/scripts/build_realtime.sh -c Debug -s
```

## Measure streaming throughput in the build tree

Build `streaming_app` to see whether a handler can keep up with samples
sent on a fixed schedule. The tool measures how fast the caller posts
samples, the handler processes them and the caller receives replies.
It uses the two-process test server, runs from the build tree and defaults
off. From the `realtime` directory, try one loopback trial with `udp` first.

```bash
cmake -S . -B build -G Ninja -DCUDAQ_REALTIME_BUILD_TESTS=ON \
  -DCUDAQ_REALTIME_STREAMING_BENCHMARKS=ON
cmake --build build --target streaming_app
export CUDAQ_REALTIME_STREAMING_OUTPUT="$PWD/build/streaming"
build/unittests/validation/streaming_app udp ring 1 16
```

The last two numbers request one sample every microsecond with up to 16
unanswered calls. The limit counts from the oldest unanswered request.
A later reply frees no capacity until that request completes. Omit both
numbers to sweep 100, 20, 10, 5, 2 and 1 µs with 1, 3, 8, 16, 32 and 64
calls allowed in flight. Choose `ring` or `unified`.
With the HSB build and RoCE test endpoints configured, replace `udp` with
`cpu_roce` or `gpu_roce`. Run `ctest --test-dir build -N -L streaming` to
see which sweeps this build supports. The executable location follows
`CMAKE_RUNTIME_OUTPUT_DIRECTORY` when set.

Each sample carries five consecutive 32-bit words. Every tenth reply
returns their group sum and a handler timestamp. The other nine replies
acknowledge receipt. The tool checks request order, replies, sums and the
server's final count. A timeout fails the run. A slow valid run still
produces measurements.

Each completed trial writes one `.csv` file in the selected directory or
the current directory. Before startup, the tool clears previous files for the
selected settings. It renames each `.part` file after the write succeeds.
Use separate directories for concurrent runs or to keep results for comparison.

The first 500 samples warm up the path. Use the next 2,000 for timing.
The caller records the scheduled time (`due_ns`), the start of the call to
`post()` (`post_ns`) and when it observes the reply (`reply_ns`). This timing
includes building and publishing the request frame. Take differences between
nonzero `handler_ns` values on the handler clock to measure progress across
groups. These timestamps cannot establish when packets reached the NIC.

## Enable Holoscan Sensor Bridge Support

[Holoscan Sensor Bridge](https://www.nvidia.com/en-us/technologies/holoscan-sensor-bridge/)
(`HSB`) provides a standard API and open-source software that
streams high-speed data directly to GPU memory through FPGA interfaces.

CUDA-Q Realtime supports `HSB`, enabling users to build applications
for realtime coprocessing between FPGA and GPU systems.

### Hardware Requirements

- NVIDIA ConnectX-7/BlueField

- FPGA

### Software Requirements

- `DOCA` version 3.4 with `gpunetio`

Please refer to [the download page](https://developer.nvidia.com/doca-downloads)
to install `DOCA` for your system.

> **_NOTE:_** Please make sure `doca-sdk-gpunetio` is installed along with `doca-all`.

### Build Holoscan Sensor Bridge

To build CUDA-Q Realtime with `HSB`, first, one needs to compile the `HSB` code.

After cloning `HSB` from [GitHub](https://github.com/nvidia-holoscan/holoscan-sensor-bridge),
build it with

```bash
# HSB_DIR is the top-level directory of HSB source code 
cmake -G Ninja -S "$HSB_DIR" -B build \
        -DCMAKE_BUILD_TYPE=Release \
        -DHOLOLINK_BUILD_ONLY_NATIVE=OFF \
        -DHOLOLINK_BUILD_PYTHON=OFF \
        -DHOLOLINK_BUILD_TESTS=OFF \
        -DHOLOLINK_BUILD_TOOLS=OFF \
        -DHOLOLINK_BUILD_EXAMPLES=OFF \
        -DHOLOLINK_BUILD_EMULATOR=OFF

cmake --build build \
        --target roce_receiver gpu_roce_transceiver hololink_core
```

> **_NOTE:_**  In order to compile Holoscan Sensor Bridge from source,
we need to install all of its dependencies.
Please refer to `HSB` [documentation](https://docs.nvidia.com/holoscan/sensor-bridge/getting-started/host-setup)
for more details.

<!--- -->

> **_NOTE:_** One can also use the Holoscan Sensor Bridge Docker [container](https://docs.nvidia.com/holoscan/sensor-bridge/getting-started/build)
to build CUDA-Q Realtime.

### Build CUDA-Q Realtime with `HSB`

To enable `HSB`, we can configure `cmake` when building CUDA-Q Realtime as follows:

```bash
HSB_ROOT=/path/to/holoscan-sensor-bridge \
  bash realtime/scripts/build_realtime.sh
```

### Running the FPGA RPC dispatch test

To run the end-to-end RPC dispatch testing between FPGA and GPU
using CUDA-Q Realtime and Holoscan Sensor Bridge,

- Program the FPGA with `HSB`.
  See the [CUDA-Q Realtime installation docs](https://nvidia.github.io/cuda-quantum/latest/using/realtime/installation.html#realtime-hsb-fpga-artifacts)
  for the reusable `nv_hsb_ip` RTL source, the RFSoC PYNQ source example,
  and the pre-built RFSoC bit-file.

- Run the test script (at `cuda-quantum/realtime/validation/gpu_roce_test.sh`).
For example,

```bash
bash gpu_roce_test.sh --page-size 512 --device mlx5_0 --gpu 0 --bridge-ip 192.168.0.101 --fpga-ip 192.168.0.2 --unified
```

> **_NOTE:_**
> The command line arguments need to be adjusted based on the system setup:
>
> - `--device` is the `IB` device name that is connected to the FPGA.
> - `--gpu` is the GPU device Id that we want to run the RPC callback on.
> - `--fpga-ip` is the IP address of the `HSB` FPGA.
> - `--bridge-ip` is the IP address of the NIC on the host machine.

Upon successful completion, the above script should print out the following:

```text
=== Verification Summary ===
  ILA samples captured:   100
  tvalid=0 (idle):        0
  RPC responses:          100
  Non-RPC frames:         0
  Unique messages verified: 100 of 100
  Responses matched:    100
  Header errors:        0
  Payload errors:       0

=== PTP Round-Trip Latency ===
  Samples:  100
  Min:      3589 ns
  Max:      6348 ns
  Avg:      3872.0 ns
  CSV written: ptp_latency.csv
  RESULT: PASS

=== Shutting down ===
```

> **_NOTE:_** In the above test script, we execute a simple RPC dispatch tests, whereby
the FPGA sends data (array of bytes) to the GPU; the GPU performs a simple increment
by one calculation on each of the byte in the incoming array and returns the array.
We then validate the data and measure the round-trip latency then output
the report as shown above.

<!--- -->

> **_NOTE:_** One can also execute the whole build and execution using
> the validation script as follows:
>
> ```bash
> bash gpu_roce_test.sh --page-size 512 --device mlx5_0 --gpu 0 --bridge-ip 192.168.0.101 --fpga-ip 192.168.0.2 --unified --build  --hsb-dir $HSB_DIR --cuda-quantum-dir $CUDAQ_DIR
> ```
>
> `$HSB_DIR` and `$CUDAQ_DIR` are the top-level source directories for HSB
> and CUDA-Q, respectively.
> Please note that `$CUDAQ_DIR` here is the parent directory
> that contains the `realtime` sub-directory.

For CPU dispatch, replace `--gpu 0` with `--cpu` in the test commands above.
Both execution paths use `roce_app` through the bridge API. HSB playback requires
the CUDA driver library (`libcuda.so.1`); CPU RoCE also requires `libibverbs`.

With `CUDAQ_REALTIME_BUILD_TESTS=ON`, `validation_app`
requires the CUDA compiler and dispatcher, but does not require HSB tools.
`roce_app` additionally requires `CUDAQ_REALTIME_ENABLE_HSB_TOOLS=ON`.
After building, run local validation from the repository root:

```bash
bash realtime/validation/validation_test.sh --udp
bash realtime/validation/validation_test.sh --udp --dispatch=unified
```

For FPGA validation, omit `--udp` and supply the device/FPGA settings shown in the
[installation guide](user_guide.md#setup). Both runners accept the same options.
See the [validation architecture](validation_workflow.md) for plugin integration.

Validation applications, playback providers and runners live in
`realtime/validation/`; their unit tests live in `realtime/unittests/validation/`.
Local validation tools are built under `realtime/build/validation/`.
