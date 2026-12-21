# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

# RPC handlers served by the validation apps and the test servers
# ==============================================================================
# Every handler is a contract, <name>.h, which callers build requests and
# check results with, and one file per path, <name>_host.cpp (HOST_CALL) and
# <name>_device.cu (DEVICE_CALL), holding the handler, its function-table
# entry, the setup functions the validation apps call, and the registrar the
# test servers serve from (handler_registry.h).  Not installed.
#
# An executable takes an implementation by linking the library named for its
# file, cudaq-realtime-handler-<name>_host or cudaq-realtime-handler-
# <name>_device.  These are INTERFACE libraries whose sources compile into the
# executable itself: a registrar, or a device handler nothing on the host
# references, would be left out of the binary from an archive.

# The contracts and handler_registry.h, included as "handlers/<file>.h", and
# the headers they include.  CUDA headers only on the host path (no CUDA
# link): cudaq_realtime.h transitively includes <cuda_runtime.h> for the
# cudaGraphExec_t typedef in the function-entry union.
add_library(cudaq-realtime-handler-headers INTERFACE)
target_include_directories(cudaq-realtime-handler-headers INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/..
  ${CUDAQ_REALTIME_INCLUDE_DIR}
  ${CUDAToolkit_INCLUDE_DIRS}
)

function(cudaq_realtime_add_handler handler source_dir)
  add_library(cudaq-realtime-handler-${handler}_host INTERFACE)
  target_sources(cudaq-realtime-handler-${handler}_host INTERFACE
    ${source_dir}/${handler}_host.cpp)
  target_link_libraries(cudaq-realtime-handler-${handler}_host INTERFACE
    cudaq-realtime-handler-headers)

  # Device handlers need a CUDA compiler and the dispatch kernels in
  # libcudaq-realtime-dispatch.a for device linking.
  if (TARGET cudaq-realtime-dispatch AND CMAKE_CUDA_COMPILER)
    add_library(cudaq-realtime-handler-${handler}_device INTERFACE)
    target_sources(cudaq-realtime-handler-${handler}_device INTERFACE
      ${source_dir}/${handler}_device.cu)
    target_link_libraries(cudaq-realtime-handler-${handler}_device INTERFACE
      cudaq-realtime-handler-headers)
  endif()
endfunction()

cudaq_realtime_add_handler(increment "${CMAKE_CURRENT_SOURCE_DIR}")
