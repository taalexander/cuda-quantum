# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

# The same sum handler runs on both paths. Each server links its own
# implementation through the test server's handler registry.
cudaq_realtime_add_handler(streaming_sum "${CMAKE_CURRENT_SOURCE_DIR}/sum")
cudaq_realtime_add_test_server(streaming_host HOST_HANDLERS streaming_sum_host)

add_executable(streaming_app streaming_app.cpp)
target_link_libraries(streaming_app PRIVATE cudaq-realtime-handler-headers
  cudaq-realtime-udp-transport Threads::Threads)
target_compile_definitions(streaming_app PRIVATE
  STREAMING_HOST="$<TARGET_FILE:streaming_host>")
add_dependencies(streaming_app streaming_host)

set(transports udp)
if (TARGET cudaq-realtime-bridge-cpu-roce)
  target_link_libraries(streaming_app PRIVATE cudaq-realtime-cpu-roce-transport)
  target_compile_definitions(streaming_app PRIVATE STREAMING_CPU_ROCE)
  list(APPEND transports cpu_roce)
  if (TARGET cudaq-realtime-bridge-gpu-roce AND CUDAQ_REALTIME_TEST_SERVER_HAS_DEVICE_PATH)
    cudaq_realtime_add_test_server(streaming_device DEVICE_HANDLERS streaming_sum_device)
    target_compile_definitions(streaming_app PRIVATE
      STREAMING_DEVICE="$<TARGET_FILE:streaming_device>")
    add_dependencies(streaming_app streaming_device)
    list(APPEND transports gpu_roce)
  endif()
endif()

foreach(transport IN LISTS transports)
  foreach(dispatch IN ITEMS ring unified)
    add_test(NAME streaming_${transport}_${dispatch}
      COMMAND streaming_app ${transport} ${dispatch})
    set_tests_properties(streaming_${transport}_${dispatch}
      PROPERTIES TIMEOUT 120 LABELS streaming RUN_SERIAL TRUE)
  endforeach()
endforeach()
