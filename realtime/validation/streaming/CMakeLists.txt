# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

add_executable(streaming_app streaming_app.cpp)
target_link_libraries(streaming_app PRIVATE cudaq-realtime-handler-headers
  cudaq-realtime-udp-transport Threads::Threads)
target_link_options(streaming_app PRIVATE
  $<$<CXX_COMPILER_ID:GNU>:-Wl,--no-as-needed>)

# Build one handler source into two servers. Only the backlog server decodes
# each window.
function(add_streaming_servers path kind source)
  add_library(cudaq-realtime-handler-streaming_${path} INTERFACE)
  target_sources(cudaq-realtime-handler-streaming_${path} INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/${source})
  foreach(server IN ITEMS streaming streaming_backlog)
    cudaq_realtime_add_test_server(${server}_${path} ${kind} streaming_${path})
    add_dependencies(streaming_app ${server}_${path})
  endforeach()
  target_compile_definitions(streaming_backlog_${path} PRIVATE STREAMING_BACKLOG)
endfunction()

add_streaming_servers(host HOST_HANDLERS streaming_host.cpp)
target_compile_definitions(streaming_app PRIVATE
  STREAMING_SERVER_DIR="$<TARGET_FILE_DIR:streaming_host>")

set(transports udp)
if (CUDAQ_REALTIME_ENABLE_HSB_TOOLS)
  add_streaming_servers(device DEVICE_HANDLERS streaming_device.cu)
  target_link_libraries(streaming_app PRIVATE cudaq-realtime-cpu-roce-transport)
  target_compile_definitions(streaming_app PRIVATE STREAMING_ROCE)
  list(APPEND transports cpu_roce gpu_roce)
endif()

foreach(transport IN LISTS transports)
  foreach(dispatch IN ITEMS ring unified)
    set(name streaming_${transport}_${dispatch})
    add_test(NAME ${name} COMMAND streaming_app ${transport} ${dispatch})
    add_test(NAME ${name}_control
      COMMAND streaming_app ${transport} ${dispatch} control)
    add_test(NAME ${name}_backlog
      COMMAND streaming_app ${transport} ${dispatch} backlog)
    set_tests_properties(${name} ${name}_control ${name}_backlog
      PROPERTIES TIMEOUT 120 LABELS streaming RUN_SERIAL TRUE)
  endforeach()
endforeach()
