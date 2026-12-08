cmake_minimum_required(VERSION 3.16)

# Also support: cmake -S Sim2Real/deployment -B Sim2Real/deployment/build
if(NOT TARGET sim2real_hardware)
  project(xz2_him_deployment LANGUAGES CXX)
  enable_testing()
  set(SIM2REAL_SKIP_DEPLOYMENT ON)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../hardware"
                   "${CMAKE_CURRENT_BINARY_DIR}/hardware_modules")
endif()

add_library(him_deployment_runtime
  src/him/him.cpp
  src/config/config.cpp
  src/config/calibration.cpp
  src/control/controller.cpp
  src/control/safety_monitor.cpp
  src/control/torque_monitor.cpp
  src/io/robot_io.cpp
  src/io/operator_input.cpp
  src/runtime/telemetry.cpp)
target_include_directories(him_deployment_runtime PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(him_deployment_runtime PUBLIC cxx_std_17)
target_compile_options(him_deployment_runtime PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(him_deployment_runtime PUBLIC sim2real_hardware)

get_filename_component(SIM2REAL_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(_default_onnxruntime_root "${SIM2REAL_ROOT}/sdk/onnxruntime-linux-x64-1.31.1")
if(NOT EXISTS "${_default_onnxruntime_root}/include/onnxruntime_cxx_api.h")
  set(_default_onnxruntime_root "")
endif()
set(ONNXRUNTIME_ROOT "${_default_onnxruntime_root}" CACHE PATH
  "ONNX Runtime C++ SDK root directory")
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
  HINTS "${ONNXRUNTIME_ROOT}" ENV ONNXRUNTIME_ROOT PATH_SUFFIXES include)
find_library(ONNXRUNTIME_LIBRARY onnxruntime
  HINTS "${ONNXRUNTIME_ROOT}" ENV ONNXRUNTIME_ROOT PATH_SUFFIXES lib lib64)
if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIBRARY)
  target_sources(him_deployment_runtime PRIVATE src/him/onnx_policy.cpp)
  target_include_directories(him_deployment_runtime PUBLIC ${ONNXRUNTIME_INCLUDE_DIR})
  target_link_libraries(him_deployment_runtime PUBLIC ${ONNXRUNTIME_LIBRARY})
  target_compile_definitions(him_deployment_runtime PUBLIC XZ2_HAS_ONNXRUNTIME=1)
  get_filename_component(_onnxruntime_lib_dir "${ONNXRUNTIME_LIBRARY}" DIRECTORY)
else()
  message(STATUS "ONNX Runtime C++ SDK not found; hardware interfaces/tests remain available")
endif()

if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIBRARY)
  add_executable(xz2_him_deploy src/main.cpp)
  target_link_libraries(xz2_him_deploy PRIVATE him_deployment_runtime)
  target_compile_options(xz2_him_deploy PRIVATE -Wall -Wextra -Wpedantic)
  target_compile_definitions(xz2_him_deploy PRIVATE
    XZ2_DEPLOYMENT_CONFIG="${CMAKE_CURRENT_SOURCE_DIR}/configs/xz2_him.conf")
  set_target_properties(xz2_him_deploy PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    BUILD_RPATH "${_onnxruntime_lib_dir}")
endif()

add_executable(him_deployment_runtime_test tests/runtime_test.cpp)
target_link_libraries(him_deployment_runtime_test PRIVATE him_deployment_runtime)
target_compile_options(him_deployment_runtime_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME him_deployment_runtime_test COMMAND him_deployment_runtime_test)

add_executable(him_exit_safety_test tests/exit_safety_test.cpp)
target_link_libraries(him_exit_safety_test PRIVATE him_deployment_runtime)
target_compile_options(him_exit_safety_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME him_exit_safety_test COMMAND him_exit_safety_test)

find_package(Python3 COMPONENTS Interpreter QUIET)
if(TARGET xz2_him_deploy AND Python3_Interpreter_FOUND)
  add_test(NAME xz2_him_hardware_loop_test
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_hardware_loop.py"
            $<TARGET_FILE:xz2_him_deploy>)
  set_tests_properties(xz2_him_hardware_loop_test PROPERTIES TIMEOUT 45)
endif()
