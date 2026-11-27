cmake_minimum_required(VERSION 3.16)

# Also support: cmake -S Sim2Real/deployment -B Sim2Real/deployment/build
if(NOT TARGET xz1_deploy)
  project(xz1_him_deployment LANGUAGES CXX)
  enable_testing()
  set(XZ1_SKIP_DEPLOYMENT ON)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../xz1"
                   "${CMAKE_CURRENT_BINARY_DIR}/xz1_modules")
endif()

add_library(xz1_him_runtime
  src/config/config.cpp
  src/config/calibration.cpp
  src/control/controller.cpp
  src/io/robot_io.cpp
  src/io/operator_input.cpp
  src/runtime/telemetry.cpp)
target_include_directories(xz1_him_runtime PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(xz1_him_runtime PUBLIC cxx_std_17)
target_compile_options(xz1_him_runtime PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(xz1_him_runtime PUBLIC xz1_deploy)

if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIBRARY)
  add_executable(xz1_him_deploy src/main.cpp)
  target_link_libraries(xz1_him_deploy PRIVATE xz1_him_runtime)
  target_compile_options(xz1_him_deploy PRIVATE -Wall -Wextra -Wpedantic)
  target_compile_definitions(xz1_him_deploy PRIVATE
    XZ1_DEPLOYMENT_CONFIG="${CMAKE_CURRENT_SOURCE_DIR}/configs/xz1_him.conf")
  set_target_properties(xz1_him_deploy PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()

add_executable(xz1_him_runtime_test tests/runtime_test.cpp)
target_link_libraries(xz1_him_runtime_test PRIVATE xz1_him_runtime)
target_compile_options(xz1_him_runtime_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME xz1_him_runtime_test COMMAND xz1_him_runtime_test)

find_package(Python3 COMPONENTS Interpreter QUIET)
if(TARGET xz1_him_deploy AND Python3_Interpreter_FOUND)
  add_test(NAME xz1_him_hardware_loop_test
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_hardware_loop.py"
            $<TARGET_FILE:xz1_him_deploy>)
  set_tests_properties(xz1_him_hardware_loop_test PROPERTIES TIMEOUT 45)
endif()
