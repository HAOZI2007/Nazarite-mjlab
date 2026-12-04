cmake_minimum_required(VERSION 3.16)
project(sim2real_hardware LANGUAGES CXX)

find_package(Threads REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(sim2real_hardware
  imu/dm_imu.cpp
  motor_control/im6014.cpp
  motor_control/async_motor_system.cpp
  remote_controler/evdev_gamepad.cpp
)
target_include_directories(sim2real_hardware PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(sim2real_hardware PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(sim2real_hardware PUBLIC Threads::Threads)

add_executable(sim2real_hardware_test tests/test_main.cpp)
target_link_libraries(sim2real_hardware_test PRIVATE sim2real_hardware)
target_compile_options(sim2real_hardware_test PRIVATE -Wall -Wextra -Wpedantic)

add_executable(xz1_imu_reader imu/imu_reader.cpp)
target_link_libraries(xz1_imu_reader PRIVATE sim2real_hardware)

add_executable(xz1_motor_test motor_control/motor_test.cpp)
target_link_libraries(xz1_motor_test PRIVATE sim2real_hardware)

add_executable(xz1_motor_system_probe motor_control/motor_system_probe.cpp)
target_link_libraries(xz1_motor_system_probe PRIVATE sim2real_hardware Threads::Threads)

add_executable(xz1_motor_sequence motor_control/motor_sequence.cpp)
target_link_libraries(xz1_motor_sequence PRIVATE sim2real_hardware)
target_compile_options(xz1_motor_sequence PRIVATE -Wall -Wextra -Wpedantic)

add_executable(xz1_gamepad_test remote_controler/gamepad_test.cpp)
target_link_libraries(xz1_gamepad_test PRIVATE sim2real_hardware)

# Local browser-based IM6014 calibration utility. It reuses the same motor
# transport and keeps the UI/backend under Sim2Real/tools/define_motor.
add_executable(xz1_motor_calibrator
  ../tools/define_motor/main.cpp
  ../tools/define_motor/http_server.cpp
  ../tools/define_motor/calibration_service.cpp)
target_link_libraries(xz1_motor_calibrator PRIVATE sim2real_hardware Threads::Threads)
target_compile_options(xz1_motor_calibrator PRIVATE -Wall -Wextra -Wpedantic)
target_compile_definitions(xz1_motor_calibrator PRIVATE
  DEFINE_MOTOR_WEB_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/../tools/define_motor/web")

add_executable(xz1_motor_calibration_test
  ../tools/define_motor/calibration_service_test.cpp
  ../tools/define_motor/calibration_service.cpp)
target_link_libraries(xz1_motor_calibration_test PRIVATE sim2real_hardware Threads::Threads)
target_compile_options(xz1_motor_calibration_test PRIVATE -Wall -Wextra -Wpedantic)

enable_testing()
add_test(NAME sim2real_hardware_test COMMAND sim2real_hardware_test)
add_test(NAME xz1_motor_calibration_freeze_test
  COMMAND xz1_motor_calibration_test)

# Optional host-side UART emulation uses only the Python standard library.
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  add_executable(xz1_async_uart_test_client tests/async_uart_client.cpp)
  target_link_libraries(xz1_async_uart_test_client PRIVATE sim2real_hardware)
  add_test(NAME xz1_async_uart_test
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_async_uart.py
      $<TARGET_FILE:xz1_motor_sequence> $<TARGET_FILE:xz1_async_uart_test_client>)
  set_tests_properties(xz1_async_uart_test PROPERTIES TIMEOUT 60)
endif()

if(NOT SIM2REAL_SKIP_DEPLOYMENT)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../deployment"
                   "${CMAKE_CURRENT_BINARY_DIR}/deployment")
endif()
