cmake_minimum_required(VERSION 3.16)
project(real2sim_xz2_collector LANGUAGES CXX)

find_package(Threads REQUIRED)

set(SIM2REAL_HARDWARE "${CMAKE_CURRENT_SOURCE_DIR}/../../Sim2Real/hardware")
add_executable(
  real2sim_collector
  main.cpp
  "${SIM2REAL_HARDWARE}/motor_control/im6014.cpp"
  "${SIM2REAL_HARDWARE}/motor_control/async_motor_system.cpp"
)
target_include_directories(real2sim_collector PRIVATE "${SIM2REAL_HARDWARE}")
target_compile_features(real2sim_collector PRIVATE cxx_std_17)
target_compile_options(real2sim_collector PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(real2sim_collector PRIVATE Threads::Threads)
