cmake_minimum_required(VERSION 3.20)
project(fastcs_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_library(fastcs_cpp_core
  src/hash_utils.cpp
  src/sparse_signal.cpp
  src/manuscript_signals.cpp
  src/gaussian_cosamp.cpp
  src/coding.cpp
  src/count_sketch.cpp
  src/tail_estimation.cpp
  src/fischer2025.cpp
  src/study.cpp
)

target_include_directories(fastcs_cpp_core PUBLIC include)
set_target_properties(fastcs_cpp_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(fastcs_cpp_core PRIVATE -Wall -Wextra -Wpedantic)

add_executable(fastcs_cpp_tests apps/fastcs_cpp_tests.cpp)
target_link_libraries(fastcs_cpp_tests PRIVATE fastcs_cpp_core)

add_executable(fastcs_cpp_benchmark apps/fastcs_cpp_benchmark.cpp)
target_link_libraries(fastcs_cpp_benchmark PRIVATE fastcs_cpp_core)

add_executable(gaussian_cosamp_baseline_benchmark apps/gaussian_cosamp_baseline_benchmark.cpp)
target_link_libraries(gaussian_cosamp_baseline_benchmark PRIVATE fastcs_cpp_core)


find_package(pybind11 CONFIG QUIET)
if(pybind11_FOUND)
  pybind11_add_module(fastcs_cpp_ext bindings/pybind_module.cpp)
  target_link_libraries(fastcs_cpp_ext PRIVATE fastcs_cpp_core)
else()
  message(STATUS "pybind11 not found; skipping optional Python extension")
endif()
