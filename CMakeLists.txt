cmake_minimum_required(VERSION 3.14)
project(ml_engine CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Optimization flags: -O3 = max speed, -march=native = use all CPU features
# (including AVX2 if your CPU supports it — enables auto-vectorization now
#  and is required for your manual SIMD intrinsics on Day 6)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native")
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

include_directories(include)

# Main demo (Day 1/2 smoke test)
add_executable(ml_engine src/main.cpp)

# Unit tests
add_executable(test_matmul tests/test_matmul.cpp)
