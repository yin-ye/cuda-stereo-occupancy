cmake_minimum_required(VERSION 3.24)
project(cuda_stereo_occupancy VERSION 0.1.0 LANGUAGES CXX CUDA)

option(CSO_BUILD_APPS  "Build cso_run and cso_eval_kitti (needs OpenCV)" ON)
option(CSO_BUILD_TESTS "Build unit tests" ON)
option(CSO_PTXAS_VERBOSE "Print per-kernel register / shared memory use" OFF)

# Ampere (sm_80/86), Ada (sm_89, e.g. RTX 4070) and Hopper (sm_90).
# Use -DCMAKE_CUDA_ARCHITECTURES=89 to build for one GPU only (faster).
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 80 86 89 90)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

find_package(CUDAToolkit REQUIRED)

if(MSVC)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/W4> $<$<COMPILE_LANGUAGE:CXX>:/permissive->)
else()
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra>)
endif()
if(CSO_PTXAS_VERBOSE)
  add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>)
endif()
# Exact IEEE division / no FMA contraction in the mapping maths keeps GPU and CPU
# results bit-identical (the tests rely on it). Precise division is nvcc's default.
add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)

# ---------------------------------------------------------------------------
# Core library: CUDA kernels + pipeline (no OpenCV)
# ---------------------------------------------------------------------------
add_library(cso_core STATIC
  src/stereo/census.cu
  src/stereo/sgm.cu
  src/stereo/disparity.cu
  src/mapping/occupancy.cu
  src/stereo_pipeline.cu)
target_include_directories(cso_core PUBLIC src)
target_link_libraries(cso_core PUBLIC CUDA::cudart)

add_library(cso_cpu_reference STATIC src/cpu_reference/cpu_reference.cpp)
target_include_directories(cso_cpu_reference PUBLIC src)
if(NOT MSVC)
  # Same reason as --fmad=false: no fused multiply-add on the CPU side either.
  target_compile_options(cso_cpu_reference PRIVATE -ffp-contract=off)
endif()

# ---------------------------------------------------------------------------
# I/O and apps (OpenCV for images; calib3d for the StereoSGBM comparison)
# ---------------------------------------------------------------------------
if(CSO_BUILD_APPS OR CSO_BUILD_TESTS)
  find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs calib3d)
  add_library(cso_io STATIC src/io/io.cpp)
  target_include_directories(cso_io PUBLIC src ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(cso_io PUBLIC ${OpenCV_LIBS})
endif()

if(CSO_BUILD_APPS)
  add_executable(cso_run src/apps/cso_run.cpp)
  target_link_libraries(cso_run PRIVATE cso_core cso_cpu_reference cso_io)
  add_executable(cso_eval_kitti src/apps/cso_eval_kitti.cpp)
  target_link_libraries(cso_eval_kitti PRIVATE cso_core cso_cpu_reference cso_io)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(CSO_BUILD_TESTS)
  enable_testing()
  find_package(GTest QUIET)
  if(NOT GTest_FOUND)
    include(FetchContent)
    FetchContent_Declare(googletest
      URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
  endif()
  include(GoogleTest)

  add_executable(test_cpu_reference tests/test_cpu_reference.cpp)
  target_link_libraries(test_cpu_reference PRIVATE cso_cpu_reference cso_io GTest::gtest_main)
  gtest_discover_tests(test_cpu_reference)

  add_executable(test_kernels tests/test_kernels.cu)
  target_link_libraries(test_kernels PRIVATE cso_core cso_cpu_reference GTest::gtest_main)
  gtest_discover_tests(test_kernels DISCOVERY_MODE PRE_TEST)
endif()
