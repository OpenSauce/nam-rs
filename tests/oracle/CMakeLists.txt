cmake_minimum_required(VERSION 3.10)
project(nam_oracle CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(NAMCORE "${CMAKE_CURRENT_SOURCE_DIR}/NeuralAmpModelerCore")
set(NAM_DEPS_PATH "${NAMCORE}/Dependencies")

file(GLOB NAM_SOURCES_TOP "${NAMCORE}/NAM/*.cpp" "${NAMCORE}/NAM/*.c")
file(GLOB NAM_SOURCES_SUB "${NAMCORE}/NAM/*/*.cpp")
set(NAM_SOURCES ${NAM_SOURCES_TOP} ${NAM_SOURCES_SUB})

add_executable(oracle oracle.cpp ${NAM_SOURCES})
target_include_directories(oracle SYSTEM PRIVATE
  "${NAMCORE}"
  "${NAM_DEPS_PATH}/eigen"
  "${NAM_DEPS_PATH}/nlohmann"
  "${NAM_DEPS_PATH}/AudioDSPTools/dsp")

# Use the generic WaveNet (not the a2_fast specialization) so the oracle's
# semantics are exactly the engine we port.
# (NAM_ENABLE_A2_FAST is left undefined -> generic path.)

# Pre-GCC-9 keeps <filesystem> in a separate libstdc++fs that must be linked
# explicitly; GCC 9+ folds it into libstdc++ and the standalone lib is often
# absent, so linking it unconditionally is a hard error on modern toolchains.
if (CMAKE_SYSTEM_NAME STREQUAL "Linux"
    AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU"
    AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9.0)
  target_link_libraries(oracle PRIVATE stdc++fs)
endif()
target_compile_features(oracle PRIVATE cxx_std_20)

# Benchmark against nam-rs (bench.cpp, driven by bench.sh). Not built by default:
# `cmake --build ... --target nam_bench_<variant>`. "generic" is the WaveNet nam-rs
# ports; "a2fast" adds NAM_ENABLE_A2_FAST. Fast tanh is a run-time flag of both.
# "_native" adds -march=native.
include(CheckCXXCompilerFlag)
# The pinned Eigen's AVX512-FP16 packets do not compile with GCC 13 under
# -march=native, and NAMCore has no half-precision math.
check_cxx_compiler_flag(-mno-avx512fp16 HAVE_NO_AVX512FP16)
function(nam_bench name native a2_fast)
  add_executable(${name} EXCLUDE_FROM_ALL bench.cpp ${NAM_SOURCES})
  target_include_directories(${name} SYSTEM PRIVATE
    "${NAMCORE}"
    "${NAM_DEPS_PATH}/eigen"
    "${NAM_DEPS_PATH}/nlohmann")
  target_compile_features(${name} PRIVATE cxx_std_20)
  # NAMCore's own bench_a2_fast is built with IPO too.
  set_target_properties(${name} PROPERTIES INTERPROCEDURAL_OPTIMIZATION TRUE)
  if(native)
    target_compile_options(${name} PRIVATE -march=native)
    if(HAVE_NO_AVX512FP16)
      target_compile_options(${name} PRIVATE -mno-avx512fp16)
    endif()
  endif()
  if(a2_fast)
    target_compile_definitions(${name} PRIVATE NAM_ENABLE_A2_FAST)
  endif()
  if (CMAKE_SYSTEM_NAME STREQUAL "Linux"
      AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU"
      AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9.0)
    target_link_libraries(${name} PRIVATE stdc++fs)
  endif()
endfunction()
nam_bench(nam_bench_generic OFF OFF)
nam_bench(nam_bench_generic_native ON OFF)
nam_bench(nam_bench_a2fast OFF ON)
nam_bench(nam_bench_a2fast_native ON ON)
