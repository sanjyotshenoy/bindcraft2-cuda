cmake_minimum_required(VERSION 3.24)
project(bc2_cuda_core LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "80;89;90;120")
endif()

option(BC2_ENABLE_UNIFIED_MEM_ADVISE "Enable cudaMemAdvise unified memory hints (DGX Spark / GH200)" OFF)

find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(CUDAToolkit REQUIRED)

execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE NB_DIR
  RESULT_VARIABLE NB_RES
)
if(NOT NB_RES EQUAL 0)
  message(FATAL_ERROR "Failed to locate nanobind cmake dir")
endif()
list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
find_package(nanobind CONFIG REQUIRED)

execute_process(
  COMMAND "${Python_EXECUTABLE}" -c "import jax.ffi; print(jax.ffi.include_dir())"
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE JAX_FFI_INCLUDE_DIR
  RESULT_VARIABLE JAX_RES
)
if(NOT JAX_RES EQUAL 0)
  message(FATAL_ERROR "Failed to locate jax.ffi include dir")
endif()

set(COLABFOLD_GRAD_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/colabfold-cuda/grad")

add_library(bc2_cuda_engine STATIC
  src/bc2_engine.cu
)
target_include_directories(bc2_cuda_engine PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${COLABFOLD_GRAD_DIR}"
  "${JAX_FFI_INCLUDE_DIR}"
)
target_compile_options(bc2_cuda_engine PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O2 --threads 0 --expt-relaxed-constexpr --default-stream per-thread>
)
if(BC2_ENABLE_UNIFIED_MEM_ADVISE)
  target_compile_definitions(bc2_cuda_engine PRIVATE BC2_DEFAULT_UNIFIED_MEM_ADVISE=1)
endif()
target_link_libraries(bc2_cuda_engine PUBLIC
  CUDA::cudart
  CUDA::cublas
  CUDA::cublasLt
  CUDA::cuda_driver
  ${CMAKE_DL_LIBS}
)

nanobind_add_module(_core
  src/bindings.cpp
)
target_include_directories(_core PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(_core PRIVATE bc2_cuda_engine)

if(DEFINED SKBUILD)
  install(TARGETS _core LIBRARY DESTINATION bc2_cuda)
else()
  set_target_properties(_core PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../bc2_cuda"
  )
endif()
