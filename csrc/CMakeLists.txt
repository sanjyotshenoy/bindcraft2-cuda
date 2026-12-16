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
# Link the CUDA runtime statically and keep its symbols private to _core.
# JAX ships its own libcudart.so.13 in site-packages, and that copy is often a
# newer CUDA minor release than the installed driver. If _core binds to it, the
# runtime asks the driver for entry points at its own version and every
# cudaGetDriverEntryPoint() call fails with "invalid argument" (seen with
# nvidia-cuda-runtime 13.2 on a CUDA 13.0 driver). Binding _core to the toolkit
# it was compiled against keeps the extension independent of the wheel stack.
option(BC2_STATIC_CUDART "Statically link the CUDA runtime into _core" ON)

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
if(BC2_STATIC_CUDART)
  set(BC2_CUDART_TARGET CUDA::cudart_static)
  set_target_properties(bc2_cuda_engine PROPERTIES CUDA_RUNTIME_LIBRARY Static)
else()
  set(BC2_CUDART_TARGET CUDA::cudart)
endif()

if(TARGET CUDA::cuda_driver)
  set(BC2_CUDA_DRIVER_TARGET CUDA::cuda_driver)
else()
  find_library(BC2_CUDA_DRIVER_LIB
    NAMES cuda
    HINTS
      "${CUDAToolkit_LIBRARY_DIR}"
      "${CUDAToolkit_LIBRARY_DIR}/stubs"
      "${CUDAToolkit_TARGET_DIR}/lib/stubs"
      "${CUDAToolkit_TARGET_DIR}/lib64/stubs"
    REQUIRED
  )
  set(BC2_CUDA_DRIVER_TARGET "${BC2_CUDA_DRIVER_LIB}")
endif()

target_link_libraries(bc2_cuda_engine PUBLIC
  ${BC2_CUDART_TARGET}
  CUDA::cublas
  CUDA::cublasLt
  ${BC2_CUDA_DRIVER_TARGET}
  ${CMAKE_DL_LIBS}
)

nanobind_add_module(_core
  src/bindings.cpp
)
target_include_directories(_core PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(_core PRIVATE bc2_cuda_engine)
if(BC2_STATIC_CUDART)
  set_target_properties(_core PROPERTIES CUDA_RUNTIME_LIBRARY Static)
  # Keep the statically linked runtime's symbols local to this module, so they
  # are not interposed by a libcudart.so.13 that another extension loaded first.
  target_link_options(_core PRIVATE "LINKER:--exclude-libs,ALL")
endif()

if(DEFINED SKBUILD)
  install(TARGETS _core LIBRARY DESTINATION bc2_cuda)
else()
  set_target_properties(_core PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../bc2_cuda"
  )
endif()
