cmake_minimum_required(VERSION 3.28)

project(Gaussian_renderer C CXX CUDA)

include(FetchContent)

# find_package(CUDAToolkit REQUIRED)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES native)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/$<CONFIGURATION>")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/$<CONFIGURATION>")

SET(HOST_LIB host_lib)
SET(DEVICE_LIB device_lib)

# GLM
FetchContent_Declare(
	glm
	GIT_REPOSITORY	https://github.com/g-truc/glm.git
	GIT_TAG 8d1fd52e5ab5590e2c81768ace50c72bae28f2ed #refs/tags/1.0.3
)

FetchContent_MakeAvailable(glm)

# global DEBUG define for all targets builded with Debug config
add_compile_definitions(
  $<$<CONFIG:Debug>:DEBUG>
)

add_subdirectory(vendored/SDL EXCLUDE_FROM_ALL)

add_library(${HOST_LIB})

target_sources(${HOST_LIB}
  PRIVATE
    # src/ppm.cpp
    src/renderer.cpp
  PUBLIC
    FILE_SET HEADERS
    BASE_DIRS
      include
    FILES
      # include/ppm.hpp
      include/defines.hpp
      include/renderer.hpp
      include/cpu_helpers.hpp
      include/camera.hpp
)

# target_link_libraries(${HOST_LIB} PRIVATE SDL3::SDL3)

target_compile_options(${HOST_LIB} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-g;-O3>
)

add_library(${DEVICE_LIB})

target_sources(${DEVICE_LIB}
  PRIVATE
    cuda/ppm_cuda.cu
    cuda/renderer_cuda.cu
    cuda/gaussian.cu
    cuda/helpers.cu
  PUBLIC
    FILE_SET HEADERS
    BASE_DIRS
      cuda
    FILES
      cuda/ppm_cuda.cuh
      cuda/renderer_cuda.cuh
      cuda/helpers.cuh
      cuda/gaussian.cuh
      cuda/cuda_check.cuh
      cuda/renderer_cuda.cuh
      cuda/device_pointer.cuh
      cuda/gaussian_static.cuh
      cuda/gaussian_projected.cuh
)

target_compile_options(${DEVICE_LIB} PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo;-O3;-G;-g>
    $<$<COMPILE_LANGUAGE:CXX>:-g;-O3>
)

target_link_libraries(${DEVICE_LIB} PRIVATE
  ${HOST_LIB}
)

# https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/nvcc.html#separate-compilation-of-gpu-code
# it's needed because nvcc does not see the helpers.cu definitions
# By default nvcc expects whole-program compilation, and expects that all
# GPU code/symbols will be present in one unit during compilation
# So either inline tour __device__ function and create both declaration
# and definition in header file or set this:
# set_target_properties(
#   ${DEVICE_LIB}
#   PROPERTIES
#   CMAKE_CUDA_SEPARABLE_COMPILATION ON
#   )
# or -rdc = true
# It may introduce a small overhead due to linking stuff

add_executable(${PROJECT_NAME})

# target_compile_options(${PROJECT_NAME} PRIVATE -G -g -O0)

target_compile_options(${PROJECT_NAME} PRIVATE
    # $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo;-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo;-G;-g>
    $<$<COMPILE_LANGUAGE:CXX>:-g;-O3>
)

target_sources(${PROJECT_NAME}
  PRIVATE
    main.cu
)

target_link_libraries(${PROJECT_NAME}
  PRIVATE
    ${HOST_LIB}
    ${DEVICE_LIB}
    glm::glm
    SDL3::SDL3
)
