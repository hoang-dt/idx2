cmake_minimum_required(VERSION 3.18)
project(idx2Gpu CXX CUDA)

# GPU codec (idx2 v1.1 on CUDA). Build with -DIDX2_CUDA=ON [-DCMAKE_CUDA_ARCHITECTURES=89].
# IDX2_GPU_NOFMAD=ON compiles the kernels without FMA contraction, so that the transform and the
# quantization are bit-identical to the CPU code (used to verify that both code the same bits).
option(IDX2_GPU_NOFMAD "Compile the GPU kernels without FMA contraction" OFF)

find_package(CUDAToolkit REQUIRED)
add_library(idx2Gpu idx2Gpu.cu idx2GpuV12.cpp)
target_link_libraries(idx2Gpu PUBLIC idx2Core CUDA::cudart)
target_compile_features(idx2Gpu PUBLIC cxx_std_17)
set_target_properties(idx2Gpu PROPERTIES CUDA_SEPARABLE_COMPILATION OFF POSITION_INDEPENDENT_CODE ON)
target_compile_options(idx2Gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --expt-relaxed-constexpr>)
if (IDX2_GPU_NOFMAD)
  target_compile_options(idx2Gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
  target_compile_definitions(idx2Gpu PRIVATE IDX2_GPU_NOFMAD=1)
endif()

# nvCOMP (lossless ANS stage): -DIDX2_NVCOMP_DIR=<prefix with include/nvcomp and lib64/libnvcomp.so>
set(IDX2_NVCOMP_DIR "" CACHE PATH "nvCOMP install prefix (enables the ANS lossless stage)")
if (IDX2_NVCOMP_DIR)
  target_include_directories(idx2Gpu PRIVATE ${IDX2_NVCOMP_DIR}/include)
  find_library(NVCOMP_LIB nvcomp PATHS ${IDX2_NVCOMP_DIR}/lib64 ${IDX2_NVCOMP_DIR}/lib NO_DEFAULT_PATH REQUIRED)
  target_link_libraries(idx2Gpu PUBLIC ${NVCOMP_LIB})
  target_compile_definitions(idx2Gpu PRIVATE IDX2_GPU_NVCOMP=1)
  get_filename_component(NVCOMP_LIBDIR ${NVCOMP_LIB} DIRECTORY)
  set_target_properties(idx2Gpu PROPERTIES INSTALL_RPATH ${NVCOMP_LIBDIR} BUILD_RPATH ${NVCOMP_LIBDIR})
endif()

add_executable(idx2GpuBench idx2GpuBench.cu)
target_link_libraries(idx2GpuBench idx2Gpu)

add_executable(idx2GpuCheck idx2GpuCheck.cu)
target_link_libraries(idx2GpuCheck idx2Gpu)
