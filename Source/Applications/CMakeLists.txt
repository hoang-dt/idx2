cmake_minimum_required(VERSION 3.8)
project(idx2Applications CXX)

set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

add_executable(idx2App idx2App.cpp)
target_link_libraries(idx2App idx2 Threads::Threads)
if (TARGET idx2Gpu)
  # --gpu: encode / decode on the GPU (progressive off: the GPU codec's stream; on: v1.2 files coded on the GPU)
  target_link_libraries(idx2App idx2Gpu)
  target_compile_definitions(idx2App PRIVATE IDX2_HAVE_GPU=1)
endif()

add_executable(idx2App_v2 idx2App_v2.cpp)
target_link_libraries(idx2App_v2 idx2 Threads::Threads)

add_executable(idx2Samples idx2Samples.cpp)
target_link_libraries(idx2Samples idx2 Threads::Threads)

add_executable(idx2CompareVolumes idx2CompareVolumes.cpp)
target_link_libraries(idx2App idx2 Threads::Threads)

add_executable(idx2V6Tool idx2V6Tool.cpp)
target_link_libraries(idx2V6Tool idx2 Threads::Threads)
