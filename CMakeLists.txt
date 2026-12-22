include(FetchContent)

cmake_minimum_required(VERSION 3.5...4.5)

set(CXX "clang++")
set(CMAKE_CXX_STANDARD 23)
project(SmallCudaLib LANGUAGES CXX)

add_library(smallcudalib STATIC src/safetensor.cpp src/tensor.cpp src/gem.cpp src/mapped_file.cpp)
target_compile_features(smallcudalib PUBLIC cxx_std_23)
target_compile_options(smallcudalib INTERFACE -Wall -Wextra -Wpedantic)


add_executable(engine apps/main.cpp)
target_link_libraries(engine PRIVATE smallcudalib)
target_compile_options(engine INTERFACE -Wall -Wextra -Wpedantic)

add_executable(benchmark apps/bench.cpp)
target_link_libraries(benchmark PRIVATE smallcudalib)
target_compile_options(benchmark INTERFACE -Wall -Wextra -Wpedantic)

target_include_directories(smallcudalib PUBLIC include)


FetchContent_Declare(
    json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG 55f93686c01528224f448c19128836e7df245f72
)
FetchContent_MakeAvailable(json)
target_link_libraries(smallcudalib PRIVATE nlohmann_json::nlohmann_json)
