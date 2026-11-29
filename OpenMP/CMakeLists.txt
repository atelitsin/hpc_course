cmake_minimum_required(VERSION 3.20)

if(APPLE AND NOT DEFINED CMAKE_CXX_COMPILER AND EXISTS /opt/homebrew/bin/g++-16)
    set(CMAKE_CXX_COMPILER /opt/homebrew/bin/g++-16)
endif()

project(hpc_openmp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(OpenMP REQUIRED COMPONENTS CXX)

add_subdirectory(1_task)
add_subdirectory(2_task)
add_subdirectory(3_task)
add_subdirectory(4_task)
add_subdirectory(5_task)

add_subdirectory(6_task)
add_subdirectory(7_task)

add_subdirectory(8_task)
add_subdirectory(9_task)
