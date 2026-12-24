cmake_minimum_required(VERSION 3.22)
project(FastDataCpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED True)

find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

# Ask Python for the exact pybind11 CMake directory
execute_process(
    COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
find_package(pybind11 CONFIG REQUIRED)

# Build the native Python extension module (.pyd on Windows)
pybind11_add_module(fast_stats fast_stats.cpp)
