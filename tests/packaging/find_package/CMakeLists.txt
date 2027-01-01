# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Bulat Ziganshin

cmake_minimum_required(VERSION 3.21)

project(bulatlz_find_package_consumer LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(BulatLZ 0.1 CONFIG REQUIRED)

add_executable(consumer_cxx "${CMAKE_CURRENT_LIST_DIR}/../consumer.cpp")
target_link_libraries(consumer_cxx PRIVATE bulatlz::bulatlz)

add_executable(consumer_c "${CMAKE_CURRENT_LIST_DIR}/../consumer.c")
target_link_libraries(consumer_c PRIVATE bulatlz::bulatlz)

if(MSVC)
    target_compile_options(consumer_cxx PRIVATE /W4)
    target_compile_options(consumer_c PRIVATE /W4)
else()
    target_compile_options(consumer_cxx PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(consumer_c PRIVATE -Wall -Wextra -Wpedantic)
endif()
