# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Bulat Ziganshin

cmake_minimum_required(VERSION 3.21)

project(bulatlz_add_subdirectory_c_consumer LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

# Keep DLL and consumer executable together on Windows for shared builds
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

set(BULATLZ_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../../.." CACHE PATH "Path to BulatLZ source directory")
add_subdirectory("${BULATLZ_SOURCE_DIR}" bulatlz_subbuild)

if(CMAKE_CXX_COMPILER_LOADED)
    message(FATAL_ERROR "C++ compiler was unexpectedly enabled during C-only add_subdirectory")
endif()
if(TARGET blz OR TARGET lz OR TARGET test-bulatlz-api-contracts OR TARGET test-bulatlz-c-api)
    message(FATAL_ERROR "Top-level CLI/research/test targets were unexpectedly defined in add_subdirectory")
endif()

add_executable(embed_c "${CMAKE_CURRENT_LIST_DIR}/../consumer.c")
target_link_libraries(embed_c PRIVATE bulatlz::bulatlz)

if(MSVC)
    target_compile_options(embed_c PRIVATE /W4)
else()
    target_compile_options(embed_c PRIVATE -Wall -Wextra -Wpedantic)
endif()
