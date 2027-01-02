# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Bulat Ziganshin

cmake_minimum_required(VERSION 3.21)

project(BulatLZ
    VERSION 0.1.0
    DESCRIPTION "High-performance SIMD branchless LZ optimal parser and match-finder library"
    HOMEPAGE_URL "https://github.com/Bulat-Ziganshin/bulatlz"
    LANGUAGES C
)

include(GNUInstallDirs)

# Default to Release on single-config generators for standalone top-level builds
if(PROJECT_IS_TOP_LEVEL AND NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type (Release, RelWithDebInfo, Debug, MinSizeRel)" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Release" "RelWithDebInfo" "Debug" "MinSizeRel")
    message(STATUS "BulatLZ: CMAKE_BUILD_TYPE not specified; defaulting to Release")
endif()

# ---------------------------------------------------------------------------
# Language standards & build options
# ---------------------------------------------------------------------------
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

if(PROJECT_IS_TOP_LEVEL)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

# Auto-detect x86-64 target for NASM assembly kernels (disabled on ARM64 / non-x86-64)
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _bulatlz_proc)
set(_bulatlz_is_x86_64 OFF)
if(CMAKE_SIZEOF_VOID_P EQUAL 8 AND _bulatlz_proc MATCHES "^(x86_64|amd64|x64)$")
    set(_bulatlz_is_x86_64 ON)
endif()
if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    if(CMAKE_OSX_ARCHITECTURES STREQUAL "x86_64")
        set(_bulatlz_is_x86_64 ON)
    else()
        # Disable x86-64 NASM for arm64 or universal multi-arch builds
        set(_bulatlz_is_x86_64 OFF)
    endif()
endif()

option(BUILD_SHARED_LIBS "Build shared libraries instead of static libraries" OFF)
option(BULATLZ_ENABLE_ASM "Enable NASM x86-64 assembly kernels" ${_bulatlz_is_x86_64})
option(BULATLZ_BUILD_CLI "Build the blz command-line utility" ${PROJECT_IS_TOP_LEVEL})
option(BULATLZ_BUILD_RESEARCH "Build the lz research CLI executable" ${PROJECT_IS_TOP_LEVEL})
set(_bulatlz_default_tests ${PROJECT_IS_TOP_LEVEL})
if(DEFINED BUILD_TESTING AND NOT BUILD_TESTING)
    set(_bulatlz_default_tests OFF)
endif()
option(BULATLZ_BUILD_TESTS "Build unit tests and register with CTest" ${_bulatlz_default_tests})
option(BULATLZ_INSTALL "Generate CMake install and package config rules" ${PROJECT_IS_TOP_LEVEL})
option(BULATLZ_NATIVE_ARCH "Enable -march=native for local benchmarking" OFF)
option(BULATLZ_REQUIRE_TEST_DECODERS "Require zlib and libzstd test decoders when BULATLZ_BUILD_TESTS=ON" OFF)
option(BULATLZ_REQUIRE_SYMBOL_AUDIT "Require nm/llvm-nm symbol audit test when BULATLZ_BUILD_TESTS=ON" OFF)

if(BULATLZ_BUILD_CLI OR BULATLZ_BUILD_RESEARCH OR BULATLZ_BUILD_TESTS)
    enable_language(CXX)
    if(BULATLZ_BUILD_RESEARCH OR BULATLZ_BUILD_TESTS)
        set(CMAKE_CXX_STANDARD 17)
    else()
        set(CMAKE_CXX_STANDARD 11)
    endif()
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
endif()

if(BULATLZ_ENABLE_ASM AND NOT _bulatlz_is_x86_64)
    message(FATAL_ERROR
        "BULATLZ_ENABLE_ASM=ON requires an x86-64 target "
        "(CMAKE_SYSTEM_PROCESSOR='${CMAKE_SYSTEM_PROCESSOR}', "
        "CMAKE_SIZEOF_VOID_P='${CMAKE_SIZEOF_VOID_P}'). "
        "Configure with -DBULATLZ_ENABLE_ASM=OFF."
    )
endif()
if(NOT BULATLZ_ENABLE_ASM)
    message(WARNING
        "BulatLZ: BULATLZ_ENABLE_ASM=OFF (target '${CMAKE_SYSTEM_PROCESSOR}', "
        "${CMAKE_SIZEOF_VOID_P}-byte pointers). Building without x86-64 AVX2 assembly "
        "kernels - compression calls and 'blz' will return BULATLZ_ERR_UNSUPPORTED."
    )
endif()

# Common warning & optimization flags interface target (C/C++ only; never leak to NASM)
add_library(bulatlz_warnings INTERFACE)
if(MSVC)
    target_compile_options(bulatlz_warnings INTERFACE
        $<$<COMPILE_LANGUAGE:C,CXX>:/W4>
        $<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>
        $<$<COMPILE_LANGUAGE:C,CXX>:/wd4127>
        $<$<COMPILE_LANGUAGE:C,CXX>:/wd4324>
    )
    target_compile_definitions(bulatlz_warnings INTERFACE
        $<$<COMPILE_LANGUAGE:C,CXX>:_CRT_SECURE_NO_WARNINGS>
    )
    if(BULATLZ_NATIVE_ARCH)
        target_compile_options(bulatlz_warnings INTERFACE
            $<$<COMPILE_LANGUAGE:C,CXX>:/arch:AVX2>
        )
    endif()
else()
    target_compile_options(bulatlz_warnings INTERFACE
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wall -Wextra -Wpedantic>
    )
    if(BULATLZ_NATIVE_ARCH)
        target_compile_options(bulatlz_warnings INTERFACE
            $<$<COMPILE_LANGUAGE:C,CXX>:-march=native>
        )
    endif()
endif()

# Keep assert() active in unit tests even under RelWithDebInfo / Release presets
add_library(bulatlz_test_flags INTERFACE)
if(MSVC)
    target_compile_options(bulatlz_test_flags INTERFACE
        $<$<COMPILE_LANGUAGE:C,CXX>:/UNDEBUG>
    )
else()
    target_compile_options(bulatlz_test_flags INTERFACE
        $<$<COMPILE_LANGUAGE:C,CXX>:-UNDEBUG>
    )
endif()

# ---------------------------------------------------------------------------
# Optional NASM x86-64 kernels (lib/asm/avx2/*.asm)
# ---------------------------------------------------------------------------
if(BULATLZ_ENABLE_ASM)
    if(CMAKE_GENERATOR MATCHES "^(Visual Studio|Xcode)")
        message(FATAL_ERROR
            "CMake generator '${CMAKE_GENERATOR}' does not support ASM_NASM required by BULATLZ_ENABLE_ASM=ON. "
            "Re-configure with Ninja or Makefiles (e.g. 'cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release'), "
            "or pass '-DBULATLZ_ENABLE_ASM=OFF' (compression will return BULATLZ_ERR_UNSUPPORTED)."
        )
    endif()

    # Locate NASM and verify version >= 2.14 before enable_language(ASM_NASM) so
    # missing installs or macOS's legacy /usr/bin/nasm (0.98.40) fail clearly.
    unset(_bulatlz_nasm_exe)
    if(CMAKE_ASM_NASM_COMPILER)
        set(_bulatlz_nasm_exe "${CMAKE_ASM_NASM_COMPILER}")
        if(NOT EXISTS "${_bulatlz_nasm_exe}")
            unset(_bulatlz_nasm_resolved)
            find_program(_bulatlz_nasm_resolved NAMES "${_bulatlz_nasm_exe}" NO_CACHE)
            if(_bulatlz_nasm_resolved)
                set(_bulatlz_nasm_exe "${_bulatlz_nasm_resolved}")
            endif()
        endif()
    elseif(DEFINED ENV{ASM_NASM} AND NOT "$ENV{ASM_NASM}" STREQUAL "")
        set(_bulatlz_nasm_exe "$ENV{ASM_NASM}")
        if(NOT EXISTS "${_bulatlz_nasm_exe}")
            unset(_bulatlz_nasm_resolved)
            find_program(_bulatlz_nasm_resolved NAMES "${_bulatlz_nasm_exe}" NO_CACHE)
            if(_bulatlz_nasm_resolved)
                set(_bulatlz_nasm_exe "${_bulatlz_nasm_resolved}")
            endif()
        endif()
    elseif(APPLE)
        # Prefer Homebrew NASM over Apple's legacy /usr/bin/nasm (0.98.40).
        find_program(_bulatlz_nasm_exe NAMES nasm HINTS "/usr/local/bin" "/opt/homebrew/bin" NO_CACHE)
    elseif(WIN32)
        # Check standard Windows NASM installer / Chocolatey directories after PATH.
        set(_bulatlz_nasm_win_paths "")
        if(DEFINED ENV{ProgramFiles} AND NOT "$ENV{ProgramFiles}" STREQUAL "")
            list(APPEND _bulatlz_nasm_win_paths "$ENV{ProgramFiles}/NASM")
        endif()
        if(DEFINED ENV{LOCALAPPDATA} AND NOT "$ENV{LOCALAPPDATA}" STREQUAL "")
            list(APPEND _bulatlz_nasm_win_paths "$ENV{LOCALAPPDATA}/bin/NASM")
        endif()
        find_program(_bulatlz_nasm_exe NAMES nasm PATHS ${_bulatlz_nasm_win_paths} NO_CACHE)
    else()
        find_program(_bulatlz_nasm_exe NAMES nasm NO_CACHE)
    endif()

    if(NOT _bulatlz_nasm_exe)
        message(FATAL_ERROR
            "BulatLZ requires NASM >= 2.14 when BULATLZ_ENABLE_ASM=ON, but 'nasm' was not found on PATH.\n"
            "Install NASM (e.g. 'apt install nasm', 'brew install nasm', 'choco install nasm', "
            "or MSYS2 'pacman -S mingw-w64-ucrt-x86_64-nasm') or configure with -DBULATLZ_ENABLE_ASM=OFF."
        )
    endif()

    execute_process(
        COMMAND "${_bulatlz_nasm_exe}" -v
        RESULT_VARIABLE _bulatlz_nasm_rc
        OUTPUT_VARIABLE _bulatlz_nasm_ver_out
        ERROR_VARIABLE  _bulatlz_nasm_ver_err
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_STRIP_TRAILING_WHITESPACE
    )
    set(_bulatlz_nasm_version "")
    if(_bulatlz_nasm_rc EQUAL 0 AND _bulatlz_nasm_ver_out MATCHES "NASM version ([0-9]+\\.[0-9]+(\\.[0-9]+)?)")
        set(_bulatlz_nasm_version "${CMAKE_MATCH_1}")
    endif()
    if(NOT _bulatlz_nasm_version)
        message(FATAL_ERROR
            "Failed to determine NASM version from '${_bulatlz_nasm_exe} -v' "
            "(exit ${_bulatlz_nasm_rc}): ${_bulatlz_nasm_ver_out} ${_bulatlz_nasm_ver_err}"
        )
    endif()
    if(_bulatlz_nasm_version VERSION_LESS "2.14")
        set(_bulatlz_nasm_hint "")
        if(APPLE)
            set(_bulatlz_nasm_hint
                " On macOS, install a current NASM via 'brew install nasm' and ensure Homebrew's bin directory "
                "precedes /usr/bin on PATH (or pass -DCMAKE_ASM_NASM_COMPILER=$(brew --prefix)/bin/nasm)."
            )
        endif()
        message(FATAL_ERROR
            "BulatLZ requires NASM >= 2.14, but '${_bulatlz_nasm_exe}' reported version ${_bulatlz_nasm_version}.${_bulatlz_nasm_hint}"
        )
    endif()
    if(NOT CMAKE_ASM_NASM_COMPILER)
        set(CMAKE_ASM_NASM_COMPILER "${_bulatlz_nasm_exe}" CACHE FILEPATH "NASM assembler" FORCE)
    endif()
    message(STATUS "BulatLZ NASM: ${_bulatlz_nasm_exe} (version ${_bulatlz_nasm_version})")

    # Explicit object format avoids MinGW/MSYS2 win32-vs-win64 auto-detection quirks
    if(WIN32)
        set(CMAKE_ASM_NASM_OBJECT_FORMAT win64)
    elseif(APPLE)
        set(CMAKE_ASM_NASM_OBJECT_FORMAT macho64)
    else()
        set(CMAKE_ASM_NASM_OBJECT_FORMAT elf64)
    endif()

    enable_language(ASM_NASM)

    file(GLOB BULATLZ_ASM_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/lib/asm/avx2/*.asm"
    )

    if(BULATLZ_ASM_SOURCES)
        add_library(bulatlz_asm OBJECT ${BULATLZ_ASM_SOURCES})
        # Preserve trailing slash so NASM resolves %include "asm/x64_abi.inc" and
        # nested %include "3rd-party/x86inc.asm" relative to lib/ from any build dir.
        target_compile_options(bulatlz_asm PRIVATE "-I${CMAKE_CURRENT_SOURCE_DIR}/lib/")
    endif()
endif()

# ---------------------------------------------------------------------------
# DEFLATE entropy backend (ebiggers/libdeflate in lib/3rd-party/libdeflate/)
# Built as OBJECT so libbulatlz is a single self-contained archive/shared lib.
# ---------------------------------------------------------------------------
add_library(bulatlz_deflate OBJECT
    "${CMAKE_CURRENT_SOURCE_DIR}/lib/3rd-party/libdeflate/deflate_backend_c.c"
)
target_include_directories(bulatlz_deflate PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/lib"
)
target_link_libraries(bulatlz_deflate PRIVATE bulatlz_warnings)
set_target_properties(bulatlz_deflate PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)
if(NOT WIN32)
    set_target_properties(bulatlz_deflate PROPERTIES
        C_VISIBILITY_PRESET hidden
    )
endif()

# ---------------------------------------------------------------------------
# Zstandard incremental entropy backend (facebook/zstd in lib/3rd-party/libzstd/)
# Built as OBJECT so libbulatlz is a single self-contained archive/shared lib.
# ---------------------------------------------------------------------------
add_library(bulatlz_zstd OBJECT
    "${CMAKE_CURRENT_SOURCE_DIR}/lib/3rd-party/libzstd/zstd_backend_c.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/lib/3rd-party/libzstd/zstd_utils_c.c"
)
target_include_directories(bulatlz_zstd PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/lib"
)
target_link_libraries(bulatlz_zstd PRIVATE bulatlz_warnings)
if(MSVC AND BULATLZ_ENABLE_ASM)
    # MSVC disables DYNAMIC_BMI2; enable STATIC_BMI2 strictly for the Pass 4 entropy
    # encoder TU (entered only after the x86-64-v3 CPUID check). Keep zstd_utils_c.c
    # scalar so ISA-independent public helpers never emit AVX2 instructions.
    set_source_files_properties(
        "${CMAKE_CURRENT_SOURCE_DIR}/lib/3rd-party/libzstd/zstd_backend_c.c"
        PROPERTIES COMPILE_OPTIONS "/arch:AVX2"
    )
endif()
set_target_properties(bulatlz_zstd PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)
if(NOT WIN32)
    set_target_properties(bulatlz_zstd PROPERTIES
        C_VISIBILITY_PRESET hidden
    )
endif()

# ---------------------------------------------------------------------------
# Unified BulatLZ library (public C11/C++11 API in include/)
# ---------------------------------------------------------------------------
add_library(bulatlz
    "${CMAKE_CURRENT_SOURCE_DIR}/lib/bulatlz.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/lib/common/mf_runner.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/lib/common/pipeline_common.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/lib/deflate/deflate_pipeline.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/lib/zstd/zstd_pipeline.c"
    $<TARGET_OBJECTS:bulatlz_deflate>
    $<TARGET_OBJECTS:bulatlz_zstd>
)
add_library(bulatlz::bulatlz ALIAS bulatlz)

if(PROJECT_VERSION_MAJOR EQUAL 0)
    set(_bulatlz_soversion "${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}")
    set(_bulatlz_compat_mode SameMinorVersion)
else()
    set(_bulatlz_soversion "${PROJECT_VERSION_MAJOR}")
    set(_bulatlz_compat_mode SameMajorVersion)
endif()

set_target_properties(bulatlz PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${_bulatlz_soversion}
    POSITION_INDEPENDENT_CODE ON
)
if(NOT WIN32)
    set_target_properties(bulatlz PROPERTIES
        C_VISIBILITY_PRESET hidden
    )
endif()

target_include_directories(bulatlz
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/lib"
)
target_compile_definitions(bulatlz PRIVATE BULATLZ_BUILDING=1)
if(BUILD_SHARED_LIBS)
    target_compile_definitions(bulatlz PUBLIC BULATLZ_SHARED=1)
endif()
target_link_libraries(bulatlz PRIVATE $<BUILD_INTERFACE:bulatlz_warnings>)
if(TARGET bulatlz_asm)
    target_sources(bulatlz PRIVATE $<TARGET_OBJECTS:bulatlz_asm>)
    target_compile_definitions(bulatlz PRIVATE BULATLZ_HAS_ASM=1)
endif()

# ---------------------------------------------------------------------------
# Threading library for CLI (blz) and multi-threaded tests (never linked to bulatlz)
# ---------------------------------------------------------------------------
if(BULATLZ_BUILD_CLI OR BULATLZ_BUILD_TESTS)
    set(THREADS_PREFER_PTHREAD_FLAG ON)
    find_package(Threads REQUIRED)
endif()

# ---------------------------------------------------------------------------
# User CLI executable (blz) - strictly consumes public bulatlz::bulatlz API
# ---------------------------------------------------------------------------
if(BULATLZ_BUILD_CLI)
    add_executable(blz
        cli/main.cpp
    )
    set_target_properties(blz PROPERTIES
        CXX_STANDARD 11
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    target_link_libraries(blz PRIVATE bulatlz_warnings bulatlz::bulatlz Threads::Threads)
    if(WIN32)
        target_link_libraries(blz PRIVATE shell32)
    elseif(BUILD_SHARED_LIBS)
        if(IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}")
            set(_bulatlz_blz_rpath "${CMAKE_INSTALL_LIBDIR}")
        else()
            file(RELATIVE_PATH _bulatlz_blz_rel_libdir
                "/${CMAKE_INSTALL_BINDIR}"
                "/${CMAKE_INSTALL_LIBDIR}"
            )
            string(REGEX REPLACE "/$" "" _bulatlz_blz_rel_libdir "${_bulatlz_blz_rel_libdir}")
            if(APPLE)
                set(_bulatlz_blz_rpath "@loader_path/${_bulatlz_blz_rel_libdir}")
            else()
                set(_bulatlz_blz_rpath "\$ORIGIN/${_bulatlz_blz_rel_libdir}")
            endif()
        endif()
        set_target_properties(blz PROPERTIES
            INSTALL_RPATH "${_bulatlz_blz_rpath}"
        )
    endif()
endif()

# ---------------------------------------------------------------------------
# Research CLI executable (lz)
# ---------------------------------------------------------------------------
if(BULATLZ_BUILD_RESEARCH)
    add_executable(lz
        research/main.cpp
    )
    target_include_directories(lz PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(lz PRIVATE bulatlz_warnings bulatlz::bulatlz)
    if(MSVC AND BULATLZ_ENABLE_ASM)
        target_compile_definitions(lz PRIVATE BULATLZ_ZSTD_BACKEND_REQUIRES_AVX2=1)
    endif()
    if(BUILD_SHARED_LIBS)
        # Shared libbulatlz hides internal bdf_*/bzs_* symbols used by research/engine codecs in lz
        target_link_libraries(lz PRIVATE bulatlz_deflate bulatlz_zstd)
    endif()
endif()

# ---------------------------------------------------------------------------
# Install & CMake package config (find_package(BulatLZ CONFIG))
# ---------------------------------------------------------------------------
if(BULATLZ_INSTALL)
    include(CMakePackageConfigHelpers)

    install(TARGETS bulatlz
        EXPORT BulatLZTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    )
    if(BULATLZ_BUILD_CLI)
        install(TARGETS blz
            RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
        )
    endif()
    install(FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/include/bulatlz.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/bulatlz.hpp"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    )

    set(BULATLZ_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/BulatLZ")

    install(EXPORT BulatLZTargets
        FILE BulatLZTargets.cmake
        NAMESPACE bulatlz::
        DESTINATION "${BULATLZ_INSTALL_CMAKEDIR}"
    )

    configure_package_config_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/BulatLZConfig.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/BulatLZConfig.cmake"
        INSTALL_DESTINATION "${BULATLZ_INSTALL_CMAKEDIR}"
    )

    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/BulatLZConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY ${_bulatlz_compat_mode}
    )

    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/BulatLZConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/BulatLZConfigVersion.cmake"
        DESTINATION "${BULATLZ_INSTALL_CMAKEDIR}"
    )

    # Relocatable prefix via ${pcfiledir} when libdir is relative; backslash-escape
    # spaces in absolute paths because bulatlz.pc leaves -L/-I unquoted for pkgconf.
    if(IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}")
        string(REPLACE " " "\\ " BULATLZ_PC_PREFIX "${CMAKE_INSTALL_PREFIX}")
    else()
        file(RELATIVE_PATH _bulatlz_pc_prefix_rel
            "${CMAKE_CURRENT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}/pkgconfig"
            "${CMAKE_CURRENT_BINARY_DIR}"
        )
        string(REGEX REPLACE "/$" "" _bulatlz_pc_prefix_rel "${_bulatlz_pc_prefix_rel}")
        set(BULATLZ_PC_PREFIX "\${pcfiledir}/${_bulatlz_pc_prefix_rel}")
    endif()
    if(IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}")
        string(REPLACE " " "\\ " BULATLZ_PC_INCLUDEDIR "${CMAKE_INSTALL_INCLUDEDIR}")
    else()
        set(BULATLZ_PC_INCLUDEDIR "\${prefix}/${CMAKE_INSTALL_INCLUDEDIR}")
    endif()
    if(IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}")
        string(REPLACE " " "\\ " BULATLZ_PC_LIBDIR "${CMAKE_INSTALL_LIBDIR}")
    else()
        set(BULATLZ_PC_LIBDIR "\${exec_prefix}/${CMAKE_INSTALL_LIBDIR}")
    endif()
    if(BUILD_SHARED_LIBS)
        set(BULATLZ_PC_CFLAGS " -DBULATLZ_SHARED=1")
    else()
        set(BULATLZ_PC_CFLAGS "")
    endif()
    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/bulatlz.pc.in"
        "${CMAKE_CURRENT_BINARY_DIR}/bulatlz.pc"
        @ONLY
    )
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/bulatlz.pc"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig"
    )

    install(FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE"
        "${CMAKE_CURRENT_SOURCE_DIR}/THIRD_PARTY_LICENSES.md"
        DESTINATION "${CMAKE_INSTALL_DOCDIR}"
    )
endif()

# ---------------------------------------------------------------------------
# Unit tests (CTest)
# ---------------------------------------------------------------------------
if(BULATLZ_BUILD_TESTS)
    enable_testing()

    # 1. Research engine & CLI unit tests (research/engine & research/)
    if(BULATLZ_BUILD_RESEARCH)
        foreach(_res_test IN ITEMS test-engine-mf test-engine-bt test-engine-parser test-lz-cli)
            if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/research/${_res_test}.cpp")
                add_executable(${_res_test} "tests/research/${_res_test}.cpp")
                target_include_directories(${_res_test} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
                target_link_libraries(${_res_test} PRIVATE bulatlz_warnings bulatlz_test_flags)
                add_test(NAME ${_res_test} COMMAND ${_res_test})
            endif()
        endforeach()
    endif()

    # 2. AVX2 Pass 1 + Pass 2 SoA NASM kernel verification test (lib)
    if(TARGET bulatlz_asm AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/lib/test-opt-mf-asm.cpp")
        add_executable(test-opt-mf-asm tests/lib/test-opt-mf-asm.cpp)
        target_include_directories(test-opt-mf-asm PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
        target_link_libraries(test-opt-mf-asm PRIVATE bulatlz_warnings bulatlz_test_flags bulatlz_asm)
        add_test(NAME test-opt-mf-asm COMMAND test-opt-mf-asm --verify)
        set_tests_properties(test-opt-mf-asm PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    # System prefix hint on Windows (MSYS2/UCRT64) for optional test decoders
    if(WIN32)
        get_filename_component(_bulatlz_cc_dir "${CMAKE_C_COMPILER}" DIRECTORY)
        get_filename_component(_bulatlz_cc_prefix "${_bulatlz_cc_dir}" DIRECTORY)
        list(APPEND CMAKE_PREFIX_PATH "${_bulatlz_cc_prefix}")
    endif()

    # Link system zlib if installed (MSYS2: pacman -S mingw-w64-ucrt-x86_64-zlib)
    find_package(ZLIB QUIET)
    if(ZLIB_FOUND)
        message(STATUS "BulatLZ test decoder (DEFLATE): zlib found (${ZLIB_VERSION_STRING})")
    else()
        message(STATUS "BulatLZ test decoder (DEFLATE): zlib NOT found (round-trip inflate verification disabled)")
        if(BULATLZ_REQUIRE_TEST_DECODERS)
            message(FATAL_ERROR "BULATLZ_REQUIRE_TEST_DECODERS=ON, but zlib was not found.")
        endif()
    endif()

    # 3. Real RFC 1951 DEFLATE backend round-trip test (lib)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/lib/test-deflate-backend.cpp")
        add_executable(test-deflate-backend tests/lib/test-deflate-backend.cpp)
        target_include_directories(test-deflate-backend PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
        target_link_libraries(test-deflate-backend PRIVATE bulatlz_warnings bulatlz_test_flags bulatlz_deflate)
        if(ZLIB_FOUND)
            target_link_libraries(test-deflate-backend PRIVATE ZLIB::ZLIB)
            target_compile_definitions(test-deflate-backend PRIVATE BULATLZ_HAS_ZLIB=1)
        endif()
        add_test(NAME test-deflate-backend COMMAND test-deflate-backend)
    endif()

    # 4. AVX2 DEFLATE Optimal Parser (Pass 3 & Pass 4) NASM kernel verification test (lib)
    if(TARGET bulatlz_asm AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/lib/test-opt-parser-deflate-asm.cpp")
        add_executable(test-opt-parser-deflate-asm
            tests/lib/test-opt-parser-deflate-asm.cpp
            "${CMAKE_CURRENT_SOURCE_DIR}/lib/deflate/deflate_pipeline.c"
        )
        target_include_directories(test-opt-parser-deflate-asm PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
        target_compile_definitions(test-opt-parser-deflate-asm PRIVATE BULATLZ_HAS_ASM=1)
        target_link_libraries(test-opt-parser-deflate-asm PRIVATE bulatlz_warnings bulatlz_test_flags bulatlz_asm bulatlz_deflate)
        if(ZLIB_FOUND)
            target_link_libraries(test-opt-parser-deflate-asm PRIVATE ZLIB::ZLIB)
            target_compile_definitions(test-opt-parser-deflate-asm PRIVATE BULATLZ_HAS_ZLIB=1)
        endif()
        add_test(NAME test-opt-parser-deflate-asm COMMAND test-opt-parser-deflate-asm --verify)
        set_tests_properties(test-opt-parser-deflate-asm PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    # 4b. AVX2 DEFLATE Optimal Parser s3 (inline 3..4B short-match) NASM kernel verification test (lib)
    if(TARGET bulatlz_asm AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/lib/test-opt-parser-deflate-s3-asm.cpp")
        add_executable(test-opt-parser-deflate-s3-asm
            tests/lib/test-opt-parser-deflate-s3-asm.cpp
            "${CMAKE_CURRENT_SOURCE_DIR}/lib/deflate/deflate_pipeline.c"
        )
        target_include_directories(test-opt-parser-deflate-s3-asm PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
        target_compile_definitions(test-opt-parser-deflate-s3-asm PRIVATE BULATLZ_HAS_ASM=1)
        target_link_libraries(test-opt-parser-deflate-s3-asm PRIVATE bulatlz_warnings bulatlz_test_flags bulatlz_asm bulatlz_deflate)
        if(ZLIB_FOUND)
            target_link_libraries(test-opt-parser-deflate-s3-asm PRIVATE ZLIB::ZLIB)
            target_compile_definitions(test-opt-parser-deflate-s3-asm PRIVATE BULATLZ_HAS_ZLIB=1)
        endif()
        add_test(NAME test-opt-parser-deflate-s3-asm COMMAND test-opt-parser-deflate-s3-asm --verify)
        set_tests_properties(test-opt-parser-deflate-s3-asm PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    # Optional system libzstd for independent decompression verification in test-zstd-backend
    find_package(zstd CONFIG QUIET)
    set(BULATLZ_ZSTD_DECODER_TARGET "")
    if(TARGET zstd::libzstd_static)
        set(BULATLZ_ZSTD_DECODER_TARGET zstd::libzstd_static)
    elseif(TARGET zstd::libzstd_shared)
        set(BULATLZ_ZSTD_DECODER_TARGET zstd::libzstd_shared)
    elseif(NOT CMAKE_DISABLE_FIND_PACKAGE_zstd)
        find_library(BULATLZ_ZSTD_DECODER_LIB NAMES libzstd.a zstd)
        find_path(BULATLZ_ZSTD_DECODER_INCLUDE_DIR NAMES zstd.h)
        if(BULATLZ_ZSTD_DECODER_LIB AND BULATLZ_ZSTD_DECODER_INCLUDE_DIR)
            add_library(bulatlz_zstd_decoder UNKNOWN IMPORTED)
            set_target_properties(bulatlz_zstd_decoder PROPERTIES
                IMPORTED_LOCATION "${BULATLZ_ZSTD_DECODER_LIB}"
                INTERFACE_INCLUDE_DIRECTORIES "${BULATLZ_ZSTD_DECODER_INCLUDE_DIR}"
            )
            if(NOT WIN32)
                set_property(TARGET bulatlz_zstd_decoder PROPERTY
                    INTERFACE_LINK_LIBRARIES Threads::Threads
                )
            endif()
            set(BULATLZ_ZSTD_DECODER_TARGET bulatlz_zstd_decoder)
        endif()
    endif()

    if(BULATLZ_ZSTD_DECODER_TARGET)
        message(STATUS "BulatLZ test decoder (Zstd): libzstd found (${BULATLZ_ZSTD_DECODER_TARGET})")
    else()
        message(STATUS "BulatLZ test decoder (Zstd): libzstd NOT found (round-trip zstd verification disabled)")
        if(BULATLZ_REQUIRE_TEST_DECODERS)
            message(FATAL_ERROR "BULATLZ_REQUIRE_TEST_DECODERS=ON, but libzstd was not found.")
        endif()
    endif()

    # 5. Real RFC 8878 Zstd incremental backend round-trip test (lib)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/lib/test-zstd-backend.cpp")
        add_executable(test-zstd-backend tests/lib/test-zstd-backend.cpp)
        target_include_directories(test-zstd-backend PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
        target_link_libraries(test-zstd-backend PRIVATE bulatlz_warnings bulatlz_test_flags bulatlz_zstd)
        if(MSVC AND BULATLZ_ENABLE_ASM)
            target_compile_definitions(test-zstd-backend PRIVATE BULATLZ_ZSTD_BACKEND_REQUIRES_AVX2=1)
        endif()
        if(BULATLZ_ZSTD_DECODER_TARGET)
            target_link_libraries(test-zstd-backend PRIVATE ${BULATLZ_ZSTD_DECODER_TARGET})
            target_compile_definitions(test-zstd-backend PRIVATE BULATLZ_HAS_LIBZSTD_DECODER=1)
        endif()
        add_test(NAME test-zstd-backend COMMAND test-zstd-backend)
        set_tests_properties(test-zstd-backend PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    # 6. AVX2 Zstd Optimal Parser (Pass 3, 2-state DP) NASM kernel verification test (lib)
    if(TARGET bulatlz_asm AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/lib/test-opt-parser-zstd-asm.cpp")
        add_executable(test-opt-parser-zstd-asm
            tests/lib/test-opt-parser-zstd-asm.cpp
            "${CMAKE_CURRENT_SOURCE_DIR}/lib/common/mf_runner.c"
            "${CMAKE_CURRENT_SOURCE_DIR}/lib/common/pipeline_common.c"
            "${CMAKE_CURRENT_SOURCE_DIR}/lib/zstd/zstd_pipeline.c"
        )
        target_include_directories(test-opt-parser-zstd-asm PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
        target_compile_definitions(test-opt-parser-zstd-asm PRIVATE BULATLZ_HAS_ASM=1)
        target_link_libraries(test-opt-parser-zstd-asm PRIVATE bulatlz_warnings bulatlz_test_flags bulatlz_asm bulatlz_zstd)
        if(BULATLZ_ZSTD_DECODER_TARGET)
            target_link_libraries(test-opt-parser-zstd-asm PRIVATE ${BULATLZ_ZSTD_DECODER_TARGET})
            target_compile_definitions(test-opt-parser-zstd-asm PRIVATE BULATLZ_HAS_LIBZSTD_DECODER=1)
        endif()
        add_test(NAME test-opt-parser-zstd-asm COMMAND test-opt-parser-zstd-asm --verify)
        set_tests_properties(test-opt-parser-zstd-asm PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    # 6b. AVX2 Zstd Optimal Parser s3 (inline 3..8B short-match) NASM kernel verification test (lib)
    if(TARGET bulatlz_asm AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/lib/test-opt-parser-zstd-s3-asm.cpp")
        add_executable(test-opt-parser-zstd-s3-asm
            tests/lib/test-opt-parser-zstd-s3-asm.cpp
            "${CMAKE_CURRENT_SOURCE_DIR}/lib/common/mf_runner.c"
            "${CMAKE_CURRENT_SOURCE_DIR}/lib/common/pipeline_common.c"
            "${CMAKE_CURRENT_SOURCE_DIR}/lib/zstd/zstd_pipeline.c"
        )
        target_include_directories(test-opt-parser-zstd-s3-asm PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
        target_compile_definitions(test-opt-parser-zstd-s3-asm PRIVATE BULATLZ_HAS_ASM=1)
        target_link_libraries(test-opt-parser-zstd-s3-asm PRIVATE bulatlz_warnings bulatlz_test_flags bulatlz_asm bulatlz_zstd)
        if(BULATLZ_ZSTD_DECODER_TARGET)
            target_link_libraries(test-opt-parser-zstd-s3-asm PRIVATE ${BULATLZ_ZSTD_DECODER_TARGET})
            target_compile_definitions(test-opt-parser-zstd-s3-asm PRIVATE BULATLZ_HAS_LIBZSTD_DECODER=1)
        endif()
        add_test(NAME test-opt-parser-zstd-s3-asm COMMAND test-opt-parser-zstd-s3-asm --verify)
        set_tests_properties(test-opt-parser-zstd-s3-asm PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    # 6c. AVX2 Zstd Backward Traceback (Pass 4) NASM kernel verification test (lib)
    if(TARGET bulatlz_asm AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/lib/test-opt-traceback-zstd-asm.cpp")
        add_executable(test-opt-traceback-zstd-asm
            tests/lib/test-opt-traceback-zstd-asm.cpp
            "${CMAKE_CURRENT_SOURCE_DIR}/lib/common/mf_runner.c"
            "${CMAKE_CURRENT_SOURCE_DIR}/lib/common/pipeline_common.c"
            "${CMAKE_CURRENT_SOURCE_DIR}/lib/zstd/zstd_pipeline.c"
        )
        target_include_directories(test-opt-traceback-zstd-asm PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
        target_compile_definitions(test-opt-traceback-zstd-asm PRIVATE BULATLZ_HAS_ASM=1)
        target_link_libraries(test-opt-traceback-zstd-asm PRIVATE bulatlz_warnings bulatlz_test_flags bulatlz_asm bulatlz_zstd)
        add_test(NAME test-opt-traceback-zstd-asm COMMAND test-opt-traceback-zstd-asm --verify)
        set_tests_properties(test-opt-traceback-zstd-asm PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    # 7. Strict C++11 / C11 public API consumer tests (strictly isolated to include/)
    foreach(_api_test IN ITEMS test-bulatlz-api-contracts test-bulatlz-api-roundtrip test-bulatlz-api-multistep test-bulatlz-api-safety)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/lib/${_api_test}.cpp")
            add_executable(${_api_test} "tests/lib/${_api_test}.cpp")
            set_target_properties(${_api_test} PROPERTIES
                CXX_STANDARD 11
                CXX_STANDARD_REQUIRED ON
                CXX_EXTENSIONS OFF
            )
            target_link_libraries(${_api_test} PRIVATE bulatlz::bulatlz Threads::Threads bulatlz_warnings bulatlz_test_flags)
            if(NOT MSVC)
                target_compile_options(${_api_test} PRIVATE -Wold-style-cast)
            endif()
            if(TARGET bulatlz_asm)
                target_compile_definitions(${_api_test} PRIVATE BULATLZ_HAS_ASM=1)
            endif()
            if(ZLIB_FOUND)
                target_link_libraries(${_api_test} PRIVATE ZLIB::ZLIB)
                target_compile_definitions(${_api_test} PRIVATE BULATLZ_HAS_ZLIB=1)
            endif()
            if(BULATLZ_ZSTD_DECODER_TARGET)
                target_link_libraries(${_api_test} PRIVATE ${BULATLZ_ZSTD_DECODER_TARGET})
                target_compile_definitions(${_api_test} PRIVATE BULATLZ_HAS_LIBZSTD_DECODER=1)
            endif()
            add_test(NAME ${_api_test} COMMAND ${_api_test})
            if(NOT _api_test STREQUAL "test-bulatlz-api-contracts")
                set_tests_properties(${_api_test} PROPERTIES SKIP_RETURN_CODE 77)
            endif()
        endif()
    endforeach()

    # 8. Strict C11 public API header consumer test (strictly isolated to include/bulatlz.h)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/lib/test-bulatlz-c-api.c")
        add_executable(test-bulatlz-c-api tests/lib/test-bulatlz-c-api.c)
        target_link_libraries(test-bulatlz-c-api PRIVATE bulatlz::bulatlz bulatlz_warnings bulatlz_test_flags)
        if(TARGET bulatlz_asm)
            target_compile_definitions(test-bulatlz-c-api PRIVATE BULATLZ_HAS_ASM=1)
        endif()
        add_test(NAME test-bulatlz-c-api COMMAND test-bulatlz-c-api)
    endif()

    # 9. User CLI (blz) unit & end-to-end verification tests
    if(BULATLZ_BUILD_CLI)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/cli/test-blz-cli-unit.cpp")
            add_executable(test-blz-cli-unit tests/cli/test-blz-cli-unit.cpp)
            target_include_directories(test-blz-cli-unit PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/cli")
            target_link_libraries(test-blz-cli-unit PRIVATE bulatlz::bulatlz Threads::Threads bulatlz_warnings bulatlz_test_flags)
            if(WIN32)
                target_link_libraries(test-blz-cli-unit PRIVATE shell32)
            endif()
            add_test(NAME test-blz-cli-unit COMMAND test-blz-cli-unit)
        endif()

        foreach(_cli_mt IN ITEMS test-blz-cli-mt test-blz-cli-mt-stream)
            if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/cli/${_cli_mt}.cpp")
                add_executable(${_cli_mt} "tests/cli/${_cli_mt}.cpp")
                target_include_directories(${_cli_mt} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/cli")
                target_link_libraries(${_cli_mt} PRIVATE bulatlz::bulatlz Threads::Threads bulatlz_warnings bulatlz_test_flags)
                if(WIN32)
                    target_link_libraries(${_cli_mt} PRIVATE shell32)
                endif()
                if(ZLIB_FOUND)
                    target_link_libraries(${_cli_mt} PRIVATE ZLIB::ZLIB)
                    target_compile_definitions(${_cli_mt} PRIVATE BULATLZ_HAS_ZLIB=1)
                endif()
                if(BULATLZ_ZSTD_DECODER_TARGET)
                    target_link_libraries(${_cli_mt} PRIVATE ${BULATLZ_ZSTD_DECODER_TARGET})
                    target_compile_definitions(${_cli_mt} PRIVATE BULATLZ_HAS_LIBZSTD_DECODER=1)
                endif()
                add_test(NAME ${_cli_mt} COMMAND ${_cli_mt} "$<TARGET_FILE:blz>")
            endif()
        endforeach()

        foreach(_cli_e2e IN ITEMS test-blz-cli-stream test-blz-cli-e2e test-blz-cli-bench-parity)
            if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/cli/${_cli_e2e}.cpp")
                add_executable(${_cli_e2e} "tests/cli/${_cli_e2e}.cpp")
                target_include_directories(${_cli_e2e} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/cli")
                target_link_libraries(${_cli_e2e} PRIVATE bulatlz::bulatlz bulatlz_warnings bulatlz_test_flags)
                if(WIN32)
                    target_link_libraries(${_cli_e2e} PRIVATE shell32)
                endif()
                if(ZLIB_FOUND)
                    target_link_libraries(${_cli_e2e} PRIVATE ZLIB::ZLIB)
                    target_compile_definitions(${_cli_e2e} PRIVATE BULATLZ_HAS_ZLIB=1)
                endif()
                if(BULATLZ_ZSTD_DECODER_TARGET)
                    target_link_libraries(${_cli_e2e} PRIVATE ${BULATLZ_ZSTD_DECODER_TARGET})
                    target_compile_definitions(${_cli_e2e} PRIVATE BULATLZ_HAS_LIBZSTD_DECODER=1)
                endif()
                if(_cli_e2e STREQUAL "test-blz-cli-bench-parity" AND BULATLZ_BUILD_RESEARCH)
                    add_test(NAME ${_cli_e2e} COMMAND ${_cli_e2e} "$<TARGET_FILE:blz>" "$<TARGET_FILE:lz>")
                else()
                    add_test(NAME ${_cli_e2e} COMMAND ${_cli_e2e} "$<TARGET_FILE:blz>")
                endif()
            endif()
        endforeach()
    endif()

    # 10. Symbol table & packaging audit via nm / llvm-nm
    find_program(BULATLZ_NM NAMES llvm-nm nm)
    if(BULATLZ_NM AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_symbols.cmake")
        message(STATUS "BulatLZ symbol audit: enabled (${BULATLZ_NM})")
        add_test(
            NAME test-bulatlz-symbols
            COMMAND "${CMAKE_COMMAND}"
                "-DNM_TOOL=${BULATLZ_NM}"
                "-DLIB_FILE=$<TARGET_FILE:bulatlz>"
                "-DIMPORT_LIB_FILE=$<TARGET_LINKER_FILE:bulatlz>"
                "-DIS_SHARED=$<BOOL:${BUILD_SHARED_LIBS}>"
                "-DHAS_ASM=$<BOOL:${BULATLZ_ENABLE_ASM}>"
                "-DIS_WIN32=$<BOOL:${WIN32}>"
                "-DIS_APPLE=$<BOOL:${APPLE}>"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_symbols.cmake"
        )
    else()
        message(STATUS "BulatLZ symbol audit: disabled (llvm-nm / nm not found)")
        if(BULATLZ_REQUIRE_SYMBOL_AUDIT)
            message(FATAL_ERROR "BULATLZ_REQUIRE_SYMBOL_AUDIT=ON, but neither llvm-nm nor nm was found.")
        endif()
    endif()
endif()
