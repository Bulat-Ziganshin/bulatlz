# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Bulat Ziganshin

# Verifies libbulatlz symbol table invariants via nm / llvm-nm.
#
# Expected -D variables:
#   NM_TOOL         - path to llvm-nm or nm
#   LIB_FILE        - path to built library ($<TARGET_FILE:bulatlz>)
#   IMPORT_LIB_FILE - path to linker library ($<TARGET_LINKER_FILE:bulatlz>)
#   IS_SHARED       - 1 if BUILD_SHARED_LIBS=ON, 0 if static
#   HAS_ASM         - 1 if BULATLZ_ENABLE_ASM=ON, 0 otherwise
#   IS_WIN32        - 1 on Windows, 0 otherwise
#   IS_APPLE        - 1 on macOS, 0 otherwise

set(EXPECTED_PUBLIC_SYMBOLS
    bulatlz_cctx_create
    bulatlz_cctx_destroy
    bulatlz_cctx_error_message
    bulatlz_cctx_get_info
    bulatlz_cctx_prepare
    bulatlz_cctx_reset
    bulatlz_compress
    bulatlz_compress_begin
    bulatlz_compress_bound
    bulatlz_compress_chunk
    bulatlz_default_level
    bulatlz_detect_isa
    bulatlz_max_level
    bulatlz_min_level
    bulatlz_params_init_default
    bulatlz_params_init_level
    bulatlz_recommended_input_overrun
    bulatlz_status_string
    bulatlz_version_number
    bulatlz_version_string
    bulatlz_xxh64_digest
    bulatlz_xxh64_init
    bulatlz_xxh64_update
    bulatlz_zstd_write_frame_header
)
list(LENGTH EXPECTED_PUBLIC_SYMBOLS _expected_count)

function(parse_nm_symbols nm_output out_var)
    string(REPLACE "\r\n" "\n" _norm "${nm_output}")
    string(REPLACE "\n" ";" _lines "${_norm}")
    set(_syms "")
    foreach(_line IN LISTS _lines)
        # Match lines like: "000001a0 T bulatlz_cctx_create" or "         U foo"
        if(_line MATCHES "^[0-9a-fA-F ]* ([A-Za-z]) ([^ ]+)$")
            set(_type "${CMAKE_MATCH_1}")
            set(_name "${CMAKE_MATCH_2}")
            # Strip single Mach-O leading underscore when checking C ABI names
            if(IS_APPLE AND _name MATCHES "^_(.+)$")
                set(_name "${CMAKE_MATCH_1}")
            endif()
            list(APPEND _syms "${_type}:${_name}")
        endif()
    endforeach()
    set(${out_var} "${_syms}" PARENT_SCOPE)
endfunction()

function(parse_nm_undef_symbols nm_output out_var)
    string(REPLACE "\r\n" "\n" _norm "${nm_output}")
    string(REPLACE "\n" ";" _lines "${_norm}")
    set(_syms "")
    foreach(_line IN LISTS _lines)
        set(_name "")
        if(_line MATCHES "^[0-9a-fA-F ]* [Uu] ([^ ]+)$")
            set(_name "${CMAKE_MATCH_1}")
        elseif(IS_APPLE AND _line MATCHES "^([^ :]+)$")
            # Classic Apple BSD nm -u prints bare symbol names without a leading "U"
            set(_name "${CMAKE_MATCH_1}")
        endif()
        if(NOT _name STREQUAL "")
            if(IS_APPLE AND _name MATCHES "^_(.+)$")
                set(_name "${CMAKE_MATCH_1}")
            endif()
            list(APPEND _syms "${_name}")
        endif()
    endforeach()
    set(${out_var} "${_syms}" PARENT_SCOPE)
endfunction()

if(IS_SHARED)
    if(IS_WIN32)
        # On Windows PE/COFF, inspect the import library (.dll.a) for exported symbols
        execute_process(
            COMMAND "${NM_TOOL}" -g --defined-only "${IMPORT_LIB_FILE}"
            RESULT_VARIABLE _rc
            OUTPUT_VARIABLE _nm_out
            ERROR_VARIABLE  _nm_err
        )
    elseif(IS_APPLE)
        execute_process(
            COMMAND "${NM_TOOL}" -gU "${LIB_FILE}"
            RESULT_VARIABLE _rc
            OUTPUT_VARIABLE _nm_out
            ERROR_VARIABLE  _nm_err
        )
    else()
        execute_process(
            COMMAND "${NM_TOOL}" -D -g --defined-only "${LIB_FILE}"
            RESULT_VARIABLE _rc
            OUTPUT_VARIABLE _nm_out
            ERROR_VARIABLE  _nm_err
        )
    endif()

    if(NOT _rc EQUAL 0)
        message(FATAL_ERROR "nm failed on shared library (${_rc}): ${_nm_err}")
    endif()

    parse_nm_symbols("${_nm_out}" _entries)
    set(_exported_funcs "")
    foreach(_entry IN LISTS _entries)
        string(REGEX REPLACE "^([A-Za-z]):(.*)$" "\\1" _type "${_entry}")
        string(REGEX REPLACE "^([A-Za-z]):(.*)$" "\\2" _name "${_entry}")
        if(_type STREQUAL "T")
            # Ignore toolchain/loader boilerplate symbols on ELF/MinGW
            if(_name MATCHES "^(_init|_fini|__bss_start|_edata|_end|__cxa_|_ITM_|__gmon_start__|_GLOBAL_OFFSET_TABLE_)")
                continue()
            endif()
            # On Windows COFF short-import .lib (MSVC), llvm-nm emits T __imp_<fn> alongside
            # T <fn>, and GNU nm emits T .text section symbols.
            if(IS_WIN32 AND _name MATCHES "^(__imp_|\\.text$)")
                continue()
            endif()
            list(APPEND _exported_funcs "${_name}")
        elseif(_type MATCHES "^[DBR]$")
            if(_name MATCHES "^(__imp_)?(bulatlz_asm_|bdf_|bzs_|BZS_XXH_|lz_|ZSTD_|FSE_|HUF_|HIST_|ERR_|XXH_|_ZN7bulatlz|_ZNK7bulatlz|\\?.*bulatlz)")
                message(FATAL_ERROR "Shared library leaked internal data symbol: ${_type} ${_name}")
            endif()
        elseif(IS_WIN32 AND _type STREQUAL "I")
            if(_name MATCHES "^__imp_(bulatlz_asm_|bdf_|bzs_|BZS_XXH_|lz_|ZSTD_|FSE_|HUF_|HIST_|ERR_|XXH_|_ZN7bulatlz|_ZNK7bulatlz|\\?.*bulatlz)")
                message(FATAL_ERROR "Shared library leaked internal import symbol: ${_type} ${_name}")
            endif()
        endif()
    endforeach()

    list(REMOVE_DUPLICATES _exported_funcs)
    list(SORT _exported_funcs)

    set(_expected_sorted ${EXPECTED_PUBLIC_SYMBOLS})
    list(SORT _expected_sorted)

    if(NOT _exported_funcs STREQUAL _expected_sorted)
        message(FATAL_ERROR
            "Shared library exported function mismatch!\n"
            "  Expected: ${_expected_sorted}\n"
            "  Actual:   ${_exported_funcs}"
        )
    endif()

    message(STATUS "check_symbols (shared): OK (${LIB_FILE} exports exact ${_expected_count} bulatlz_* symbols)")
else()
    # Static archive verification
    if(IS_APPLE)
        execute_process(
            COMMAND "${NM_TOOL}" -gU "${LIB_FILE}"
            RESULT_VARIABLE _rc
            OUTPUT_VARIABLE _nm_def_out
            ERROR_VARIABLE  _nm_def_err
        )
    else()
        execute_process(
            COMMAND "${NM_TOOL}" -g --defined-only "${LIB_FILE}"
            RESULT_VARIABLE _rc
            OUTPUT_VARIABLE _nm_def_out
            ERROR_VARIABLE  _nm_def_err
        )
    endif()
    if(NOT _rc EQUAL 0)
        message(FATAL_ERROR "nm (defined symbols) failed on ${LIB_FILE} (${_rc}): ${_nm_def_err}")
    endif()

    parse_nm_symbols("${_nm_def_out}" _def_entries)
    set(_def_names "")
    # Allowlist of permitted defined global symbols in static libbulatlz:
    #   - Project/backend prefixes: bulatlz_, bdf_, bzs_ (plus MinGW .refptr.* stubs for them)
    #   - Compiler/sanitizer/COMDAT boilerplate: ASan/UBSan/Sancov/LLVM, MSVC constant pools/literals/ISA flag
    set(_allowed_static_re
        "^(bulatlz_|bdf_|bzs_|\\.refptr\\.(bulatlz_|bdf_|bzs_)|__asan_|___asan_|__odr_asan[._]|___odr_asan[._]|__ubsan_|__lsan_|__msan_|__tsan_|__sancov_|__llvm_|__gcov_|__real@|__xmm@|__ymm@|__mask|__local_stdio_|__isa_available_default$|\\?\\?_C@)"
    )
    foreach(_entry IN LISTS _def_entries)
        string(REGEX REPLACE "^([A-Za-z]):(.*)$" "\\1" _type "${_entry}")
        string(REGEX REPLACE "^([A-Za-z]):(.*)$" "\\2" _name "${_entry}")
        list(APPEND _def_names "${_name}")

        if(_name MATCHES "^(_ZN7bulatlz|_ZNK7bulatlz|\\?.*bulatlz)")
            message(FATAL_ERROR "C++ mangled bulatlz symbol leaked into ${LIB_FILE}: ${_name}")
        endif()
        if(_type STREQUAL "A")
            # Ignore COFF/ELF absolute metadata symbols (e.g. @feat.00, @comp.id)
            continue()
        endif()
        if(NOT _name MATCHES "${_allowed_static_re}")
            message(FATAL_ERROR "Unexpected global symbol leaked into static ${LIB_FILE}: ${_type} ${_name}")
        endif()
    endforeach()
    list(REMOVE_DUPLICATES _def_names)

    # 1. All public C API symbols must be defined
    foreach(_sym IN LISTS EXPECTED_PUBLIC_SYMBOLS)
        list(FIND _def_names "${_sym}" _idx)
        if(_idx EQUAL -1)
            message(FATAL_ERROR "Missing public C API symbol in ${LIB_FILE}: ${_sym}")
        endif()
    endforeach()

    # 2. Archive must be self-contained (includes deflate + zstd backends + production ASM)
    set(_required_internal
        bdf_state_create
        bdf_flush_block
        bzs_state_create
        bzs_encode_block
    )
    if(HAS_ASM)
        list(APPEND _required_internal
            bulatlz_asm_opt_mf_age_w8_avx2
            bulatlz_asm_opt_mf_age_w16_avx2
            bulatlz_asm_opt_mf_age_w32_avx2
            bulatlz_asm_opt_mf_pass1_l4_w8_avx2
            bulatlz_asm_opt_mf_pass1_insert_l4_w8_avx2
            bulatlz_asm_opt_mf_pass1_insert_l4_w16_avx2
            bulatlz_asm_opt_mf_pass1_insert_l4_w32_avx2
            bulatlz_asm_opt_mf_pass1_insert_l5_w8_avx2
            bulatlz_asm_opt_mf_pass1_insert_l5_w16_avx2
            bulatlz_asm_opt_mf_pass1_insert_l5_w32_avx2
            bulatlz_asm_opt_mf_pass2_m32_avx2
            bulatlz_asm_opt_parser_deflate_k3_avx2
            bulatlz_asm_opt_parser_zstd_k3_avx2
            bulatlz_asm_opt_parser_zstd_s3_k3_avx2
        )
    endif()
    foreach(_sym IN LISTS _required_internal)
        list(FIND _def_names "${_sym}" _idx)
        if(_idx EQUAL -1)
            message(FATAL_ERROR "Static archive ${LIB_FILE} is not self-contained (missing ${_sym})")
        endif()
    endforeach()

    # 3. Every undefined internal backend/kernel symbol referenced inside the archive must be satisfied internally
    execute_process(
        COMMAND "${NM_TOOL}" -u "${LIB_FILE}"
        RESULT_VARIABLE _rc_u
        OUTPUT_VARIABLE _nm_undef_out
        ERROR_VARIABLE  _nm_undef_err
    )
    if(NOT _rc_u EQUAL 0)
        message(FATAL_ERROR "nm (-u) failed on ${LIB_FILE} (${_rc_u}): ${_nm_undef_err}")
    endif()

    parse_nm_undef_symbols("${_nm_undef_out}" _undef_names)
    foreach(_name IN LISTS _undef_names)
        if(_name MATCHES "^(__cxa_|__gxx_personality|_Unwind_|_Zn[aw]|_Zd[al]|_ZSt|_ZTVN10__cxxabiv1|\\?\\?[23]@YAPAX|\\?\\?_U|\\?\\?_V)")
            message(FATAL_ERROR "C++ runtime/ABI symbol leaked into pure-C ${LIB_FILE}: ${_name}")
        endif()
        if(_name MATCHES "^(bdf_|bzs_|bulatlz_)")
            list(FIND _def_names "${_name}" _idx)
            if(_idx EQUAL -1)
                message(FATAL_ERROR "Unresolved internal symbol in ${LIB_FILE}: ${_name}")
            endif()
        endif()
    endforeach()

    message(STATUS "check_symbols (static): OK (${LIB_FILE} is self-contained, ${_expected_count} public API symbols, 0 archived/unprefixed/C++ leaks)")
endif()
