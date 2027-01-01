// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin
//
// End-to-end tests invoking the blz executable for core compression, I/O, metadata, and safety rules.
// Test index:
//   - test_cli_help_version_and_cparams     : -h/-H/-V variants, --show-default-cparams wlog & ht3_table rules, CLI error exits
//   - test_cli_compress_levels_and_edges    : default Zstd/DEFLATE levels, --zstd=/--blz= (incl. ht3 verbose/override), checksum/wlog, edges, stdin/-c
//   - test_cli_multifile_metadata_and_skip  : multi-file separate/concat, upfront validation, mtime/chmod, suffix skip
//   - test_cli_safety_rm_null_and_posix     : same-file guard, --rm/-c/null/multi/fail, '--', null sink, symlinks/junctions, OS error detail, POSIX /dev/null, Linux /proc, FIFO & SIGTERM safety

#include <cassert>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#if !defined(_WIN32) && (defined(__unix__) || defined(__APPLE__))
#include <fcntl.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#endif

#include <bulatlz.hpp>

#include "console.hpp"
#include "fs.hpp"
#include "io.hpp"
#include "signals.hpp"
#include "test_blz_cli_helpers.hpp"

namespace {

using namespace blz_test;

void test_cli_help_version_and_cparams(const fs::path& blz_exe, const fs::path& tmp_dir) {
    const CmdResult h = run_blz(blz_exe, tmp_dir, {"-h"});
    assert(h.exit_code == 0);
    assert(h.stdout_text().find("Usage:") != std::string::npos);

    const CmdResult H = run_blz(blz_exe, tmp_dir, {"-H"});
    assert(H.exit_code == 0);
    assert(H.stdout_text().find("--deflate") != std::string::npos);
    assert(H.stdout_text().find("--no-check") != std::string::npos);
    assert(H.stdout_text().find("hashLog") != std::string::npos);
    assert(H.stdout_text().find("ht3=S") != std::string::npos);
    assert(H.stdout_text().find("ht3Log=N, ht3Bits=N") != std::string::npos);
    assert(H.stdout_text().find("ht3=128 KiB") != std::string::npos);
    assert(H.stdout_text().find("ht3=64 KiB") != std::string::npos);
    assert(H.stdout_text().find("parserK=K, k=K, K=K     Pass 3 inline matches per position (2..5;") != std::string::npos);
    assert(H.stdout_text().find("Built-in raw DEFLATE levels") != std::string::npos);
    assert(H.stdout_text().find("hash=128 KiB") != std::string::npos);
    assert(H.stdout_text().find("hash=512 KiB") != std::string::npos);
    assert(H.stdout_text().find("hlog=14") != std::string::npos);
    assert(H.stdout_text().find("hlog=16") != std::string::npos);

    const CmdResult v = run_blz(blz_exe, tmp_dir, {"-V"});
    assert(v.exit_code == 0);
    assert(v.stdout_text().find("BulatLZ CLI (blz)") != std::string::npos);

    const CmdResult qv = run_blz(blz_exe, tmp_dir, {"-qV"});
    assert(qv.exit_code == 0);
    const std::string qv_str = qv.stdout_text();
    const std::string expected_ver(BULATLZ_VERSION_STRING);
    assert(qv_str == expected_ver + "\n" || qv_str == expected_ver + "\r\n");

    const CmdResult vq = run_blz(blz_exe, tmp_dir, {"-Vq"});
    assert(vq.exit_code == 0 && vq.stdout_text() == qv_str);

    const CmdResult ver_q = run_blz(blz_exe, tmp_dir, {"--version", "-q"});
    assert(ver_q.exit_code == 0 && ver_q.stdout_text() == qv_str);

    const CmdResult vv = run_blz(blz_exe, tmp_dir, {"-vV"});
    assert(vv.exit_code == 0);
    assert(vv.stdout_text().find("ISA:") != std::string::npos);
    assert(vv.stdout_text().find("Codecs:") != std::string::npos);

    const CmdResult vv_rev = run_blz(blz_exe, tmp_dir, {"-Vv"});
    assert(vv_rev.exit_code == 0 && vv_rev.stdout_text() == vv.stdout_text());

    const CmdResult ver_v = run_blz(blz_exe, tmp_dir, {"--version", "-v"});
    assert(ver_v.exit_code == 0 && ver_v.stdout_text() == vv.stdout_text());

    const CmdResult bad_v_bogus = run_blz(blz_exe, tmp_dir, {"-V", "--bogus"});
    assert(bad_v_bogus.exit_code != 0 && bad_v_bogus.stderr_text.find("unknown option") != std::string::npos);

    const CmdResult bad_h_bogus = run_blz(blz_exe, tmp_dir, {"-h", "--bogus"});
    assert(bad_h_bogus.exit_code != 0 && bad_h_bogus.stderr_text.find("unknown option") != std::string::npos);

    const CmdResult bad_help_bogus = run_blz(blz_exe, tmp_dir, {"--help", "--bogus"});
    assert(bad_help_bogus.exit_code != 0 && bad_help_bogus.stderr_text.find("unknown option") != std::string::npos);

    const CmdResult bad_c = run_blz(blz_exe, tmp_dir, {"--deflate", "-C", "foo.bin"});
    assert(bad_c.exit_code != 0 && bad_c.stderr_text.find("checksum") != std::string::npos);

    const CmdResult bad_check = run_blz(blz_exe, tmp_dir, {"--deflate", "--check", "foo.bin"});
    assert(bad_check.exit_code != 0 && bad_check.stderr_text.find("checksum") != std::string::npos);

    const CmdResult cp = run_blz(blz_exe, tmp_dir, {"--no-check", "--show-default-cparams", "-11"});
    assert(cp.exit_code == 0);
    assert(cp.stdout_text().find("level -11") != std::string::npos);
    assert(cp.stdout_text().find("hash_bits=17") != std::string::npos);
    assert(cp.stdout_text().find("ht3_table      : 131,072 bytes (128 KiB, entries=16,384, ht3_bits=14)") != std::string::npos);
    assert(cp.stdout_text().find("parser_k       : 3") != std::string::npos);
    assert(cp.stdout_text().find("checksum       : none") != std::string::npos);

    const CmdResult cp8 = run_blz(blz_exe, tmp_dir, {"--show-default-cparams", "-8"});
    assert(cp8.exit_code == 0 && cp8.stdout_text().find("parser_k       : 2") != std::string::npos);

    const CmdResult cp_def_zstd = run_blz(blz_exe, tmp_dir, {"--show-default-cparams", "-11"});
    assert(cp_def_zstd.exit_code == 0);
    assert(cp_def_zstd.stdout_text().find("checksum       : xxh64") != std::string::npos);

    const CmdResult bad_lvl = run_blz(blz_exe, tmp_dir, {"-3"});
    assert(bad_lvl.exit_code != 0 && !bad_lvl.stderr_text.empty());

    const CmdResult bad_qq = run_blz(blz_exe, tmp_dir, {"-qq", "-3"});
    assert(bad_qq.exit_code != 0 && bad_qq.stderr_text.empty());

    const CmdResult bad_dec = run_blz(blz_exe, tmp_dir, {"-d", "foo.zst"});
    assert(bad_dec.exit_code != 0 && bad_dec.stderr_text.find("compression only") != std::string::npos);

    // --show-default-cparams wlog clamping, ht3_table sizing/hiding, & max(eff_dict, eff_block) rules
    const fs::path empty_cp_p = tmp_dir / "cp_empty.bin";
    const fs::path tiny_cp_p  = tmp_dir / "cp_tiny.bin";
    const fs::path sz4k_cp_p  = tmp_dir / "cp_4k.bin";
    const fs::path med_cp_p   = tmp_dir / "cp_10k.bin";
    write_bytes(empty_cp_p, {});
    write_bytes(tiny_cp_p, std::vector<uint8_t>(100u, static_cast<uint8_t>('A')));
    write_bytes(sz4k_cp_p, std::vector<uint8_t>(4096u, static_cast<uint8_t>('C')));
    write_bytes(med_cp_p, std::vector<uint8_t>(10000u, static_cast<uint8_t>('B')));

    const CmdResult cp_empty = run_blz(blz_exe, tmp_dir, {"--show-default-cparams", empty_cp_p.string()});
    assert(cp_empty.exit_code == 0 && cp_empty.stdout_text().find("wlog=10)") != std::string::npos);
    assert(cp_empty.stdout_text().find("wlog=0)") == std::string::npos);
    assert(cp_empty.stdout_text().find("ht3_table      : 16 bytes (16 B, entries=2, ht3_bits=1)") != std::string::npos);

    const CmdResult cp_tiny = run_blz(blz_exe, tmp_dir, {"--show-default-cparams", tiny_cp_p.string()});
    assert(cp_tiny.exit_code == 0 && cp_tiny.stdout_text().find("wlog=10)") != std::string::npos);
    assert(cp_tiny.stdout_text().find("wlog=7)") == std::string::npos);
    assert(cp_tiny.stdout_text().find("ht3_table      : 8,192 bytes (8 KiB, entries=1,024, ht3_bits=10)") != std::string::npos);

    const CmdResult cp_4k = run_blz(blz_exe, tmp_dir, {"--show-default-cparams", sz4k_cp_p.string()});
    assert(cp_4k.exit_code == 0
           && cp_4k.stdout_text().find("ht3_table      : 32,768 bytes (32 KiB, entries=4,096, ht3_bits=12)") != std::string::npos);

    const CmdResult cp_ov_tiny = run_blz(
        blz_exe, tmp_dir, {"--show-default-cparams", "--zstd=ht3=256k", tiny_cp_p.string()});
    assert(cp_ov_tiny.exit_code == 0
           && cp_ov_tiny.stdout_text().find("ht3_table      : 262,144 bytes (256 KiB, entries=32,768, ht3_bits=15)") != std::string::npos);

    const CmdResult cp_def_tiny = run_blz(blz_exe, tmp_dir, {"--deflate", "--show-default-cparams", tiny_cp_p.string()});
    assert(cp_def_tiny.exit_code == 0 && cp_def_tiny.stdout_text().find("wlog=10)") != std::string::npos);
    assert(cp_def_tiny.stdout_text().find("ht3_table      : 8,192 bytes (8 KiB, entries=1,024, ht3_bits=10)") != std::string::npos);

    const CmdResult cp_def_default = run_blz(blz_exe, tmp_dir, {"--deflate", "--show-default-cparams", "-8"});
    assert(cp_def_default.exit_code == 0 && cp_def_default.stdout_text().find("wlog=15)") != std::string::npos);
    assert(cp_def_default.stdout_text().find("parser_k       : 3") != std::string::npos);
    assert(cp_def_default.stdout_text().find("ht3_table      : 65,536 bytes (64 KiB, entries=8,192, ht3_bits=13)") != std::string::npos);

    const CmdResult cp_def_ht3_128k = run_blz(
        blz_exe, tmp_dir, {"--deflate", "--blz=ht3=128k", "--show-default-cparams"});
    assert(cp_def_ht3_128k.exit_code == 0
           && cp_def_ht3_128k.stdout_text().find("ht3_table      : 131,072 bytes (128 KiB, entries=16,384, ht3_bits=14)") != std::string::npos);

    const CmdResult cp_def_mml4 = run_blz(
        blz_exe, tmp_dir, {"--deflate", "--blz=mml=4", "--show-default-cparams"});
    assert(cp_def_mml4.exit_code == 0 && cp_def_mml4.stdout_text().find("ht3_table") == std::string::npos);

    const CmdResult cp_def_mml5 = run_blz(
        blz_exe, tmp_dir, {"--deflate", "--blz=mml=5,ht3=256k", "--show-default-cparams"});
    assert(cp_def_mml5.exit_code == 0 && cp_def_mml5.stdout_text().find("ht3_table") == std::string::npos);

    const CmdResult cp_mml4 = run_blz(blz_exe, tmp_dir, {"--show-default-cparams", "--zstd=mml=4"});
    assert(cp_mml4.exit_code == 0 && cp_mml4.stdout_text().find("ht3_table") == std::string::npos);

    const CmdResult cp_mml5 = run_blz(blz_exe, tmp_dir, {"--show-default-cparams", "--zstd=mml=5,ht3=256k"});
    assert(cp_mml5.exit_code == 0 && cp_mml5.stdout_text().find("ht3_table") == std::string::npos);

    const CmdResult cp_ht3_128m = run_blz(blz_exe, tmp_dir, {"--show-default-cparams", "--zstd=ht3=128m"});
    assert(cp_ht3_128m.exit_code == 0
           && cp_ht3_128m.stdout_text().find("ht3_table      : 134,217,728 bytes (128 MiB, entries=16,777,216, ht3_bits=24)") != std::string::npos);

    assert(run_blz(blz_exe, tmp_dir, {"--deflate", "--blz=ht3=129m", "--show-default-cparams"}).exit_code != 0);
    assert(run_blz(blz_exe, tmp_dir, {"--zstd=ht3=129m", "--show-default-cparams"}).exit_code != 0);

    const CmdResult cp_d4k_b128k_nofile = run_blz(
        blz_exe, tmp_dir, {"--show-default-cparams", "--zstd=d=4k,b=128k"});
    assert(cp_d4k_b128k_nofile.exit_code == 0
           && cp_d4k_b128k_nofile.stdout_text().find("wlog=17)") != std::string::npos);

    const CmdResult cp_d4k_b128k_10k = run_blz(
        blz_exe, tmp_dir, {"--show-default-cparams", "--zstd=d=4k,b=128k", med_cp_p.string()});
    assert(cp_d4k_b128k_10k.exit_code == 0
           && cp_d4k_b128k_10k.stdout_text().find("wlog=14)") != std::string::npos
           && cp_d4k_b128k_10k.stdout_text().find("ht3_table      : 131,072 bytes (128 KiB, entries=16,384, ht3_bits=14)") != std::string::npos);

    const CmdResult cp_d4m_tiny = run_blz(
        blz_exe, tmp_dir, {"--show-default-cparams", "--zstd=d=4m", tiny_cp_p.string()});
    assert(cp_d4m_tiny.exit_code == 0 && cp_d4m_tiny.stdout_text().find("wlog=10)") != std::string::npos);

    // Duplicate '-' (stdin) must fail upfront without creating output file
    const fs::path  dup_stdin_out = tmp_dir / "dup_stdin.zst";
    const CmdResult bad_dup_stdin = run_blz(
        blz_exe, tmp_dir, {"-", "-", "-o", dup_stdin_out.string()}, &tiny_cp_p);
    assert(bad_dup_stdin.exit_code != 0 && bad_dup_stdin.stderr_text.find("more than once") != std::string::npos);
    assert(!fs::exists(dup_stdin_out));
}

void test_cli_compress_levels_and_edges(const fs::path&             blz_exe,
                                        const fs::path&             tmp_dir,
                                        const fs::path&             sample_path,
                                        const std::vector<uint8_t>& sample_data) {
    // 1. Default compression: sample.txt -> sample.txt.zst, overwrite protection, -f -q
    {
        const fs::path  expected_out = tmp_dir / "sample.txt.zst";
        const CmdResult r            = run_blz(blz_exe, tmp_dir, {sample_path.string()});
        assert(r.exit_code == 0 && fs::exists(sample_path) && fs::exists(expected_out) && !r.stderr_text.empty());
        const std::vector<uint8_t> compressed = read_bytes(expected_out);
        assert(compressed.size() > 0u && compressed.size() < sample_data.size());
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(compressed, sample_data);
#endif

        const CmdResult no_force = run_blz(blz_exe, tmp_dir, {sample_path.string()});
        assert(no_force.exit_code != 0 && no_force.stderr_text.find("already exists") != std::string::npos);

        const CmdResult with_force = run_blz(blz_exe, tmp_dir, {"-fq", sample_path.string()});
        assert(with_force.exit_code == 0 && with_force.stderr_text.empty());
    }

    // 2. All Zstd levels -8..-15 + verbose output
    for (int lvl = 8; lvl <= 15; ++lvl) {
        const fs::path  out_p = tmp_dir / ("lvl_" + std::to_string(lvl) + ".zst");
        const CmdResult r     = run_blz(blz_exe, tmp_dir,
                                        {"-" + std::to_string(lvl), "-v", "-o", out_p.string(), sample_path.string()});
        assert(r.exit_code == 0 && r.stderr_text.find("MB/s") != std::string::npos);
        assert(r.stderr_text.find("ht3=128 KiB") != std::string::npos);
        const std::vector<uint8_t> compressed = read_bytes(out_p);
        assert(!compressed.empty());
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(compressed, sample_data);
#endif
    }

    // 3. --deflate levels (-8, -11, -15) & custom --blz= overrides + default .deflate suffix
    for (int lvl : {8, 11, 15}) {
        const fs::path  out_p = tmp_dir / ("def_" + std::to_string(lvl) + ".deflate");
        const CmdResult r     = run_blz(blz_exe, tmp_dir,
                                        {"--deflate", "-v", "-" + std::to_string(lvl), "-o", out_p.string(),
                                         sample_path.string()});
        assert(r.exit_code == 0 && r.stderr_text.find("ht3=64 KiB") != std::string::npos);
        const std::vector<uint8_t> compressed = read_bytes(out_p);
        assert(!compressed.empty());
#ifdef BULATLZ_HAS_ZLIB
        verify_deflate_raw(compressed, sample_data);
#endif
    }
    {
        const fs::path d_in  = tmp_dir / "def_auto.bin";
        const fs::path d_out = tmp_dir / "def_auto.bin.deflate";
        write_bytes(d_in, make_text_like(40000u, 77u));
        const CmdResult r = run_blz(blz_exe, tmp_dir,
                                    {"--format=deflate", "-v", "--blz=d=32k,h=256k,w=16,b=65536", d_in.string()});
        assert(r.exit_code == 0 && fs::exists(d_out) && r.stderr_text.find("ht3=64 KiB") != std::string::npos);
#ifdef BULATLZ_HAS_ZLIB
        verify_deflate_raw(read_bytes(d_out), read_bytes(d_in));
#endif

        const fs::path  d_ht3_out = tmp_dir / "def_ht3_128k.deflate";
        const CmdResult r_dht3    = run_blz(
            blz_exe, tmp_dir, {"--deflate", "-8", "-v", "--blz=ht3=128k", "-o", d_ht3_out.string(), d_in.string()});
        assert(r_dht3.exit_code == 0 && r_dht3.stderr_text.find("ht3=128 KiB") != std::string::npos);
#ifdef BULATLZ_HAS_ZLIB
        verify_deflate_raw(read_bytes(d_ht3_out), read_bytes(d_in));
#endif

        const fs::path  d_n4_out = tmp_dir / "def_n4.deflate";
        const CmdResult r_dn4    = run_blz(
            blz_exe, tmp_dir, {"--deflate", "-8", "-v", "--blz=mml=4", "-o", d_n4_out.string(), d_in.string()});
        assert(r_dn4.exit_code == 0 && r_dn4.stderr_text.find("ht3=") == std::string::npos);
#ifdef BULATLZ_HAS_ZLIB
        verify_deflate_raw(read_bytes(d_n4_out), read_bytes(d_in));
#endif
    }

    // 4. Advanced --zstd= overrides, --no-check / -C checksum toggle, and wlog parity with frame header
    {
        const fs::path  out_p = tmp_dir / "custom_zstd.zst";
        const CmdResult r     = run_blz(
            blz_exe, tmp_dir,
            {"-v", "--zstd=wlog=18,hlog=19,slog=4,mml=4,M=64,K=4,b=64k", "-o", out_p.string(), sample_path.string()});
        assert(r.exit_code == 0 && r.stderr_text.find("ht3=") == std::string::npos);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(read_bytes(out_p), sample_data);
#endif

        const fs::path  ht3_out = tmp_dir / "custom_ht3.zst";
        const CmdResult r_ht3   = run_blz(
            blz_exe, tmp_dir, {"-8", "-v", "--zstd=ht3=256k,parserK=2", "-o", ht3_out.string(), sample_path.string()});
        assert(r_ht3.exit_code == 0 && r_ht3.stderr_text.find("ht3=256 KiB") != std::string::npos);
        const fs::path  ht3_k3_out = tmp_dir / "custom_ht3_k3.zst";
        assert(run_blz(blz_exe, tmp_dir, {"-8", "--zstd=ht3=256k,parserK=3", "-o", ht3_k3_out.string(), sample_path.string()}).exit_code == 0);
        assert(read_bytes(ht3_out) == read_bytes(ht3_k3_out));
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(read_bytes(ht3_out), sample_data);
#endif

        const fs::path  n5_out = tmp_dir / "custom_n5_ht3.zst";
        const CmdResult r_n5   = run_blz(
            blz_exe, tmp_dir, {"-8", "-v", "--zstd=mml=5,ht3=256k", "-o", n5_out.string(), sample_path.string()});
        assert(r_n5.exit_code == 0 && r_n5.stderr_text.find("ht3=") == std::string::npos);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(read_bytes(n5_out), sample_data);
#endif

        const fs::path  ref8_out = tmp_dir / "lvl_8.zst";
        const fs::path  nc_out   = tmp_dir / "nocheck.zst";
        const fs::path  ck_out   = tmp_dir / "check.zst";
        const CmdResult r_nc     = run_blz(
            blz_exe, tmp_dir, {"--no-check", "-8", "-o", nc_out.string(), sample_path.string()});
        assert(r_nc.exit_code == 0);
        const CmdResult r_ck = run_blz(
            blz_exe, tmp_dir, {"--no-check", "-C", "-8", "-o", ck_out.string(), sample_path.string()});
        assert(r_ck.exit_code == 0);

        const std::vector<uint8_t> ref8_bytes = read_bytes(ref8_out);
        const std::vector<uint8_t> nc_bytes   = read_bytes(nc_out);
        const std::vector<uint8_t> ck_bytes   = read_bytes(ck_out);
        assert(ck_bytes == ref8_bytes);
        assert(ref8_bytes.size() == nc_bytes.size() + 4u);
        assert(((ref8_bytes[4] >> 2) & 1u) == 1u);
        assert(((nc_bytes[4] >> 2) & 1u) == 0u);
        assert(std::memcmp(ref8_bytes.data() + 5u, nc_bytes.data() + 5u, nc_bytes.size() - 5u) == 0);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(nc_bytes, sample_data);
        std::vector<uint8_t> corrupt = ref8_bytes;
        corrupt.back() ^= 0x01u;
        std::vector<uint8_t> dec_buf(sample_data.size() + 64u);
        assert(ZSTD_isError(ZSTD_decompress(dec_buf.data(), dec_buf.size(), corrupt.data(), corrupt.size())));
#endif

        const CmdResult cp_hdr = run_blz(
            blz_exe, tmp_dir, {"--show-default-cparams", "--zstd=d=4k,b=128k", sample_path.string()});
        assert(cp_hdr.exit_code == 0 && cp_hdr.stdout_text().find("wlog=17)") != std::string::npos);

        const fs::path  wlog_out = tmp_dir / "wlog_d4k_b128k.zst";
        const CmdResult r_wlog   = run_blz(
            blz_exe, tmp_dir, {"--zstd=d=4k,b=128k", "-8", "-o", wlog_out.string(), sample_path.string()});
        assert(r_wlog.exit_code == 0);
        const std::vector<uint8_t> wlog_frame = read_bytes(wlog_out);
        assert(wlog_frame.size() >= 6u);
        assert(((wlog_frame[4] >> 5) & 1u) == 0u);
        assert((10u + static_cast<uint32_t>(wlog_frame[5] >> 3)) == 17u);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(wlog_frame, sample_data);
#endif
    }

    // 5. Edge inputs: empty, tiny (1/31/32/64 B), repetitive ('A'*4096), incompressible random
    {
        const std::vector<std::pair<std::string, std::vector<uint8_t>>> edges = {
            {"empty",   {}},
            {"one",     {'X'}},
            {"len31",   make_text_like(31u, 11u)},
            {"len32",   make_text_like(32u, 12u)},
            {"len64",   make_text_like(64u, 13u)},
            {"rep4k",   std::vector<uint8_t>(4096u, static_cast<uint8_t>('A'))},
            {"rand40k", make_random(40000u, 99u)},
        };
        for (const auto& kv : edges) {
            const fs::path in_p  = tmp_dir / ("edge_" + kv.first + ".bin");
            const fs::path zst_p = tmp_dir / ("edge_" + kv.first + ".zst");
            const fs::path def_p = tmp_dir / ("edge_" + kv.first + ".deflate");
            write_bytes(in_p, kv.second);

            const CmdResult rz = run_blz(
                blz_exe, tmp_dir,
                kv.first == "len64"
                    ? std::vector<std::string>{"-v", "-o", zst_p.string(), in_p.string()}
                    : std::vector<std::string>{"-o", zst_p.string(), in_p.string()});
            assert(rz.exit_code == 0);
            if (kv.first == "len64") {
                assert(rz.stderr_text.find("ht3=8 KiB") != std::string::npos);
            }
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
            verify_zstd_single_frame(read_bytes(zst_p), kv.second);
#endif

            const CmdResult rd = run_blz(
                blz_exe, tmp_dir,
                kv.first == "len64"
                    ? std::vector<std::string>{"--deflate", "-v", "-o", def_p.string(), in_p.string()}
                    : std::vector<std::string>{"--deflate", "-o", def_p.string(), in_p.string()});
            assert(rd.exit_code == 0);
            if (kv.first == "len64") {
                assert(rd.stderr_text.find("ht3=8 KiB") != std::string::npos);
            }
#ifdef BULATLZ_HAS_ZLIB
            verify_deflate_raw(read_bytes(def_p), kv.second);
#endif
        }
    }

    // 6. stdin -> stdout and -c stdout streaming
    {
        const CmdResult r_pipe = run_blz(blz_exe, tmp_dir, {"-10"}, &sample_path);
        assert(r_pipe.exit_code == 0 && r_pipe.stderr_text.empty());
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(r_pipe.stdout_bytes, sample_data);
#endif

        const CmdResult r_c = run_blz(blz_exe, tmp_dir, {"-c", "-9", sample_path.string()});
        assert(r_c.exit_code == 0 && r_c.stderr_text.empty());
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(r_c.stdout_bytes, sample_data);
#endif
    }
}

void test_cli_multifile_metadata_and_skip(const fs::path& blz_exe, const fs::path& tmp_dir) {
    const fs::path             f1_p = tmp_dir / "part1.bin";
    const fs::path             f2_p = tmp_dir / "part2.bin";
    const std::vector<uint8_t> d1   = make_text_like(25000u, 301u);
    const std::vector<uint8_t> d2   = make_text_like(35000u, 302u);
    write_bytes(f1_p, d1);
    write_bytes(f2_p, d2);

    // Individual .zst files
    const CmdResult rm = run_blz(blz_exe, tmp_dir, {"-8", f1_p.string(), f2_p.string()});
    assert(rm.exit_code == 0 && fs::exists(tmp_dir / "part1.bin.zst") && fs::exists(tmp_dir / "part2.bin.zst"));
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
    verify_zstd_single_frame(read_bytes(tmp_dir / "part1.bin.zst"), d1);
    verify_zstd_single_frame(read_bytes(tmp_dir / "part2.bin.zst"), d2);
#endif

    // Concatenated .zst via -o
    const fs::path  comb_p = tmp_dir / "combined.zst";
    const CmdResult rc     = run_blz(blz_exe, tmp_dir, {"-8", "-o", comb_p.string(), f1_p.string(), f2_p.string()});
    assert(rc.exit_code == 0);
    std::vector<uint8_t> combined_expected = d1;
    combined_expected.insert(combined_expected.end(), d2.begin(), d2.end());
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
    verify_zstd_concatenated(read_bytes(comb_p), combined_expected);
#endif

    // Concatenated raw DEFLATE via -o and -c (Z_FULL_FLUSH between files: -T1, -T4 overlapping, empty files, stdin)
    {
        const fs::path  comb_def_p = tmp_dir / "combined.deflate";
        const CmdResult rd_o       = run_blz(blz_exe, tmp_dir,
                                             {"--deflate", "-8", "-o", comb_def_p.string(),
                                              f1_p.string(), f2_p.string()});
        assert(rd_o.exit_code == 0);
        const std::vector<uint8_t> def_o_bytes = read_bytes(comb_def_p);

        const CmdResult rd_c = run_blz(blz_exe, tmp_dir,
                                       {"--deflate", "-8", "-c", f1_p.string(), f2_p.string()});
        assert(rd_c.exit_code == 0 && rd_c.stdout_bytes == def_o_bytes);

        const fs::path  comb_def_mt = tmp_dir / "combined_mt.deflate";
        const CmdResult rd_mt       = run_blz(blz_exe, tmp_dir,
                                              {"--deflate", "-8", "-T4", "--jobsize=16k",
                                               "-o", comb_def_mt.string(), f1_p.string(), f2_p.string()});
        assert(rd_mt.exit_code == 0);

        const fs::path empty_p = tmp_dir / "def_empty.bin";
        write_bytes(empty_p, {});
        const fs::path comb_ef = tmp_dir / "comb_ef.deflate";
        const fs::path comb_fe = tmp_dir / "comb_fe.deflate";
        const fs::path comb_ee = tmp_dir / "comb_ee.deflate";
        const fs::path comb_st = tmp_dir / "comb_stdin.deflate";
        assert(run_blz(blz_exe, tmp_dir,
                       {"--deflate", "-8", "-o", comb_ef.string(), empty_p.string(), f1_p.string()})
                   .exit_code == 0);
        assert(run_blz(blz_exe, tmp_dir,
                       {"--deflate", "-8", "-o", comb_fe.string(), f1_p.string(), empty_p.string()})
                   .exit_code == 0);
        assert(run_blz(blz_exe, tmp_dir,
                       {"--deflate", "-8", "-o", comb_ee.string(), empty_p.string(), empty_p.string()})
                   .exit_code == 0);
        assert(run_blz(blz_exe, tmp_dir,
                       {"--deflate", "-8", "-o", comb_st.string(), f1_p.string(), "-", f2_p.string()},
                       &f1_p)
                   .exit_code == 0);
#ifdef BULATLZ_HAS_ZLIB
        verify_deflate_raw(def_o_bytes, combined_expected);
        verify_deflate_raw(read_bytes(comb_def_mt), combined_expected);
        verify_deflate_raw(read_bytes(comb_ef), d1);
        verify_deflate_raw(read_bytes(comb_fe), d1);
        verify_deflate_raw(read_bytes(comb_ee), {});
        std::vector<uint8_t> triple = d1;
        triple.insert(triple.end(), d1.begin(), d1.end());
        triple.insert(triple.end(), d2.begin(), d2.end());
        verify_deflate_raw(read_bytes(comb_st), triple);
#endif
    }

    // Multi-file -o upfront validation preserves preexisting -f target and inputs on error
    const fs::path  partial_out = tmp_dir / "partial_multi.zst";
    const fs::path  missing_in  = tmp_dir / "does_not_exist.bin";
    const CmdResult r_partial   = run_blz(
        blz_exe, tmp_dir, {"-8", "--rm", "-o", partial_out.string(), f1_p.string(), missing_in.string()});
    assert(r_partial.exit_code != 0 && !fs::exists(partial_out) && fs::exists(f1_p));

    const fs::path             keep_out = tmp_dir / "preexisting.zst";
    const std::vector<uint8_t> sentinel = {'K', 'E', 'E', 'P'};
    write_bytes(keep_out, sentinel);

    const CmdResult r_keep = run_blz(blz_exe, tmp_dir, {"-8", "-f", "-o", keep_out.string(), missing_in.string()});
    assert(r_keep.exit_code != 0 && read_bytes(keep_out) == sentinel);

    const CmdResult r_keep_multi = run_blz(
        blz_exe, tmp_dir, {"-8", "-f", "--rm", "-o", keep_out.string(), f1_p.string(), missing_in.string()});
    assert(r_keep_multi.exit_code != 0 && fs::exists(keep_out) && read_bytes(keep_out) == sentinel && fs::exists(f1_p));

    const CmdResult r_keep_dir = run_blz(
        blz_exe, tmp_dir, {"-8", "-f", "-o", keep_out.string(), f1_p.string(), tmp_dir.string()});
    assert(r_keep_dir.exit_code != 0 && fs::exists(keep_out) && read_bytes(keep_out) == sentinel);

    // Output metadata preservation: mtime (Windows + POSIX) and permissions (POSIX)
    {
        const fs::path             meta_src    = tmp_dir / "meta_src.bin";
        const fs::path             meta_def    = tmp_dir / "meta_src.bin.zst";
        const fs::path             meta_single = tmp_dir / "meta_single.zst";
        const fs::path             meta_multi  = tmp_dir / "meta_multi.zst";
        const fs::path             meta_stdin  = tmp_dir / "meta_stdin.zst";
        const std::vector<uint8_t> meta_data   = make_text_like(16384u, 7070u);
        write_bytes(meta_src, meta_data);

#ifdef _WIN32
        SYSTEMTIME st_past{};
        st_past.wYear   = 2020;
        st_past.wMonth  = 1;
        st_past.wDay    = 2;
        st_past.wHour   = 3;
        st_past.wMinute = 4;
        st_past.wSecond = 5;
        FILETIME ft_past{};
        assert(SystemTimeToFileTime(&st_past, &ft_past) != 0);
        {
            std::wstring wsrc;
            assert(blz::cli::utf8_to_wide(meta_src.string(), wsrc));
            HANDLE h = CreateFileW(wsrc.c_str(), FILE_WRITE_ATTRIBUTES,
                                   FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                   OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            assert(h != INVALID_HANDLE_VALUE);
            assert(SetFileTime(h, nullptr, nullptr, &ft_past) != 0);
            CloseHandle(h);
        }
        auto get_win_mtime = [](const fs::path& p) -> FILETIME {
            std::wstring wp;
            assert(blz::cli::utf8_to_wide(p.string(), wp));
            WIN32_FILE_ATTRIBUTE_DATA fad{};
            assert(GetFileAttributesExW(wp.c_str(), GetFileExInfoStandard, &fad) != 0);
            return fad.ftLastWriteTime;
        };
        auto ft_eq = [](const FILETIME& a, const FILETIME& b) noexcept -> bool {
            return a.dwHighDateTime == b.dwHighDateTime && a.dwLowDateTime == b.dwLowDateTime;
        };
#elif defined(__unix__) || defined(__APPLE__)
        constexpr time_t kPastSec = static_cast<time_t>(1577934245); // 2020-01-02 03:04:05 UTC
        struct timespec  ts_past[2];
        ts_past[0].tv_sec  = kPastSec;
        ts_past[0].tv_nsec = 0;
        ts_past[1].tv_sec  = kPastSec;
        ts_past[1].tv_nsec = 0;
        assert(::utimensat(AT_FDCWD, meta_src.c_str(), ts_past, 0) == 0);
        assert(::chmod(meta_src.c_str(), 0600) == 0);
#endif

        assert(run_blz(blz_exe, tmp_dir, {"-8", meta_src.string()}).exit_code == 0);
        assert(run_blz(blz_exe, tmp_dir, {"-8", "-o", meta_single.string(), meta_src.string()}).exit_code == 0);
        assert(run_blz(blz_exe, tmp_dir,
                       {"-8", "-o", meta_multi.string(), meta_src.string(), f1_p.string()}).exit_code == 0);
        assert(run_blz(blz_exe, tmp_dir, {"-8", "-o", meta_stdin.string()}, &meta_src).exit_code == 0);

#ifdef _WIN32
        assert(ft_eq(get_win_mtime(meta_def), ft_past));
        assert(ft_eq(get_win_mtime(meta_single), ft_past));
        assert(!ft_eq(get_win_mtime(meta_multi), ft_past));
        assert(!ft_eq(get_win_mtime(meta_stdin), ft_past));
#elif defined(__unix__) || defined(__APPLE__)
        struct stat st_def{}, st_sng{}, st_mul{}, st_std{};
        assert(::stat(meta_def.c_str(), &st_def) == 0);
        assert(::stat(meta_single.c_str(), &st_sng) == 0);
        assert(::stat(meta_multi.c_str(), &st_mul) == 0);
        assert(::stat(meta_stdin.c_str(), &st_std) == 0);
        assert(st_def.st_mtime == kPastSec && (st_def.st_mode & 0777) == 0600);
        assert(st_sng.st_mtime == kPastSec && (st_sng.st_mode & 0777) == 0600);
        assert(st_mul.st_mtime != kPastSec);
        assert(st_std.st_mtime != kPastSec);

        // Read-only (0400) source file preserves 0400 on output (fchmod runs before close)
        const fs::path meta_ro     = tmp_dir / "meta_ro.bin";
        const fs::path meta_ro_out = tmp_dir / "meta_ro.bin.zst";
        write_bytes(meta_ro, meta_data);
        assert(::utimensat(AT_FDCWD, meta_ro.c_str(), ts_past, 0) == 0);
        assert(::chmod(meta_ro.c_str(), 0400) == 0);
        assert(run_blz(blz_exe, tmp_dir, {"-8", meta_ro.string()}).exit_code == 0);
        struct stat st_ro{};
        assert(::stat(meta_ro_out.c_str(), &st_ro) == 0);
        assert(st_ro.st_mtime == kPastSec && (st_ro.st_mode & 0777) == 0400);
        (void)::chmod(meta_ro.c_str(), 0600);
        (void)::chmod(meta_ro_out.c_str(), 0600);
#endif
    }

    // Already-compressed suffix (.zst / .deflate) skipping unless -f / -o / -c
    {
        const fs::path zst_in     = tmp_dir / "part1.bin.zst";
        const fs::path zst_double = tmp_dir / "part1.bin.zst.zst";
        assert(fs::exists(zst_in));

        const CmdResult r_skip = run_blz(blz_exe, tmp_dir, {"-8", "--rm", zst_in.string()});
        assert(r_skip.exit_code == 0 && r_skip.stderr_text.find("warning") != std::string::npos);
        assert(r_skip.stderr_text.find(".zst") != std::string::npos);
        assert(fs::exists(zst_in) && !fs::exists(zst_double));

        const CmdResult r_skip_q = run_blz(blz_exe, tmp_dir, {"-8", "-q", zst_in.string()});
        assert(r_skip_q.exit_code == 0 && r_skip_q.stderr_text.empty() && !fs::exists(zst_double));

        const fs::path fresh_in  = tmp_dir / "fresh_glob.bin";
        const fs::path fresh_out = tmp_dir / "fresh_glob.bin.zst";
        write_bytes(fresh_in, make_text_like(8192u, 444u));
        const CmdResult r_glob = run_blz(blz_exe, tmp_dir, {"-8", fresh_in.string(), zst_in.string()});
        assert(r_glob.exit_code == 0 && fs::exists(fresh_out) && !fs::exists(zst_double));
        assert(r_glob.stderr_text.find("warning") != std::string::npos);

        const fs::path  expl_out = tmp_dir / "explicit_from_zst.zst";
        const CmdResult r_expl   = run_blz(blz_exe, tmp_dir, {"-8", "-o", expl_out.string(), zst_in.string()});
        assert(r_expl.exit_code == 0 && fs::exists(expl_out));

        const CmdResult r_std = run_blz(blz_exe, tmp_dir, {"-8", "-c", zst_in.string()});
        assert(r_std.exit_code == 0 && !r_std.stdout_bytes.empty());

        const CmdResult r_force = run_blz(blz_exe, tmp_dir, {"-8", "-f", zst_in.string()});
        assert(r_force.exit_code == 0 && fs::exists(zst_double));
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(read_bytes(zst_double), read_bytes(zst_in));
#endif

        const fs::path def_in     = tmp_dir / "def_auto.bin.deflate";
        const fs::path def_double = tmp_dir / "def_auto.bin.deflate.deflate";
        assert(fs::exists(def_in));
        const CmdResult r_dskip = run_blz(blz_exe, tmp_dir, {"--deflate", "-8", def_in.string()});
        assert(r_dskip.exit_code == 0 && r_dskip.stderr_text.find(".deflate") != std::string::npos);
        assert(!fs::exists(def_double));

        const CmdResult r_dforce = run_blz(blz_exe, tmp_dir, {"--deflate", "-8", "-f", def_in.string()});
        assert(r_dforce.exit_code == 0 && fs::exists(def_double));

        const CmdResult r_miss_zst = run_blz(blz_exe, tmp_dir, {"-8", (tmp_dir / "nonexistent.zst").string()});
        assert(r_miss_zst.exit_code != 0);
    }
}

void test_cli_safety_rm_null_and_posix(const fs::path&             blz_exe,
                                       const fs::path&             tmp_dir,
                                       const fs::path&             sample_path,
                                       const std::vector<uint8_t>& sample_data) {
    // Same-file overwrite protection
    const CmdResult same = run_blz(blz_exe, tmp_dir, {"-f", "-o", sample_path.string(), sample_path.string()});
    assert(same.exit_code != 0 && read_bytes(sample_path) == sample_data);

    // --rm with -c vs -o (zstd semantics: -c ignores --rm, -c -o keeps --rm) and file output
    const fs::path             rm_in  = tmp_dir / "to_remove.bin";
    const fs::path             rm_out = tmp_dir / "to_remove.bin.zst";
    const std::vector<uint8_t> rm_dat = make_text_like(12000u, 555u);
    write_bytes(rm_in, rm_dat);

    {
        const CmdResult r1 = run_blz(blz_exe, tmp_dir, {"-8", "--rm", "-c", rm_in.string()});
        assert(r1.exit_code == 0 && fs::exists(rm_in) && !r1.stdout_bytes.empty());

        const CmdResult r2 = run_blz(blz_exe, tmp_dir, {"-8", "-c", "--rm", rm_in.string()});
        assert(r2.exit_code == 0 && fs::exists(rm_in) && !r2.stdout_bytes.empty());

        const fs::path  rm_unused_o = tmp_dir / "rm_o_then_c_unused.zst";
        const CmdResult r3          = run_blz(
            blz_exe, tmp_dir, {"-8", "--rm", "-o", rm_unused_o.string(), "-c", rm_in.string()});
        assert(r3.exit_code == 0 && fs::exists(rm_in) && !fs::exists(rm_unused_o) && !r3.stdout_bytes.empty());

        const fs::path  rm_co_in  = tmp_dir / "rm_c_then_o.bin";
        const fs::path  rm_co_out = tmp_dir / "rm_c_then_o.zst";
        write_bytes(rm_co_in, rm_dat);
        const CmdResult r4 = run_blz(
            blz_exe, tmp_dir, {"-8", "--rm", "-c", "-o", rm_co_out.string(), rm_co_in.string()});
        assert(r4.exit_code == 0 && !fs::exists(rm_co_in) && fs::exists(rm_co_out));
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(read_bytes(rm_co_out), rm_dat);
#endif
    }
    assert(run_blz(blz_exe, tmp_dir, {"--rm", rm_in.string()}).exit_code == 0
           && !fs::exists(rm_in) && fs::exists(rm_out));
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
    verify_zstd_single_frame(read_bytes(rm_out), rm_dat);
#endif

    // --rm safety: disabled with warning (-q suppresses) for -o <null_sink>, multi-input -o, and duplicate inputs
    {
#ifdef _WIN32
        const char* const rm_null_sink = "NUL";
#else
        const char* const rm_null_sink = "/dev/null";
#endif
        const fs::path rm_a   = tmp_dir / "rm_safe_a.bin";
        const fs::path rm_b   = tmp_dir / "rm_safe_b.bin";
        const fs::path rm_all = tmp_dir / "rm_safe_all.zst";
        const fs::path rm_dup = tmp_dir / "rm_safe_dup.zst";
        write_bytes(rm_a, rm_dat);
        write_bytes(rm_b, rm_dat);

        const CmdResult r_null_rm = run_blz(
            blz_exe, tmp_dir, {"-8", "--rm", "-o", rm_null_sink, rm_a.string()});
        assert(r_null_rm.exit_code == 0 && fs::exists(rm_a));
        assert(r_null_rm.stderr_text.find("warning") != std::string::npos
               && r_null_rm.stderr_text.find("null device") != std::string::npos);

        const CmdResult r_null_rm_q = run_blz(
            blz_exe, tmp_dir, {"-8", "-q", "--rm", "-o", rm_null_sink, rm_a.string()});
        assert(r_null_rm_q.exit_code == 0 && fs::exists(rm_a) && r_null_rm_q.stderr_text.empty());

        const CmdResult r_multi_rm = run_blz(
            blz_exe, tmp_dir, {"-8", "--rm", "-o", rm_all.string(), rm_a.string(), rm_b.string()});
        assert(r_multi_rm.exit_code == 0 && fs::exists(rm_a) && fs::exists(rm_b) && fs::exists(rm_all));
        assert(r_multi_rm.stderr_text.find("warning") != std::string::npos
               && r_multi_rm.stderr_text.find("will not be removed") != std::string::npos);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        std::vector<uint8_t> two_rm = rm_dat;
        two_rm.insert(two_rm.end(), rm_dat.begin(), rm_dat.end());
        verify_zstd_concatenated(read_bytes(rm_all), two_rm);
#endif

        const CmdResult r_multi_rm_q = run_blz(
            blz_exe, tmp_dir, {"-8", "-f", "-q", "--rm", "-o", rm_all.string(), rm_a.string(), rm_b.string()});
        assert(r_multi_rm_q.exit_code == 0 && fs::exists(rm_a) && fs::exists(rm_b) && r_multi_rm_q.stderr_text.empty());

        const CmdResult r_dup_rm = run_blz(
            blz_exe, tmp_dir, {"-8", "--rm", "-o", rm_dup.string(), rm_a.string(), rm_a.string()});
        assert(r_dup_rm.exit_code == 0 && fs::exists(rm_a) && fs::exists(rm_dup));
        assert(r_dup_rm.stderr_text.find("No such file") == std::string::npos);
    }

    // --rm OS removal failure on regular file exits 1, reports error (not suppressed by -q, suppressed by -qq)
    {
#ifdef _WIN32
        const fs::path ro_in  = tmp_dir / "rm_readonly.bin";
        const fs::path ro_out = tmp_dir / "rm_readonly.bin.zst";
        write_bytes(ro_in, rm_dat);
        assert(SetFileAttributesW(ro_in.c_str(), FILE_ATTRIBUTE_READONLY) != 0);

        const CmdResult r_fail = run_blz(blz_exe, tmp_dir, {"-8", "--rm", ro_in.string()});
        assert(r_fail.exit_code == 1 && fs::exists(ro_in) && fs::exists(ro_out));
        assert(r_fail.stderr_text.find("failed to remove source file") != std::string::npos);

        const CmdResult r_fail_q = run_blz(blz_exe, tmp_dir, {"-8", "-f", "-q", "--rm", ro_in.string()});
        assert(r_fail_q.exit_code == 1 && fs::exists(ro_in));
        assert(r_fail_q.stderr_text.find("failed to remove source file") != std::string::npos);

        const CmdResult r_fail_qq = run_blz(blz_exe, tmp_dir, {"-8", "-f", "-qq", "--rm", ro_in.string()});
        assert(r_fail_qq.exit_code == 1 && fs::exists(ro_in) && r_fail_qq.stderr_text.empty());

        (void)SetFileAttributesW(ro_in.c_str(), FILE_ATTRIBUTE_NORMAL);
#elif defined(__unix__) || defined(__APPLE__)
        if (::geteuid() != 0) {
            const fs::path ro_dir = tmp_dir / "rm_ro_dir";
            const fs::path ro_in  = ro_dir / "locked.bin";
            const fs::path ro_out = tmp_dir / "rm_ro_out.zst";
            fs::create_directories(ro_dir);
            write_bytes(ro_in, rm_dat);
            assert(::chmod(ro_dir.c_str(), 0500) == 0);

            const CmdResult r_fail = run_blz(
                blz_exe, tmp_dir, {"-8", "--rm", "-o", ro_out.string(), ro_in.string()});
            assert(r_fail.exit_code == 1 && fs::exists(ro_in) && fs::exists(ro_out));
            assert(r_fail.stderr_text.find("failed to remove source file") != std::string::npos);

            const CmdResult r_fail_q = run_blz(
                blz_exe, tmp_dir, {"-8", "-f", "-q", "--rm", "-o", ro_out.string(), ro_in.string()});
            assert(r_fail_q.exit_code == 1 && fs::exists(ro_in));
            assert(r_fail_q.stderr_text.find("failed to remove source file") != std::string::npos);

            const CmdResult r_fail_qq = run_blz(
                blz_exe, tmp_dir, {"-8", "-f", "-qq", "--rm", "-o", ro_out.string(), ro_in.string()});
            assert(r_fail_qq.exit_code == 1 && fs::exists(ro_in) && r_fail_qq.stderr_text.empty());

            (void)::chmod(ro_dir.c_str(), 0700);
        }
#endif
    }

    // Multi-file deferred same-file check via alternate relative spelling (./...)
    {
        const fs::path defer_out = tmp_dir / "deferred_same.zst";
        const fs::path prev      = fs::current_path();
        fs::current_path(tmp_dir);
        const CmdResult rdef = run_blz(
            blz_exe, tmp_dir,
            {"-8", "-o", "deferred_same.zst", sample_path.filename().string(), "./deferred_same.zst"});
        fs::current_path(prev);
        assert(rdef.exit_code != 0 && fs::exists(sample_path) && !fs::exists(defer_out));
    }

    // Filename starting with '-' after '--'
    {
        const fs::path             dash_in  = tmp_dir / "-dashfile.bin";
        const fs::path             dash_out = tmp_dir / "dash_out.zst";
        const std::vector<uint8_t> dash_dat = make_text_like(4096u, 808u);
        write_bytes(dash_in, dash_dat);
        const fs::path prev_cwd = fs::current_path();
        fs::current_path(tmp_dir);
        const CmdResult rdash = run_blz(blz_exe, tmp_dir, {"-o", dash_out.string(), "--", "-dashfile.bin"});
        fs::current_path(prev_cwd);
        assert(rdash.exit_code == 0);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(read_bytes(dash_out), dash_dat);
#endif
    }

    // Writing to the platform null sink works without -f
#ifdef _WIN32
    const char* const null_sink = "NUL";
#else
    const char* const null_sink = "/dev/null";
#endif
    assert(run_blz(blz_exe, tmp_dir, {"-8", "-o", null_sink, sample_path.string()}).exit_code == 0);
    assert(run_blz(blz_exe, tmp_dir,
                   {"-8", "-o", null_sink, (tmp_dir / "part1.bin").string(), (tmp_dir / "part2.bin").string()})
               .exit_code == 0);
    assert(run_blz(blz_exe, tmp_dir, {"--deflate", "-8", "-o", null_sink, sample_path.string()}).exit_code == 0);
    assert(run_blz(blz_exe, tmp_dir, {"-8", "-o", null_sink}, &sample_path).exit_code == 0);
#ifdef _WIN32
    assert(run_blz(blz_exe, tmp_dir, {"-8", "-o", "nul", sample_path.string()}).exit_code == 0);
    assert(run_blz(blz_exe, tmp_dir, {"-8", "-o", "\\\\.\\NUL", sample_path.string()}).exit_code == 0);

    // Windows NTFS junction (no Admin required): output junction->dir refused and dangling junction pre-validated
    {
        const fs::path j_tgt    = tmp_dir / "e2e_junc_tgt";
        const fs::path j_marker = j_tgt / "keep.txt";
        const fs::path j_lnk    = tmp_dir / "e2e_junc_lnk";
        fs::create_directories(j_tgt);
        write_bytes(j_marker, {'S', 'A', 'F', 'E'});
        const std::wstring mk_cmd = L"cmd.exe /c mklink /J \"" + j_lnk.wstring()
                                  + L"\" \"" + j_tgt.wstring() + L"\" >NUL 2>&1";
        if (_wsystem(mk_cmd.c_str()) == 0) {
            const CmdResult r_j_nf = run_blz(blz_exe, tmp_dir, {"-8", "-o", j_lnk.string(), sample_path.string()});
            assert(r_j_nf.exit_code != 0 && r_j_nf.stderr_text.find("is a directory") != std::string::npos);
            const CmdResult r_j_f = run_blz(blz_exe, tmp_dir, {"-8", "-f", "-o", j_lnk.string(), sample_path.string()});
            assert(r_j_f.exit_code != 0 && r_j_f.stderr_text.find("is a directory") != std::string::npos);
            assert(blz::cli::path_is_symlink(j_lnk.string()) && fs::exists(j_marker));

            // Turn junction dangling and verify multi-file -f pre-validation leaves existing output untouched
            fs::remove(j_marker);
            fs::remove(j_tgt);
            const fs::path             pre_out = tmp_dir / "win_dangle_preexist.zst";
            const std::vector<uint8_t> sent{'K', 'E', 'E', 'P'};
            write_bytes(pre_out, sent);
            const CmdResult r_dj = run_blz(
                blz_exe, tmp_dir, {"-8", "-f", "-o", pre_out.string(), sample_path.string(), j_lnk.string()});
            assert(r_dj.exit_code != 0 && read_bytes(pre_out) == sent);
            (void)RemoveDirectoryW(j_lnk.c_str());
        }
    }

    // Windows NTFS symlink safety (runs when Developer Mode or Admin privileges allow symlinks)
    {
        const fs::path             victim_path = tmp_dir / "win_e2e_sym_victim.bin";
        const std::vector<uint8_t> victim_data = {'V', 'I', 'C', 'T', 'I', 'M', '!'};
        write_bytes(victim_path, victim_data);

        const fs::path out_live_link = tmp_dir / "win_e2e_out_live.zst";
        const fs::path out_dead_tgt  = tmp_dir / "win_e2e_out_dead_target.zst";
        const fs::path out_dead_link = tmp_dir / "win_e2e_out_dead.zst";
        const DWORD    sym_flags     = 0x2u; // SYMBOLIC_LINK_FLAG_ALLOW_UNPRIVILEGED_CREATE
        if (CreateSymbolicLinkW(out_live_link.c_str(), victim_path.c_str(), sym_flags) != 0) {
            assert(CreateSymbolicLinkW(out_dead_link.c_str(), out_dead_tgt.c_str(), sym_flags) != 0);

            const CmdResult r_live_nf = run_blz(
                blz_exe, tmp_dir, {"-8", "-o", out_live_link.string(), sample_path.string()});
            assert(r_live_nf.exit_code != 0 && r_live_nf.stderr_text.find("already exists") != std::string::npos);
            assert(blz::cli::path_is_symlink(out_live_link.string()) && read_bytes(victim_path) == victim_data);

            const CmdResult r_dead_nf = run_blz(
                blz_exe, tmp_dir, {"-8", "-o", out_dead_link.string(), sample_path.string()});
            assert(r_dead_nf.exit_code != 0 && r_dead_nf.stderr_text.find("already exists") != std::string::npos);
            assert(blz::cli::path_is_symlink(out_dead_link.string()) && !fs::exists(out_dead_tgt));

            const CmdResult r_live_f = run_blz(
                blz_exe, tmp_dir, {"-8", "-f", "-o", out_live_link.string(), sample_path.string()});
            assert(r_live_f.exit_code == 0);
            assert(!blz::cli::path_is_symlink(out_live_link.string()));
            assert(read_bytes(victim_path) == victim_data);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
            verify_zstd_single_frame(read_bytes(out_live_link), sample_data);
#endif

            const CmdResult r_dead_f = run_blz(
                blz_exe, tmp_dir, {"-8", "-f", "-o", out_dead_link.string(), sample_path.string()});
            assert(r_dead_f.exit_code == 0);
            assert(!blz::cli::path_is_symlink(out_dead_link.string()) && !fs::exists(out_dead_tgt));
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
            verify_zstd_single_frame(read_bytes(out_dead_link), sample_data);
#endif

            const fs::path in_link     = tmp_dir / "win_e2e_in_link.txt";
            const fs::path in_link_out = tmp_dir / "win_e2e_in_link.txt.zst";
            assert(CreateSymbolicLinkW(in_link.c_str(), sample_path.c_str(), sym_flags) != 0);

            const CmdResult r_in_nf = run_blz(blz_exe, tmp_dir, {"-8", in_link.string()});
            assert(r_in_nf.exit_code != 0 && r_in_nf.stderr_text.find("symbolic link") != std::string::npos);
            assert(!fs::exists(in_link_out));

            const CmdResult r_in_c = run_blz(blz_exe, tmp_dir, {"-8", "-c", in_link.string()});
            assert(r_in_c.exit_code == 0 && !r_in_c.stdout_bytes.empty());
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
            verify_zstd_single_frame(r_in_c.stdout_bytes, sample_data);
#endif

            const CmdResult r_in_f_rm = run_blz(blz_exe, tmp_dir, {"-8", "-f", "--rm", in_link.string()});
            assert(r_in_f_rm.exit_code == 0);
            assert(!blz::cli::path_entry_exists(in_link.string()));
            assert(fs::exists(sample_path) && fs::exists(in_link_out));
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
            verify_zstd_single_frame(read_bytes(in_link_out), sample_data);
#endif

            // Dangling file symlink in multi-file -f fails upfront without touching preexisting output
            const fs::path             pre_out2 = tmp_dir / "win_dangle_file_preexist.zst";
            const fs::path             dang_in  = tmp_dir / "win_e2e_dangling_in.txt";
            const std::vector<uint8_t> sent2{'P', 'R', 'E', '2'};
            write_bytes(pre_out2, sent2);
            assert(CreateSymbolicLinkW(dang_in.c_str(), out_dead_tgt.c_str(), sym_flags) != 0);
            const CmdResult r_df = run_blz(
                blz_exe, tmp_dir, {"-8", "-f", "-o", pre_out2.string(), sample_path.string(), dang_in.string()});
            assert(r_df.exit_code != 0 && r_df.stderr_text.find("cannot open input file") != std::string::npos);
            assert(read_bytes(pre_out2) == sent2);
        }
    }
#endif

#if !defined(_WIN32) && (defined(__unix__) || defined(__APPLE__))
    // POSIX non-regular streams: /dev/null, /dev/full, and named FIFO + --rm safety
    {
        const fs::path  null_out = tmp_dir / "devnull.zst";
        const CmdResult r_null   = run_blz(blz_exe, tmp_dir, {"-8", "-o", null_out.string(), "/dev/null"});
        assert(r_null.exit_code == 0);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(read_bytes(null_out), {});
#endif

        if (fs::exists("/dev/full")) {
            const CmdResult r_full = run_blz(
                blz_exe, tmp_dir, {"-8", "-f", "-o", "/dev/full", sample_path.string()});
            assert(r_full.exit_code != 0 && fs::exists("/dev/full"));
        }

        const fs::path fifo_in  = tmp_dir / "stream_input.fifo";
        const fs::path fifo_out = tmp_dir / "stream_output.zst";
        if (::mkfifo(fifo_in.c_str(), 0600) == 0) {
            const pid_t pid = ::fork();
            assert(pid >= 0);
            if (pid == 0) {
                const int wfd = ::open(fifo_in.c_str(), O_WRONLY);
                if (wfd >= 0) {
                    size_t off = 0u;
                    while (off < sample_data.size()) {
                        const ssize_t n = ::write(wfd, sample_data.data() + off, sample_data.size() - off);
                        if (n <= 0) {
                            break;
                        }
                        off += static_cast<size_t>(n);
                    }
                    ::close(wfd);
                }
                _exit(0);
            }

            const CmdResult r_fifo = run_blz(
                blz_exe, tmp_dir, {"-8", "--rm", "-o", fifo_out.string(), fifo_in.string()});
            int wstatus = 0;
            (void)::waitpid(pid, &wstatus, 0);

            assert(r_fifo.exit_code == 0 && fs::exists(fifo_in) && fs::exists(fifo_out));
            assert(r_fifo.stderr_text.find("non-regular") != std::string::npos);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
            verify_zstd_single_frame(read_bytes(fifo_out), sample_data);
#endif
        }

        // POSIX symlink safety: output symlinks (-f replaces link, never target) and input symlinks
        {
            const fs::path             victim_path = tmp_dir / "e2e_sym_victim.bin";
            const std::vector<uint8_t> victim_data = {'V', 'I', 'C', 'T', 'I', 'M', '!'};
            write_bytes(victim_path, victim_data);
            assert(::chmod(victim_path.c_str(), 0644) == 0);

            const fs::path out_live_link = tmp_dir / "e2e_out_live.zst";
            const fs::path out_dead_tgt  = tmp_dir / "e2e_out_dead_target.zst";
            const fs::path out_dead_link = tmp_dir / "e2e_out_dead.zst";
            assert(::symlink(victim_path.c_str(), out_live_link.c_str()) == 0);
            assert(::symlink(out_dead_tgt.c_str(), out_dead_link.c_str()) == 0);

            // Without -f: live and dangling output symlinks are refused before compression
            const CmdResult r_live_nf = run_blz(
                blz_exe, tmp_dir, {"-8", "-o", out_live_link.string(), sample_path.string()});
            assert(r_live_nf.exit_code != 0 && r_live_nf.stderr_text.find("already exists") != std::string::npos);
            assert(blz::cli::path_is_symlink(out_live_link.string()) && read_bytes(victim_path) == victim_data);

            const CmdResult r_dead_nf = run_blz(
                blz_exe, tmp_dir, {"-8", "-o", out_dead_link.string(), sample_path.string()});
            assert(r_dead_nf.exit_code != 0 && r_dead_nf.stderr_text.find("already exists") != std::string::npos);
            assert(blz::cli::path_is_symlink(out_dead_link.string()) && !fs::exists(out_dead_tgt));

            // With -f: replaces symlink itself with a new regular file; target stays intact
            const CmdResult r_live_f = run_blz(
                blz_exe, tmp_dir, {"-8", "-f", "-o", out_live_link.string(), sample_path.string()});
            assert(r_live_f.exit_code == 0);
            assert(!blz::cli::path_is_symlink(out_live_link.string()));
            assert(read_bytes(victim_path) == victim_data);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
            verify_zstd_single_frame(read_bytes(out_live_link), sample_data);
#endif

            const CmdResult r_dead_f = run_blz(
                blz_exe, tmp_dir, {"-8", "-f", "-o", out_dead_link.string(), sample_path.string()});
            assert(r_dead_f.exit_code == 0);
            assert(!blz::cli::path_is_symlink(out_dead_link.string()) && !fs::exists(out_dead_tgt));
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
            verify_zstd_single_frame(read_bytes(out_dead_link), sample_data);
#endif

            // Input symlink: refused without -f for file output, allowed with -c or -f
            const fs::path in_link     = tmp_dir / "e2e_in_link.txt";
            const fs::path in_link_out = tmp_dir / "e2e_in_link.txt.zst";
            assert(::symlink(sample_path.c_str(), in_link.c_str()) == 0);

            const CmdResult r_in_nf = run_blz(blz_exe, tmp_dir, {"-8", in_link.string()});
            assert(r_in_nf.exit_code != 0 && r_in_nf.stderr_text.find("symbolic link") != std::string::npos);
            assert(!fs::exists(in_link_out));

            const CmdResult r_in_c = run_blz(blz_exe, tmp_dir, {"-8", "-c", in_link.string()});
            assert(r_in_c.exit_code == 0 && !r_in_c.stdout_bytes.empty());
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
            verify_zstd_single_frame(r_in_c.stdout_bytes, sample_data);
#endif

            const CmdResult r_in_f_rm = run_blz(blz_exe, tmp_dir, {"-8", "-f", "--rm", in_link.string()});
            assert(r_in_f_rm.exit_code == 0);
            assert(!blz::cli::path_entry_exists(in_link.string()));
            assert(fs::exists(sample_path) && fs::exists(in_link_out));
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
            verify_zstd_single_frame(read_bytes(in_link_out), sample_data);
#endif

            // Output symlink pointing to directory is refused both without and with -f (zstd-compatible)
            const fs::path dir_tgt    = tmp_dir / "e2e_sym_dir_tgt";
            const fs::path dir_marker = dir_tgt / "keep.txt";
            const fs::path dir_lnk    = tmp_dir / "e2e_sym_dir_out.zst";
            fs::create_directories(dir_tgt);
            write_bytes(dir_marker, victim_data);
            assert(::symlink(dir_tgt.c_str(), dir_lnk.c_str()) == 0);
            const CmdResult r_d_nf = run_blz(blz_exe, tmp_dir, {"-8", "-o", dir_lnk.string(), sample_path.string()});
            assert(r_d_nf.exit_code != 0 && r_d_nf.stderr_text.find("is a directory") != std::string::npos);
            const CmdResult r_d_f = run_blz(blz_exe, tmp_dir, {"-8", "-f", "-o", dir_lnk.string(), sample_path.string()});
            assert(r_d_f.exit_code != 0 && r_d_f.stderr_text.find("is a directory") != std::string::npos);
            assert(blz::cli::path_is_symlink(dir_lnk.string()) && read_bytes(dir_marker) == victim_data);
        }

        // SIGTERM mid-stream removes incomplete output file and re-raises SIGTERM cleanly
        {
            const fs::path sig_fifo = tmp_dir / "sigterm_input.fifo";
            const fs::path sig_out  = tmp_dir / "sigterm_partial.zst";
            assert(::mkfifo(sig_fifo.c_str(), 0600) == 0);

            const pid_t child = ::fork();
            assert(child >= 0);
            if (child == 0) {
                const int devnull = ::open("/dev/null", O_WRONLY);
                if (devnull >= 0) {
                    (void)::dup2(devnull, STDOUT_FILENO);
                    (void)::dup2(devnull, STDERR_FILENO);
                    (void)::close(devnull);
                }
                const std::string exe_s  = blz_exe.string();
                const std::string out_s  = sig_out.string();
                const std::string fifo_s = sig_fifo.string();
                char* const       argv[] = {
                    const_cast<char*>(exe_s.c_str()),
                    const_cast<char*>("-8"),
                    const_cast<char*>("-T1"),
                    const_cast<char*>("-B64k"),
                    const_cast<char*>("-o"),
                    const_cast<char*>(out_s.c_str()),
                    const_cast<char*>(fifo_s.c_str()),
                    nullptr
                };
                ::execv(exe_s.c_str(), argv);
                _exit(127);
            }

            const int wfd = ::open(sig_fifo.c_str(), O_WRONLY);
            assert(wfd >= 0);
            // Write 64 KiB + 1 KiB of incompressible data so frame 0 finishes lookahead and writes
            // > 64 KiB (past any stdio buffer) to sig_out while frame 1 blocks on the open FIFO.
            const std::vector<uint8_t> first_frame = make_random(65536u + 1024u, 7777u);
            size_t                     off         = 0u;
            while (off < first_frame.size()) {
                const ssize_t n = ::write(wfd, first_frame.data() + off, first_frame.size() - off);
                assert(n > 0);
                off += static_cast<size_t>(n);
            }
            // Wait up to 5 s for frame 0 to be written to sig_out while blz blocks waiting for frame 1.
            bool created = false;
            for (int iter = 0; iter < 500; ++iter) {
                if (fs::exists(sig_out) && fs::file_size(sig_out) > 0u) {
                    created = true;
                    break;
                }
                struct timespec ts{};
                ts.tv_nsec = 10000000L; // 10 ms
                (void)::nanosleep(&ts, nullptr);
            }
            assert(created);

            assert(::kill(child, SIGTERM) == 0);
            int status = 0;
            assert(::waitpid(child, &status, 0) == child);
            (void)::close(wfd);
            (void)::unlink(sig_fifo.c_str());

            assert(WIFSIGNALED(status) && WTERMSIG(status) == SIGTERM);
            assert(!fs::exists(sig_out));
        }

        // SIGTERM during per-file --rm removes partial .zst and preserves source file
        {
            const fs::path sig_rm_src = tmp_dir / "sigterm_perfile_rm.bin";
            const fs::path sig_rm_out = tmp_dir / "sigterm_perfile_rm.bin.zst";
            write_bytes(sig_rm_src, make_text_like(8u << 20, 9191u));

            const pid_t child = ::fork();
            assert(child >= 0);
            if (child == 0) {
                const int devnull = ::open("/dev/null", O_WRONLY);
                if (devnull >= 0) {
                    (void)::dup2(devnull, STDOUT_FILENO);
                    (void)::dup2(devnull, STDERR_FILENO);
                    (void)::close(devnull);
                }
                const std::string exe_s = blz_exe.string();
                const std::string src_s = sig_rm_src.string();
                char* const       argv[] = {
                    const_cast<char*>(exe_s.c_str()),
                    const_cast<char*>("-15"),
                    const_cast<char*>("-T1"),
                    const_cast<char*>("-B256k"),
                    const_cast<char*>("--rm"),
                    const_cast<char*>(src_s.c_str()),
                    nullptr
                };
                ::execv(exe_s.c_str(), argv);
                _exit(127);
            }

            bool created = false;
            for (int iter = 0; iter < 2500; ++iter) {
                if (fs::exists(sig_rm_out) && fs::file_size(sig_rm_out) > 0u) {
                    created = true;
                    break;
                }
                struct timespec ts{};
                ts.tv_nsec = 2000000L; // 2 ms
                (void)::nanosleep(&ts, nullptr);
            }
            assert(created);
            assert(::kill(child, SIGTERM) == 0);
            int status = 0;
            assert(::waitpid(child, &status, 0) == child);
            assert(WIFSIGNALED(status) && WTERMSIG(status) == SIGTERM);
            assert(fs::exists(sig_rm_src));
            assert(!fs::exists(sig_rm_out));
        }

        // SIGTERM with -f writing to a FIFO must never unlink the FIFO (shared -o and per-file modes)
        {
            const fs::path fifo_src = tmp_dir / "sig_out_fifo_src.bin";
            // Incompressible 512 KiB (> 64 KiB pipe buffer) guarantees blz blocks in write() until SIGTERM.
            write_bytes(fifo_src, make_random(512u << 10, 6262u));
            const fs::path out_fifos[2] = {
                tmp_dir / "sig_shared_out.fifo",
                tmp_dir / "sig_out_fifo_src.bin.zst",
            };
            for (int mode = 0; mode < 2; ++mode) {
                const fs::path& ofifo = out_fifos[mode];
                assert(::mkfifo(ofifo.c_str(), 0600) == 0);
                const pid_t child = ::fork();
                assert(child >= 0);
                if (child == 0) {
                    const int devnull = ::open("/dev/null", O_WRONLY);
                    if (devnull >= 0) {
                        (void)::dup2(devnull, STDOUT_FILENO);
                        (void)::dup2(devnull, STDERR_FILENO);
                        (void)::close(devnull);
                    }
                    const std::string exe_s  = blz_exe.string();
                    const std::string src_s  = fifo_src.string();
                    const std::string fifo_s = ofifo.string();
                    if (mode == 0) {
                        char* const argv[] = {
                            const_cast<char*>(exe_s.c_str()),
                            const_cast<char*>("-8"), const_cast<char*>("-T1"),
                            const_cast<char*>("-B64k"), const_cast<char*>("-f"),
                            const_cast<char*>("-o"), const_cast<char*>(fifo_s.c_str()),
                            const_cast<char*>(src_s.c_str()), nullptr
                        };
                        ::execv(exe_s.c_str(), argv);
                    } else {
                        char* const argv[] = {
                            const_cast<char*>(exe_s.c_str()),
                            const_cast<char*>("-8"), const_cast<char*>("-T1"),
                            const_cast<char*>("-B64k"), const_cast<char*>("-f"),
                            const_cast<char*>(src_s.c_str()), nullptr
                        };
                        ::execv(exe_s.c_str(), argv);
                    }
                    _exit(127);
                }

                const int rfd = ::open(ofifo.c_str(), O_RDONLY);
                assert(rfd >= 0);
                uint8_t first_b = 0u;
                assert(::read(rfd, &first_b, 1u) == 1);
                assert(::kill(child, SIGTERM) == 0);
                int status = 0;
                assert(::waitpid(child, &status, 0) == child);
                (void)::close(rfd);

                assert(WIFSIGNALED(status) && WTERMSIG(status) == SIGTERM);
                struct stat st{};
                assert(::lstat(ofifo.c_str(), &st) == 0 && S_ISFIFO(st.st_mode));
                (void)::unlink(ofifo.c_str());
            }
        }

#ifdef __linux__
        // Linux /proc pseudo-files (st_size == 0) compress cleanly to valid non-empty .zst
        if (fs::exists("/proc/cpuinfo")) {
            const CmdResult r_proc = run_blz(blz_exe, tmp_dir, {"-8", "-c", "/proc/cpuinfo"});
            assert(r_proc.exit_code == 0 && !r_proc.stdout_bytes.empty());
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
            ZSTD_DStream* const ds = ZSTD_createDStream();
            assert(ds != nullptr && !ZSTD_isError(ZSTD_initDStream(ds)));
            ZSTD_inBuffer        in{r_proc.stdout_bytes.data(), r_proc.stdout_bytes.size(), 0u};
            std::vector<uint8_t> chunk(65536u);
            size_t               decoded_total = 0u;
            while (in.pos < in.size) {
                ZSTD_outBuffer out{chunk.data(), chunk.size(), 0u};
                const size_t   ret = ZSTD_decompressStream(ds, &out, &in);
                assert(!ZSTD_isError(ret));
                decoded_total += out.pos;
            }
            ZSTD_freeDStream(ds);
            assert(decoded_total > 0u);
#endif
        }
#endif
    }
#endif

    // Cross-platform OS error detail suffix & interrupt flag check
    {
        const fs::path missing_p = tmp_dir / "definitely_missing_input.bin";
        const CmdResult r_miss = run_blz(blz_exe, tmp_dir, {"-8", missing_p.string()});
        assert(r_miss.exit_code != 0);
        const std::string needle = "cannot open input file '" + missing_p.string() + "': ";
        assert(r_miss.stderr_text.find(needle) != std::string::npos);

        std::string rm_err;
        assert(!blz::cli::remove_file(missing_p.string(), false, &rm_err));
        assert(rm_err.rfind(": ", 0u) == 0u && rm_err.size() > 2u);

        blz::cli::set_interrupt_for_test(SIGINT);
        assert(blz::cli::interrupt_requested());
        std::string    ierr;
        const uint8_t  byte = 0x42u;
        assert(!blz::cli::write_all(stdout, &byte, 1u, ierr, "stdout"));
        assert(ierr == "interrupted");
        assert(blz::cli::consume_interrupt_signal() == SIGINT);
        assert(!blz::cli::interrupt_requested());
    }
}

} // namespace

int main(int argc, char** argv) {
    assert(argc >= 2 && argv[1] != nullptr && argv[1][0] != '\0');
    const fs::path blz_exe(argv[1]);
    ScopedEnvVar   clear_nbthreads("BLZ_NBTHREADS", nullptr);

    TempDirGuard               tmp("bulatlz-test-blz-e2e-");
    const fs::path&            tmp_dir     = tmp.dir;
    const fs::path             sample_path = tmp_dir / "sample.txt";
    const std::vector<uint8_t> sample_data = make_text_like(200000u, 2026u);
    write_bytes(sample_path, sample_data);

    test_cli_help_version_and_cparams(blz_exe, tmp_dir);

    if (bulatlz::detect_isa() == BULATLZ_ISA_NONE) {
        const CmdResult r = run_blz(blz_exe, tmp_dir, {sample_path.string()});
        assert(r.exit_code != 0 && r.stderr_text.find("x86-64-v3") != std::string::npos);
        std::printf("test-blz-cli-e2e: ISA-independent checks passed (AVX2 skipped)\n");
        return 0;
    }

    test_cli_compress_levels_and_edges(blz_exe, tmp_dir, sample_path, sample_data);
    test_cli_multifile_metadata_and_skip(blz_exe, tmp_dir);
    test_cli_safety_rm_null_and_posix(blz_exe, tmp_dir, sample_path, sample_data);

    std::printf("test-blz-cli-e2e: all tests passed!\n");
    return 0;
}
