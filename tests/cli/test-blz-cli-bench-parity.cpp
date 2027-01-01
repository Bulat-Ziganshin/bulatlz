// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin
//
// End-to-end tests invoking blz for benchmark mode (-b), Unicode path handling, and bit-exact parity with lz.
// Test index:
//   - test_cli_benchmark      : -b/-e/-i/-B/-S/-q/-qq/-v (incl. ht3 tag/rejection), level deduplication, default no-check & -C 4 B delta, -i1 timed loop
//   - test_cli_unicode_paths  : Cyrillic/CJK/non-BMP U+20BB7/Greek paths across compress, --rm, same-file, and -b8
//   - test_cli_parity_with_lz : bit-exact output parity between blz and lz across Zstd/DEFLATE levels, custom/ht3/small-file sizing, and lz Config telemetry

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include <bulatlz.hpp>

#include "test_blz_cli_helpers.hpp"

namespace {

using namespace blz_test;

void test_cli_benchmark(const fs::path& blz_exe) {
    TempDirGuard               tmp("bulatlz-test-blz-bench-");
    const fs::path&            tmp_dir     = tmp.dir;
    const fs::path             sample_path = tmp_dir / "bench_sample.txt";
    const std::vector<uint8_t> sample_data = make_text_like(200000u, 31337u);
    write_bytes(sample_path, sample_data);

    // ISA-independent benchmark help and error checks
    {
        const CmdResult H = run_blz(blz_exe, tmp_dir, {"-H"});
        assert(H.exit_code == 0);
        assert(H.stdout_text().find("--priority=rt") != std::string::npos);
        assert(H.stdout_text().find("--split=") != std::string::npos);

        const CmdResult r_empty_range = run_blz(blz_exe, tmp_dir, {"-b1", "-e7", sample_path.string()});
        assert(r_empty_range.exit_code != 0);
        assert(r_empty_range.stderr_text.find("8..15") != std::string::npos
               || r_empty_range.stderr_text.find("-8..-15") != std::string::npos);

        assert(run_blz(blz_exe, tmp_dir, {"-b3", sample_path.string()}).exit_code != 0);
        assert(run_blz(blz_exe, tmp_dir, {"-b16", "-e22", sample_path.string()}).exit_code != 0);

        const CmdResult r_dup_stdin = run_blz(blz_exe, tmp_dir, {"-b8", "-i0", "-", "-"}, &sample_path);
        assert(r_dup_stdin.exit_code != 0 && r_dup_stdin.stderr_text.find("more than once") != std::string::npos);

        assert(run_blz(blz_exe, tmp_dir, {"--deflate", "-b8", "-i0", "--blz=ht3=129m", sample_path.string()}).exit_code != 0);
    }

    if (bulatlz::detect_isa() == BULATLZ_ISA_NONE) {
        const CmdResult r = run_blz(blz_exe, tmp_dir, {"-b8", "-i0", sample_path.string()});
        assert(r.exit_code != 0 && r.stderr_text.find("x86-64-v3") != std::string::npos);
        return;
    }

    // Early N=4 2 GiB rejection for synthetic benchmark size (fails before allocating 3 GiB)
    {
        const CmdResult r_def_3g = run_blz(blz_exe, tmp_dir, {"--deflate", "-b8", "-i0", "-B3g"});
        assert(r_def_3g.exit_code != 0 && r_def_3g.stderr_text.find("2 GiB") != std::string::npos);
    }

    // Reference compressed sizes for sample_path (Zstd -15 and DEFLATE -8)
    const fs::path ref_zst_p = tmp_dir / "ref15.zst";
    const fs::path ref_def_p = tmp_dir / "ref8.deflate";
    assert(run_blz(blz_exe, tmp_dir, {"-15", "-o", ref_zst_p.string(), sample_path.string()}).exit_code == 0);
    assert(run_blz(blz_exe, tmp_dir, {"--deflate", "-8", "-o", ref_def_p.string(), sample_path.string()}).exit_code == 0);
    const size_t ref_zst15_sz = read_bytes(ref_zst_p).size();
    const size_t ref_def8_sz  = read_bytes(ref_def_p).size();

    // 1. Zstd -b1 -e22 -i0: skips out-of-range (1..7, 16..22) and duplicates (-9, -13 on 200 KB)
    {
        const CmdResult   r   = run_blz(blz_exe, tmp_dir, {"-b1", "-e22", "-i0", sample_path.string()});
        const std::string out = r.stdout_text();
        const std::string err = r.stderr_text;
        assert(r.exit_code == 0);
        assert(err.find("single-threaded") == std::string::npos);
        assert(err.find("outside -8..-15") != std::string::npos && err.find("duplicate") != std::string::npos);

        assert(out.find(" 8#") != std::string::npos && out.find(" 9#") == std::string::npos);
        assert(out.find("10#") != std::string::npos && out.find("11#") != std::string::npos);
        assert(out.find("12#") != std::string::npos && out.find("13#") == std::string::npos);
        assert(out.find("14#") != std::string::npos && out.find("15#") != std::string::npos);
        assert(out.find(" 1#") == std::string::npos && out.find("16#") == std::string::npos);
        // Benchmark mode disables content checksum by default (matching zstd -b): 4 bytes smaller than file-mode .zst.
        assert(out.find("MB/s") != std::string::npos && out.find(std::to_string(ref_zst15_sz - 4u)) != std::string::npos);
    }

    // 2. DEFLATE --deflate -b1 -e22 -i0: runs {8, 10, 11, 13, 14}, skips {9, 12, 15}
    {
        const CmdResult r = run_blz(blz_exe, tmp_dir, {"--deflate", "-b1", "-e22", "-i0", sample_path.string()});
        assert(r.exit_code == 0 && r.stderr_text.find("DEFLATE") != std::string::npos);
        const std::string out = r.stdout_text();
        assert(out.find(" 8#") != std::string::npos && out.find(" 9#") == std::string::npos);
        assert(out.find("10#") != std::string::npos && out.find("11#") != std::string::npos);
        assert(out.find("12#") == std::string::npos && out.find("13#") != std::string::npos);
        assert(out.find("14#") != std::string::npos && out.find("15#") == std::string::npos);
        assert(out.find(std::to_string(ref_def8_sz)) != std::string::npos);
    }

    // 3. Default -b, -b -e11, -T1/--ultra/--priority=rt, --no-check delta, -q/-qq/-v
    {
        const CmdResult r_def = run_blz(blz_exe, tmp_dir, {"-b", "-i0", sample_path.string()});
        assert(r_def.exit_code == 0 && r_def.stdout_text().find("15#") != std::string::npos);

        const CmdResult r_compat = run_blz(
            blz_exe, tmp_dir,
            {"-T1", "--ultra", "--no-check", "--priority=rt", "-b", "-e11", "-i0", "-v", sample_path.string()});
        assert(r_compat.exit_code == 0);
        assert(r_compat.stdout_text().find(" 8#") != std::string::npos);
        assert(r_compat.stdout_text().find("11#") != std::string::npos);
        assert(r_compat.stderr_text.find("dict=") != std::string::npos);
        assert(r_compat.stderr_text.find("ht3=128 KiB") != std::string::npos);
        assert(r_compat.stderr_text.find("no-check") != std::string::npos);

        const CmdResult r_ht3_v = run_blz(
            blz_exe, tmp_dir, {"-b8", "-i0", "-v", "--zstd=ht3=256k", sample_path.string()});
        assert(r_ht3_v.exit_code == 0 && r_ht3_v.stderr_text.find("ht3=256 KiB") != std::string::npos);

        const CmdResult r_n5_v = run_blz(
            blz_exe, tmp_dir, {"-b8", "-i0", "-v", "--zstd=mml=5,ht3=256k", sample_path.string()});
        assert(r_n5_v.exit_code == 0 && r_n5_v.stderr_text.find("ht3=") == std::string::npos);

        const CmdResult r_def_v = run_blz(
            blz_exe, tmp_dir, {"--deflate", "-b8", "-i0", "-v", sample_path.string()});
        assert(r_def_v.exit_code == 0 && r_def_v.stderr_text.find("ht3=64 KiB") != std::string::npos);

        const CmdResult r_def_ht3_v = run_blz(
            blz_exe, tmp_dir, {"--deflate", "-b8", "-i0", "-v", "--blz=ht3=256k", sample_path.string()});
        assert(r_def_ht3_v.exit_code == 0 && r_def_ht3_v.stderr_text.find("ht3=256 KiB") != std::string::npos);

        const CmdResult r_def_n4_v = run_blz(
            blz_exe, tmp_dir, {"--deflate", "-b8", "-i0", "-v", "--blz=mml=4", sample_path.string()});
        assert(r_def_n4_v.exit_code == 0 && r_def_n4_v.stderr_text.find("ht3=") == std::string::npos);

        const CmdResult r_b15_nc = run_blz(blz_exe, tmp_dir, {"--no-check", "-b15", "-i0", sample_path.string()});
        assert(r_b15_nc.exit_code == 0
               && r_b15_nc.stdout_text().find(std::to_string(ref_zst15_sz - 4u)) != std::string::npos);

        const CmdResult r_b15_ck = run_blz(blz_exe, tmp_dir, {"-C", "-b15", "-i0", "-v", sample_path.string()});
        assert(r_b15_ck.exit_code == 0
               && r_b15_ck.stdout_text().find(std::to_string(ref_zst15_sz)) != std::string::npos
               && r_b15_ck.stderr_text.find("xxh64") != std::string::npos);

        const CmdResult r_q = run_blz(blz_exe, tmp_dir, {"-b8", "-i0", "-q", sample_path.string()});
        assert(r_q.exit_code == 0 && r_q.stderr_text.empty() && r_q.stdout_text().find(" 8#") != std::string::npos);

        const CmdResult r_qq = run_blz(blz_exe, tmp_dir, {"-b8", "-i0", "-qq", sample_path.string()});
        assert(r_qq.exit_code == 0 && r_qq.stderr_text.empty() && r_qq.stdout_text().empty());
    }

    // 4. --split / -B, multi-file consolidated vs -S, stdin, synthetic, empty file
    {
        const fs::path f1_p = tmp_dir / "bpart1.bin";
        const fs::path f2_p = tmp_dir / "bpart2.bin";
        write_bytes(f1_p, make_text_like(40000u, 101u));
        write_bytes(f2_p, make_text_like(60000u, 102u));

        const CmdResult r_split = run_blz(blz_exe, tmp_dir, {"-b8", "-i0", "--split=64k", sample_path.string()});
        assert(r_split.exit_code == 0 && r_split.stdout_text().find("200000") != std::string::npos);

        const CmdResult r_multi = run_blz(blz_exe, tmp_dir, {"-b8", "-i0", f1_p.string(), f2_p.string()});
        assert(r_multi.exit_code == 0 && r_multi.stdout_text().find("2 files") != std::string::npos
               && r_multi.stdout_text().find("100000") != std::string::npos);

        const CmdResult r_sep = run_blz(blz_exe, tmp_dir, {"-b8", "-i0", "-S", f1_p.string(), f2_p.string()});
        assert(r_sep.exit_code == 0 && r_sep.stdout_text().find("bpart1.bin") != std::string::npos
               && r_sep.stdout_text().find("bpart2.bin") != std::string::npos);

        const CmdResult r_stdin = run_blz(blz_exe, tmp_dir, {"-b8", "-i0", "-"}, &f1_p);
        assert(r_stdin.exit_code == 0 && r_stdin.stdout_text().find("/*stdin*/") != std::string::npos);

        const CmdResult r_synth = run_blz(blz_exe, tmp_dir, {"-b8", "-i0", "-B64k"});
        assert(r_synth.exit_code == 0 && r_synth.stdout_text().find("Synthetic") != std::string::npos
               && r_synth.stdout_text().find("65536") != std::string::npos);

        const fs::path empty_p = tmp_dir / "empty.bin";
        write_bytes(empty_p, {});
        assert(run_blz(blz_exe, tmp_dir, {"-b8", "-i0", empty_p.string()}).exit_code != 0);

#ifdef _WIN32
        // Windows NUL device reports 0 bytes (matching POSIX /dev/null), not "cannot determine size"
        const CmdResult r_nul_b = run_blz(blz_exe, tmp_dir, {"-b8", "-i0", "NUL"});
        assert(r_nul_b.exit_code != 0);
        assert(r_nul_b.stderr_text.find("0 bytes") != std::string::npos);
        assert(r_nul_b.stderr_text.find("cannot determine size") == std::string::npos);
#endif
    }

    // 5. -b -T4 -B65m (> 64 MiB threshold) uses overlapping MT jobs with exact file-mode parity
    {
        const fs::path split_mt_p = tmp_dir / "split_mt_5m.txt";
        write_bytes(split_mt_p, make_text_like(5u << 20, 8888u));

        const CmdResult r_b65 = run_blz(
            blz_exe, tmp_dir,
            {"-b8", "-i0", "-T4", "-B65m", "-v", "--zstd=d=512k", split_mt_p.string()});
        assert(r_b65.exit_code == 0);
        assert(r_b65.stderr_text.find("3/4 threads") != std::string::npos);
        assert(r_b65.stderr_text.find("job=2 MiB") != std::string::npos);

        const fs::path  split_ref_out = tmp_dir / "split_mt_5m_ref.zst";
        const CmdResult r_f65         = run_blz(
            blz_exe, tmp_dir,
            {"-8", "-T4", "--no-check", "-B65m", "--zstd=d=512k", "-o", split_ref_out.string(),
             split_mt_p.string()});
        assert(r_f65.exit_code == 0);
        const size_t ref_65_sz = read_bytes(split_ref_out).size();
        assert(r_b65.stdout_text().find(std::to_string(ref_65_sz)) != std::string::npos);

        // Contrast: -B64m (<= 64 MiB) stays single-shot (1/4 threads)
        const CmdResult r_b64 = run_blz(
            blz_exe, tmp_dir,
            {"-b8", "-i0", "-T4", "-B64m", "-v", "--zstd=d=512k", split_mt_p.string()});
        assert(r_b64.exit_code == 0);
        assert(r_b64.stderr_text.find("1/4 threads") != std::string::npos);
    }

    // 6. Real timed loop (-i1, exercises adaptive nb_loops & multi-iteration timing)
    {
        const CmdResult r_timed = run_blz(blz_exe, tmp_dir, {"-b8", "-i1", sample_path.string()});
        assert(r_timed.exit_code == 0 && r_timed.stdout_text().find(" 8#") != std::string::npos
               && r_timed.stdout_text().find("MB/s") != std::string::npos);
    }
}

void test_cli_unicode_paths(const fs::path& blz_exe) {
    TempDirGuard    tmp("bulatlz-test-blz-utf8-");
    const fs::path& tmp_dir = tmp.dir;

    // Mixed Cyrillic + CJK + space + 4-byte non-BMP U+20BB7 (UTF-16 surrogate pair) + Greek.
    const std::string dir_utf8  = "\xD0\xBF\xD0\xB0\xD0\xBF\xD0\xBA\xD0\xB0 \xE3\x83\x95\xE3\x82\xA9\xE3\x83\xAB\xE3\x83\x80";
    const std::string base_utf8 = "\xD1\x82\xD0\xB5\xD1\x81\xD1\x82_\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E_\xF0\xA0\xAE\xB7_\xCE\xB1\xCE\xB2\xCE\xB3.txt";
    const std::string out_utf8  = "\xD0\xB2\xD1\x8B\xD1\x85\xD0\xBE\xD0\xB4_\xE5\x87\xBA\xE5\x8A\x9B.zst";

    const fs::path sub_dir = tmp_dir / path_from_utf8(dir_utf8);
    fs::create_directories(sub_dir);

    const fs::path             in_p    = sub_dir / path_from_utf8(base_utf8);
    const fs::path             def_p   = sub_dir / path_from_utf8(base_utf8 + ".zst");
    const fs::path             out_p   = sub_dir / path_from_utf8(out_utf8);
    const std::string          rel_in  = path_to_utf8(in_p);
    const std::string          rel_def = path_to_utf8(def_p);
    const std::string          rel_out = path_to_utf8(out_p);
    const std::vector<uint8_t> payload = make_text_like(65536u, 7777u);
    write_bytes(in_p, payload);

    // 1. --show-default-cparams inspects file size and prints UTF-8 label
    {
        const CmdResult r = run_blz_utf8(blz_exe, tmp_dir, {"-8", "--show-default-cparams", rel_in});
        assert(r.exit_code == 0 && is_valid_utf8(r.stdout_text()));
        assert(r.stdout_text().find("65,536") != std::string::npos);
        assert(r.stdout_text().find(base_utf8) != std::string::npos);
    }

    if (bulatlz::detect_isa() == BULATLZ_ISA_NONE) {
        return;
    }

    // 2. Default output (<unicode>.txt.zst) + UTF-8 summary on stderr + round-trip verification
    {
        const CmdResult r = run_blz_utf8(blz_exe, tmp_dir, {"-8", rel_in});
        assert(r.exit_code == 0 && fs::exists(in_p) && fs::exists(def_p));
        assert(is_valid_utf8(r.stderr_text) && r.stderr_text.find(base_utf8) != std::string::npos);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(read_bytes(def_p), payload);
#endif
    }

    // 3. Same-file overwrite guard on Unicode path
    {
        const CmdResult r = run_blz_utf8(blz_exe, tmp_dir, {"-8", "-f", "-o", rel_in, rel_in});
        assert(r.exit_code != 0 && is_valid_utf8(r.stderr_text));
    }

    // 4. Explicit -o <unicode>.zst with --rm deletes input and keeps valid output
    {
        const CmdResult r = run_blz_utf8(blz_exe, tmp_dir, {"-8", "--rm", "-o", rel_out, rel_in});
        assert(r.exit_code == 0 && !fs::exists(in_p) && fs::exists(out_p));
        assert(is_valid_utf8(r.stderr_text) && r.stderr_text.find(out_utf8) != std::string::npos);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(read_bytes(out_p), payload);
#endif
    }

    // 5. In-memory benchmark (-b8 -i0): preserves <=17-col UTF-8 label intact and never splits >17-col UTF-8
    {
        const CmdResult r_short = run_blz_utf8(blz_exe, tmp_dir, {"-b8", "-i0", rel_out});
        assert(r_short.exit_code == 0 && is_valid_utf8(r_short.stdout_text()));
        assert(r_short.stdout_text().find(" 8#") != std::string::npos);
        assert(r_short.stdout_text().find(out_utf8) != std::string::npos);
        assert(r_short.stdout_text().find("MB/s") != std::string::npos);

        const CmdResult r_long = run_blz_utf8(blz_exe, tmp_dir, {"-b8", "-i0", rel_def});
        assert(r_long.exit_code == 0 && is_valid_utf8(r_long.stdout_text()));
        assert(r_long.stdout_text().find(" 8#") != std::string::npos);
        assert(r_long.stdout_text().find("MB/s") != std::string::npos);
    }
}

void test_cli_parity_with_lz(const fs::path& blz_exe, const fs::path& lz_exe) {
    if (bulatlz::detect_isa() == BULATLZ_ISA_NONE) {
        return;
    }

    TempDirGuard    tmp("bulatlz-test-blz-parity-");
    const fs::path& tmp_dir = tmp.dir;

    auto assert_same_output = [&](const std::string&              tag,
                                  const fs::path&                 in_path,
                                  const std::vector<std::string>& blz_args,
                                  const std::vector<std::string>& lz_args) {
        const fs::path blz_out = tmp_dir / (tag + "_blz.out");
        const fs::path lz_out  = tmp_dir / (tag + "_lz.out");

        std::vector<std::string> bargs = blz_args;
        bargs.push_back("-f");
        bargs.push_back("-o");
        bargs.push_back(blz_out.string());
        bargs.push_back(in_path.string());

        std::vector<std::string> largs = lz_args;
        largs.push_back("-o");
        largs.push_back(lz_out.string());
        largs.push_back(in_path.string());

        assert(run_blz(blz_exe, tmp_dir, bargs).exit_code == 0);
        assert(run_blz(lz_exe, tmp_dir, largs).exit_code == 0);

        const std::vector<uint8_t> bbytes = read_bytes(blz_out);
        const std::vector<uint8_t> lbytes = read_bytes(lz_out);
        assert(!bbytes.empty() && bbytes == lbytes);
    };

    // 1. 4 MiB payload: verifies unmodified Zstd levels -8, -11, -15 (no small-file downsizing)
    {
        const fs::path big_path = tmp_dir / "parity_4m.txt";
        write_bytes(big_path, make_text_like(4u << 20, 4242u));

        assert_same_output("zstd_l8", big_path, {"--no-check", "-8"},
                           {"-zstd", "-pass4", "-l3", "-d2m", "-h4m", "-w8"});
        assert_same_output("zstd_l11", big_path, {"--no-check", "-11"},
                           {"-zstd", "-pass4", "-l3", "-d4m", "-h16m", "-w16"});
        assert_same_output("zstd_l15", big_path, {"--no-check", "-15"},
                           {"-zstd", "-pass4", "-l3", "-d4m", "-h64m", "-w32"});
    }

    // 2. 200 KiB payload: verifies unmodified DEFLATE levels (-8, -11, -15) and custom overrides
    {
        const fs::path med_path = tmp_dir / "parity_200k.txt";
        write_bytes(med_path, make_text_like(200000u, 9090u));

        assert_same_output("deflate_l8", med_path, {"--deflate", "-8"},
                           {"-deflate", "-pass4", "-l3", "-w8"});
        assert_same_output("deflate_l11", med_path, {"--deflate", "-11"},
                           {"-deflate", "-pass4", "-l3", "-h256k", "-w16"});
        assert_same_output("deflate_l15", med_path, {"--deflate", "-15"},
                           {"-deflate", "-pass4", "-l3", "-h512k", "-w32"});

        assert_same_output(
            "zstd_custom", med_path,
            {"--no-check", "--zstd=d=256k,h=1m,w=16,mml=4,M=64,K=4,b=64k"},
            {"-zstd", "-pass4", "-d256k", "-h1m", "-w16", "-l4", "-x64", "-k4", "-b64k"});
        assert_same_output(
            "zstd_custom_n5", med_path,
            {"--no-check", "--zstd=d=256k,h=1m,w=16,mml=5,M=64,K=4,b=64k"},
            {"-zstd", "-pass4", "-d256k", "-h1m", "-w16", "-l5", "-x64", "-k4", "-b64k"});
        assert_same_output(
            "deflate_custom", med_path,
            {"--deflate", "--blz=d=32k,h=256k,w=16,mml=5,M=64,K=5,b=32k"},
            {"-deflate", "-pass4", "-d32k", "-h256k", "-w16", "-l5", "-x64", "-k5", "-b32k"});
        assert_same_output(
            "deflate_n4", med_path,
            {"--deflate", "--blz=d=32k,h=128k,w=8,mml=4"},
            {"-deflate", "-pass4", "-d32k", "-h128k", "-w8"});
        assert_same_output(
            "deflate_k2", med_path,
            {"--deflate", "--blz=d=32k,h=128k,w=8,K=2"},
            {"-deflate", "-pass4", "-l3", "-d32k", "-h128k", "-w8", "-k2"});
        assert(read_bytes(tmp_dir / "deflate_k2_blz.out") == read_bytes(tmp_dir / "deflate_l8_blz.out"));

        // Explicit ht3 parity (256 KiB vs 16 B) & K=2/K=3 parity + non-trivial output difference proving ht3_bits reaches ASM
        assert_same_output(
            "zstd_ht3_256k", med_path,
            {"--no-check", "--zstd=d=256k,h=1m,w=16,mml=3,ht3=256k,parserK=2"},
            {"-zstd", "-pass4", "-d256k", "-h1m", "-w16", "-l3", "-ht3", "256k", "-k2"});
        assert_same_output(
            "zstd_ht3_16b", med_path,
            {"--no-check", "--zstd=d=256k,h=1m,w=16,mml=3,ht3Log=1"},
            {"-zstd", "-pass4", "-d256k", "-h1m", "-w16", "-l3", "-ht3", "16b"});
        assert(read_bytes(tmp_dir / "zstd_ht3_16b_blz.out") != read_bytes(tmp_dir / "zstd_ht3_256k_blz.out"));

        assert_same_output(
            "deflate_ht3_256k", med_path,
            {"--deflate", "--blz=d=32k,h=256k,w=16,mml=3,ht3=256k,parserK=2"},
            {"-deflate", "-pass4", "-d32k", "-h256k", "-w16", "-l3", "-ht3", "256k", "-k2"});
        assert_same_output(
            "deflate_ht3_16b", med_path,
            {"--deflate", "--blz=d=32k,h=256k,w=16,mml=3,ht3Log=1"},
            {"-deflate", "-pass4", "-d32k", "-h256k", "-w16", "-l3", "-ht3", "16b"});
        assert(read_bytes(tmp_dir / "deflate_ht3_16b_blz.out") != read_bytes(tmp_dir / "deflate_ht3_256k_blz.out"));
    }

    // 3. 4 KiB small-file downsizing parity (blz auto ht3=32 KiB vs lz default 128 KiB) & lz Config telemetry
    {
        const fs::path small_path = tmp_dir / "parity_4k.txt";
        write_bytes(small_path, make_text_like(4096u, 5151u));

        assert_same_output(
            "zstd_small_auto", small_path,
            {"--no-check", "-8"},
            {"-zstd", "-pass4", "-l3", "-d4k", "-h8k", "-w8", "-ht3", "32k"});
        assert_same_output(
            "zstd_small_128k", small_path,
            {"--no-check", "-8", "--zstd=ht3=128k"},
            {"-zstd", "-pass4", "-l3", "-d4k", "-h8k", "-w8"});
        assert_same_output(
            "deflate_small_auto", small_path,
            {"--deflate", "-8"},
            {"-deflate", "-pass4", "-l3", "-d4k", "-h16k", "-w8", "-ht3", "32k"});
        assert_same_output(
            "deflate_small_64k", small_path,
            {"--deflate", "-8", "--blz=ht3=64k"},
            {"-deflate", "-pass4", "-l3", "-d4k", "-h16k", "-w8"});

        const CmdResult lz_p4_256k = run_blz(
            lz_exe, tmp_dir, {"-zstd", "-pass4", "-l3", "-d4k", "-h8k", "-w8", "-ht3", "256k", small_path.string()});
        assert(lz_p4_256k.exit_code == 0
               && lz_p4_256k.stdout_text().find("K=2,") != std::string::npos
               && lz_p4_256k.stdout_text().find(", ht3_bits=15 (ht3=256 KiB)") != std::string::npos);

        const CmdResult lz_p3_def = run_blz(
            lz_exe, tmp_dir, {"-zstd", "-pass3", "-l3", "-d4k", "-h8k", "-w8", small_path.string()});
        assert(lz_p3_def.exit_code == 0
               && lz_p3_def.stdout_text().find("K=2,") != std::string::npos
               && lz_p3_def.stdout_text().find(", ht3_bits=14 (ht3=128 KiB)") != std::string::npos);

        const CmdResult lz_p3_w16 = run_blz(
            lz_exe, tmp_dir, {"-zstd", "-pass3", "-l3", "-d4k", "-h8k", "-w16", small_path.string()});
        assert(lz_p3_w16.exit_code == 0 && lz_p3_w16.stdout_text().find("K=3,") != std::string::npos);

        const CmdResult lz_def_w8 = run_blz(
            lz_exe, tmp_dir, {"-deflate", "-pass3", "-d4k", "-h8k", "-w8", small_path.string()});
        assert(lz_def_w8.exit_code == 0 && lz_def_w8.stdout_text().find("K=3,") != std::string::npos);

        const CmdResult lz_def_l3 = run_blz(
            lz_exe, tmp_dir, {"-deflate", "-pass4", "-l3", "-d4k", "-h8k", "-w8", small_path.string()});
        assert(lz_def_l3.exit_code == 0
               && lz_def_l3.stdout_text().find("K=3,") != std::string::npos
               && lz_def_l3.stdout_text().find("p1_pref=2,") != std::string::npos
               && lz_def_l3.stdout_text().find(", ht3_bits=13 (ht3=64 KiB)") != std::string::npos);

        const CmdResult lz_def_l3_256k = run_blz(
            lz_exe, tmp_dir, {"-deflate", "-pass3", "-l3", "-d4k", "-h8k", "-w8", "-ht3", "256k", small_path.string()});
        assert(lz_def_l3_256k.exit_code == 0
               && lz_def_l3_256k.stdout_text().find(", ht3_bits=15 (ht3=256 KiB)") != std::string::npos);

        const CmdResult lz_def_k2 = run_blz(
            lz_exe, tmp_dir, {"-deflate", "-pass3", "-d4k", "-h8k", "-w8", "-k2", small_path.string()});
        assert(lz_def_k2.exit_code == 0 && lz_def_k2.stdout_text().find("K=2,") != std::string::npos);

        const std::vector<std::vector<std::string>> no_ht3_runs = {
            {"-zstd", "-pass1", "-l3", "-d4k", "-h8k", "-w8", small_path.string()},
            {"-zstd", "-pass2", "-l3", "-d4k", "-h8k", "-w8", small_path.string()},
            {"-zstd", "-pass4", "-l4", "-d4k", "-h8k", "-w8", small_path.string()},
            {"-zstd", "-pass4", "-l5", "-d4k", "-h8k", "-w8", small_path.string()},
            {"-deflate", "-pass1", "-l3", "-d4k", "-h8k", "-w8", small_path.string()},
            {"-deflate", "-pass2", "-l3", "-d4k", "-h8k", "-w8", small_path.string()},
            {"-deflate", "-pass4", "-d4k", "-h8k", "-w8", small_path.string()},
            {"-deflate", "-pass4", "-ht3", "64k", "-d4k", "-h8k", "-w8", small_path.string()},
            {"-deflate", "-pass4", "-l5", "-d4k", "-h8k", "-w8", small_path.string()},
        };
        for (const auto& args : no_ht3_runs) {
            const CmdResult r = run_blz(lz_exe, tmp_dir, args);
            assert(r.exit_code == 0 && r.stdout_text().find("ht3_bits=") == std::string::npos);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    assert(argc >= 2 && argv[1] != nullptr && argv[1][0] != '\0');
    const fs::path blz_exe(argv[1]);
    ScopedEnvVar   clear_nbthreads("BLZ_NBTHREADS", nullptr);

    test_cli_benchmark(blz_exe);
    test_cli_unicode_paths(blz_exe);
    if (argc >= 3 && argv[2] != nullptr && argv[2][0] != '\0') {
        test_cli_parity_with_lz(blz_exe, fs::path(argv[2]));
    }

    std::printf("test-blz-cli-bench-parity: all tests passed!\n");
    return 0;
}
