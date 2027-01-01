// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <new>
#include <string>
#include <vector>

#include "bench.hpp"
#include "console.hpp"
#include "options.hpp"
#include "runner.hpp"
#include "signals.hpp"

int main(int argc, char** argv) {
    blz::cli::set_binary_stdio();

    blz::cli::Options opts;
    try {
#ifdef _WIN32
        std::vector<std::string> utf8_args;
        std::vector<char*>       utf8_argv;
        if (blz::cli::collect_utf8_args(utf8_args, utf8_argv)) {
            argc = static_cast<int>(utf8_args.size());
            argv = utf8_argv.data();
        }
#endif

        std::string err;
        if (!blz::cli::parse_args(argc, argv, opts, err)) {
            if (opts.verbosity >= 0) {
                blz::cli::utf8_fprintf(stderr, "blz: %s\n", err.c_str());
                blz::cli::utf8_fprintf(stderr, "Run 'blz -h' for usage.\n");
            }
            return EXIT_FAILURE;
        }

        const char* const prog = (argc > 0 && argv[0] != nullptr && argv[0][0] != '\0') ? argv[0] : "blz";
        switch (opts.action) {
            case blz::cli::Action::help_short:
                blz::cli::print_short_help(prog);
                return EXIT_SUCCESS;
            case blz::cli::Action::help_full:
                blz::cli::print_full_help(prog);
                return EXIT_SUCCESS;
            case blz::cli::Action::version:
                blz::cli::print_version(opts.verbosity);
                return EXIT_SUCCESS;
            case blz::cli::Action::show_cparams:
                return blz::cli::run_show_cparams(opts);
            case blz::cli::Action::benchmark:
                return blz::cli::run_benchmark(opts);
            case blz::cli::Action::compress: {
                const int rc  = blz::cli::run_compress(opts);
                const int sig = blz::cli::consume_interrupt_signal();
#if !defined(_WIN32) && (defined(__unix__) || defined(__APPLE__))
                if (sig != 0) {
                    (void)std::fflush(stderr);
                    (void)std::signal(sig, SIG_DFL);
                    (void)std::raise(sig);
                }
#else
                (void)sig;
#endif
                return rc;
            }
        }
        return EXIT_FAILURE;
    } catch (const std::bad_alloc&) {
        if (opts.verbosity >= 0) {
            std::fputs("blz: out of memory\n", stderr);
        }
        return EXIT_FAILURE;
    } catch (const std::exception& e) {
        if (opts.verbosity >= 0) {
            const char* const what = e.what();
            std::fprintf(stderr, "blz: %s\n",
                         (what != nullptr && what[0] != '\0') ? what : "unexpected error");
        }
        return EXIT_FAILURE;
    }
}
