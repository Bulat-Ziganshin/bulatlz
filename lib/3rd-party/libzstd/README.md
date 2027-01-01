# Embedded `libzstd` Entropy Backend (BSD-3-Clause)

## License Selection Notice

The 29 verbatim upstream files under `upstream/` are extracted from
[`facebook/zstd`](https://github.com/facebook/zstd) (commit
`42aeb1f5b69030613df4f275109867b7733acac4`).

Upstream `zstd` (including `upstream/common/xxhash.h`) is dual-licensed under
both the **BSD-3-Clause** license and **GPL-2.0-only**, and its unmodified file
headers mention both options (`LICENSE` and `GPLv2`).

**`BulatLZ` explicitly selects the BSD-3-Clause license only** for the entire
`lib/3rd-party/libzstd/` directory (see [`LICENSE-zstd.txt`](LICENSE-zstd.txt)
and [`THIRD_PARTY_LICENSES.md`](../../../THIRD_PARTY_LICENSES.md)):

* `SPDX-License-Identifier: BSD-3-Clause` applies to all files in `upstream/`
  as well as the adapter files below.
* Where the unmodified headers in `upstream/` refer to *"the LICENSE file in
  the root directory of this source tree"*, that phrase refers to the upstream
  `facebook/zstd` BSD-3-Clause license preserved here as
  [`LICENSE-zstd.txt`](LICENSE-zstd.txt) — **not** to `BulatLZ`'s root MIT
  [`LICENSE`](../../../LICENSE).
* The GPLv2 option is **not** selected, and no GPLv2 `COPYING` file is included
  or applicable to this repository.

## Adapter Files

[`zstd_backend_c.h`](zstd_backend_c.h), [`zstd_backend_c.c`](zstd_backend_c.c),
and [`zstd_utils_c.c`](zstd_utils_c.c) adapt frame and block encoding logic from
`facebook/zstd` (`lib/compress/zstd_compress.c`) and compile the verbatim
entropy-encoding and XXH64 subset from `upstream/` with private `bzs_priv_*`
symbol isolation, exposing only the internal `bzs_*` interface (`zstd_utils_c.c`
is compiled without AVX2 flags so standalone frame-header and XXH64 helpers
remain ISA-independent). Because they derive from `facebook/zstd`, these adapter
files are likewise distributed under **BSD-3-Clause** (`LICENSE-zstd.txt`).
