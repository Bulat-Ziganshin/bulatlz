# Third-Party Licenses

`BulatLZ` itself is licensed under the **MIT License** (see [`LICENSE`](LICENSE)).

The `libbulatlz` library and the `blz` / `lz` CLIs also embed permissive third-party source code
under `lib/3rd-party/`. Each third-party component remains under its original
license. Source and binary distributions of `BulatLZ` must retain the applicable
copyright notices, conditions, and disclaimers below (including the binary
attribution and non-endorsement conditions of the BSD-3-Clause license used for
`libzstd`).

## Summary

| Component | Path | Upstream Source | Selected License (SPDX) |
| :--- | :--- | :--- | :--- |
| `libdeflate` | [`lib/3rd-party/libdeflate/`](lib/3rd-party/libdeflate/LICENSE-libdeflate.txt) | `ebiggers/libdeflate` (`d9561232b4c1495e905b39640381e5ebd0e5275a`) | `MIT` |
| `libzstd` (incl. `xxHash`) | [`lib/3rd-party/libzstd/`](lib/3rd-party/libzstd/README.md) | `facebook/zstd` (`42aeb1f5b69030613df4f275109867b7733acac4`) | `BSD-3-Clause` *(selected from dual `BSD-3-Clause OR GPL-2.0-only`)* |
| `x86inc.asm` | [`lib/3rd-party/x86inc.asm`](lib/3rd-party/x86inc.asm) | `x264` project | `ISC` |

> **Note on optional test-only dependencies:** When building unit tests
> (`BULATLZ_BUILD_TESTS=ON`), CMake optionally links against system `zlib`
> (`Zlib` license) and system `libzstd` (`BSD-3-Clause`) for independent
> round-trip decompression checks. Neither system library is embedded into or
> required by `libbulatlz`, `blz`, or `lz`.

---

## 1. `libdeflate` (`MIT`)

* **Location:** `lib/3rd-party/libdeflate/` (`deflate_backend_c.h`, `deflate_backend_c.c`, [`LICENSE-libdeflate.txt`](lib/3rd-party/libdeflate/LICENSE-libdeflate.txt))
* **Upstream:** <https://github.com/ebiggers/libdeflate> (commit `d9561232b4c1495e905b39640381e5ebd0e5275a`)
* **SPDX-License-Identifier:** `MIT`

```text
Copyright 2016 Eric Biggers
Copyright 2024 Google LLC

Permission is hereby granted, free of charge, to any person
obtaining a copy of this software and associated documentation files
(the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of the Software,
and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS
BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. `libzstd` and `xxHash` (`BSD-3-Clause`)

* **Location:** `lib/3rd-party/libzstd/` (`upstream/`, `zstd_backend_c.h`, `zstd_backend_c.c`, `zstd_utils_c.c`, [`LICENSE-zstd.txt`](lib/3rd-party/libzstd/LICENSE-zstd.txt), [`README.md`](lib/3rd-party/libzstd/README.md))
* **Upstream:** <https://github.com/facebook/zstd> (commit `42aeb1f5b69030613df4f275109867b7733acac4`)
* **Copyright:**
  * `Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.`
  * `Copyright (c) Yann Collet - Meta Platforms, Inc` (`upstream/common/xxhash.h`)
* **SPDX-License-Identifier:** `BSD-3-Clause`
* **License selection:** Upstream `facebook/zstd` (including `upstream/common/xxhash.h`) is dual-licensed under `BSD-3-Clause OR GPL-2.0-only`. `BulatLZ` explicitly selects and redistributes these files (together with the derivative adapters `zstd_backend_c.{h,c}` and `zstd_utils_c.c`) solely under the **BSD-3-Clause** license; GPLv2 is **not** selected. Where unmodified headers under `upstream/` refer to *"the LICENSE file in the root directory of this source tree"*, that refers to upstream `facebook/zstd`'s BSD-3-Clause license preserved in [`lib/3rd-party/libzstd/LICENSE-zstd.txt`](lib/3rd-party/libzstd/LICENSE-zstd.txt) (reproduced below), **not** to `BulatLZ`'s root MIT [`LICENSE`](LICENSE).

```text
BSD License

For Zstandard software

Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

 * Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

 * Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

 * Neither the name Facebook, nor Meta, nor the names of its contributors may
   be used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

---

## 3. `x86inc.asm` (`ISC`)

* **Location:** [`lib/3rd-party/x86inc.asm`](lib/3rd-party/x86inc.asm)
* **Upstream:** `x264` project (<https://code.videolan.org/videolan/x264>, vendored via `VideoLAN/dav1d`, <https://code.videolan.org/videolan/dav1d>; officially licensed under ISC)
* **SPDX-License-Identifier:** `ISC`

```text
Copyright (C) 2005-2024 x264 project

Authors: Loren Merritt <lorenm@u.washington.edu>
         Henrik Gramner <henrik@gramner.com>
         Anton Mitrofanov <BugMaster@narod.ru>
         Fiona Glaser <fiona@x264.com>

Permission to use, copy, modify, and/or distribute this software for any
purpose with or without fee is hereby granted, provided that the above
copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
```
