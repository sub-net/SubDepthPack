# SubDepthPack

**SubDepthPack** is a pure-Rust `#![no_std]` + `alloc` lossless SIMD codec for 16-bit RGB-D depth maps, thermal imagery, and LiDAR range frames.

- **Canonical repository:** <https://git.exil.es/algo/SubDepthPack>

## Overview

16-bit sensor range and thermal frames exhibit strong local spatial correlation, temporal continuity across sequential captures, and sparse invalid/no-return masks (such as zero-depth shadows or out-of-range pixels). SubDepthPack focuses on bit-exact lossless compression with low-latency decode:

- **Bit-exact 16-bit lossless round-trip** across depth, radiometric thermal, and range-image payloads.
- **Invalid-pixel mask separation** so missing returns do not corrupt spatial or temporal predictors.
- **SIMD-accelerated spatial/temporal decorrelation** and compact entropy coding designed for real-time robotics and edge pipelines.
- **Pure-Rust `#![no_std]` + `alloc` core** with zero C dependencies for embedded, native, and WebAssembly targets.

## Target Crate Structure

- **`sub-depthpack-core`** (`sub_depthpack_core`): `#![no_std]` + `alloc` lossless 16-bit codec core with spatial/temporal predictors, mask handling, and SIMD decode/encode paths.
- **`sub-depthpack-cli`** (`sub-depthpack`): command-line tool for packing, unpacking, bit-exact verification, and throughput benchmarking.
- **`sub-depthpack-ffi`** (`libsub_depthpack`): panic-safe C99 FFI (`cdylib` + `staticlib` + `rlib`) with C header and `pkg-config` metadata.
- **`sub-depthpack-wasm`** (`sub_depthpack_wasm`): `wasm-bindgen` decoder and encoder backed by the `#![no_std]` core.

## Status

Initial repository bootstrap. Codec specification and crate implementation are in progress.

## License

MIT — see [LICENSE](LICENSE).
