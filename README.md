# SubDepthPack

**SubDepthPack** is a pure-Rust `#![no_std]` + `alloc` lossless (and optional bounded-quantization) codec for 16-bit RGB-D depth frames, 16-bit radiometric thermal frames, and multi-line LiDAR range scan sequences.

- **Canonical repository:** <https://git.exil.es/algo/SubDepthPack>
- **GitHub mirror:** <https://github.com/sub-net/SubDepthPack> · **All Sub-Net OSS:** <https://github.com/sub-net>
- **Container format:** `SDP1` (little-endian wire integers, CRC32C-checked header, metric/SI scale metadata)

## Pipeline (`SDP1`)

1. **Optional range pre-quantization:** `quant_step = 1` gives strictly bit-exact `u16` round-trip. `quant_step = P_q > 1` applies uniform quantization (`|v - v_hat| <= P_q / 2`) while preserving invalid pixels exactly.
2. **Zero-bitmask separation:** Invalid or no-return samples (`zero_value`, default `0`) move into a packed LSB-first bitmask before prediction so sky and shadow holes never inject gradient spikes.
3. **Adaptive I/P-scan temporal prediction:** Sequence P-frames select intra or temporal prediction per scanline by minimum sum of absolute residuals (SAR).
4. **Selectable spatial predictors:**
   - `HORIZ_DELTA`: scanline delta between valid neighbors, suited to spinning LiDAR range scans (`128x1024`).
   - `MED_2D`: JPEG-LS / LOCO-I 2D Median Edge Detector with masked-neighbor fallback, suited to RGB-D depth and radiometric thermal frames.
5. **ZigZag + dual entropy backends:**
   - `SIMD_PFOR`: 128-element 4-lane vertical BP128 bit-packing with patched exceptions for high-throughput scan decode.
   - `RECOIL_RANS`: 8-way and 4-way interleaved 11-bit tANS/FSE over 80 symbol classes plus raw extra bits. Keeps v0.1.0 and v0.2.0 decode support.

## Spatial Orientation

Buffers are row-major `u16` slices indexed as `pixels[row * width + col]`. The origin sits at the top-left corner (`row = 0` top scanline, `col = 0` leftmost column). Encode and decode preserve this orientation without flips or transposes.

## Crates

| Crate | Purpose |
|---|---|
| `crates/sub-depthpack-core` | `#![no_std]` + `alloc` codec core (zero `unsafe` by default, `decode_frame_into` and `decode_all_into` buffer reuse, optional `simd` feature for x86_64, AArch64 and WASM SIMD128) |
| `crates/sub-depthpack-cli` | `sub-depthpack` binary (`pack`, `unpack`, `info`, `verify`, `measure`) |
| `crates/sub-depthpack-ffi` | Panic-safe C99 ABI (`libsub_depthpack.so.0`, header `include/sub_depthpack.h`, `sub-depthpack.pc.in`) |
| `crates/sub-depthpack-wasm` | `wasm-bindgen` encoder, decoder, and header reader for `wasm32-unknown-unknown` |
| `crates/sub-depthpack-wgpu` | Portable `wgpu` WGSL GPU decoder for `SIMD_PFOR + HORIZ_DELTA` and 3D point-cloud unprojection (`depth_to_points.wgsl`) |

For hosted core builds, enable `simd,std` for runtime CPU detection. The CLI and C library select this combination with their `simd` feature. Without `std`, the core uses only the target features enabled at compile time. WASM SIMD128 requires both `simd` and `-C target-feature=+simd128`.

## CLI Examples

```bash
# Pack a 640x480 16-bit depth frame with 2D MED + Recoil rANS
sub-depthpack pack --width 640 --height 480 --channel depth --predictor med2d --backend rans frame.raw frame.sdp

# Inspect header and per-frame sizes
sub-depthpack info frame.sdp

# Unpack back to raw little-endian u16
sub-depthpack unpack frame.sdp restored.raw

# Verify bit-exact round-trip
sub-depthpack verify frame.sdp

# Run synthetic compression and throughput benchmarks
sub-depthpack measure
```

## Debian Packaging

`packaging/build-debs.sh` packages `sub-depthpack`, `libsubdepthpack0`, and `libsubdepthpack-dev` together with `SHA256SUMS`.

## References

- Jiffy lossless SIMD LiDAR scan compression: `arXiv:2209.08196`
- Recoil parallel interleaved rANS decoding: `arXiv:2306.12141`

## License

MITNC-1.1 — see [LICENSE](LICENSE).
