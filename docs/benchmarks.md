# Geometry workflow benchmark

```bash
uv sync --locked
uv run --no-sync python benchmarks/benchmark.py --width 4096 --height 2048 --iterations 5
uv run --no-sync python benchmarks/benchmark.py --width 8192 --height 4096 --view-size 640 --iterations 5
```

The script runs on Windows, Linux, and macOS. It reports runtime versions, platform,
CPU count, input/view dimensions, view count, cached map bytes, process peak resident
memory, and observed p50/p95 timings after warmup.

The full-panorama measurement sequentially extracts every coverage view, letterboxes
each one, maps a point and synthetic box, and renders the resulting spherical
boundary into the panorama. Only one view is retained at a time. Inputs are already
decoded. Decoding, model inference, NMS, disk I/O, and encoding are excluded.

Use `--output report.json` to retain a result. These measurements describe the
specified hardware and workload. They do not establish detector accuracy or a
real-time throughput guarantee. A five-iteration p95 is a small-sample observation.
Measure the consuming application's complete pipeline before choosing view size,
overlap, sampling, or concurrency.

The earlier conversion/tensor measurements were removed with the broader API.

## Geometry regression checks

Use the [regression benchmark](../benchmarks/regressions.py) with the image extra
and the two public photos from the [validation guide](validation.md).

```bash
uv sync --locked --extra image
uv run --no-sync python scripts/fetch_test_data.py
uv run --no-sync python benchmarks/regressions.py --iterations 3 --output benchmark-results.json
```

The script measures 24 cached 640-square views with identity letterboxing,
counts coordinate builds for two passes over 24 1024-square views, and times
1024 × 512 cross reconstruction with zero, one and three multi-face boxes.
Compare the SHA-256 values between runs to check the resulting pixels and
polygon vertices. Use the same sampler and fixture in both runs.

The overlap check compares 8 × 8 boxes shifted by zero, two and four pixels
at 400 positions in a 640 × 640 view. Each decision compares solid-angle IoU
against 0.5 using an independent analytic reference. The remaining checks count
stray strokes inside both pole caps and JSON encoding failures for NumPy scalars.
These checks measure geometry and persistence. Detector quality requires labeled data.

## Historical Windows run

[The saved report](benchmark-cpu.json) uses Python 3.12.13, NumPy 2.5.4, a
4096 by 2048 uint8 RGB input, and 24 views of 320 by 320 pixels. The environment
reports 16 logical CPUs. Five iterations followed warmup.

| Operation | p50 | p95 |
|---|---:|---:|
| Build one coordinate map | 31.4 ms | 33.4 ms |
| Extract one cached view | 29.4 ms | 30.8 ms |
| Complete panorama geometry workflow | 1,851.6 ms | 1,950.0 ms |

Cached maps occupied 22.0 MiB and process peak resident memory was 95.6 MiB.
The full workflow measurement includes preprocessing and mapping, as described
above. It excludes model inference. This configuration is intended for offline
processing; the measurements do not support a real-time claim.
