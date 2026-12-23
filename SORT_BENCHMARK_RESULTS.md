# Sort / sort_stable Cross-Platform Benchmark Results

## Metadata

| Item | Value |
| --- | --- |
| PR | [#8070 [Hopper][Metax][PPU][Mthreads][Hygon] Optimize sort and sort_stable](https://github.com/flagos-ai/FlagGems/pull/8070) |
| Source branch | `hopper/sort` |
| Benchmark branch | `benchmark/sort` |
| Base commit | `8fdc69ea99edbeae4e8c5574dd03d753c8562e70` |
| Benchmark suite | `benchmark/test_sort.py` |
| Operators | `sort`, `sort_stable` |
| Shapes (9) | `(64, 64)`, `(256, 256)`, `(1024, 1024)`, `(4096, 4096)`, `(1024, 65536)`, `(1024, 1)`, `(1024, 512)`, `(16, 131072)`, `(8, 262144)` |
| Dtypes (5) | INT16, INT32, FP16, FP32, BF16 |
| Modes (2) | `cudagraph`, `kernel` |
| Measurements | 45 per operator, 90 per platform per mode |

This document records the refreshed performance results for the four non-Hopper
platforms: Hygon BW, MetaX C550, MThreads S5000 and PPU ZW810E. H800 is already
recorded in the PR description and is not part of this retest.

## Environment

Fill in the exact environment used for each new run.

| Platform | Device | SM count | PyTorch | Triton / FlagTree | Driver / runtime | Commit | Test date |
| --- | --- | ---: | --- | --- | --- | --- | --- |
| Hygon BW | TBD | TBD | TBD | TBD | TBD | `8fdc69ea99e` | TBD |
| MetaX C550 | TBD | TBD | TBD | TBD | TBD | `8fdc69ea99e` | TBD |
| MThreads S5000 | TBD | TBD | TBD | TBD | TBD | `8fdc69ea99e` | TBD |
| PPU ZW810E | PPU-ZW810E | 64 | 2.10.0 | Triton 3.6.0 / FlagTree 0.7.0+ppu3.6 | Driver 1.3.2-d7f5a2 / PPU SDK v2.1.0 (CUDA 13.0) | `8fdc69ea99e` | 2026-12-23 |

## Benchmark Protocol

Run both timing modes from the `benchmark/sort` branch on each platform:

```bash
python -m pytest -s -q benchmark/test_sort.py --mode cudagraph
python -m pytest -s -q benchmark/test_sort.py --mode kernel
```

Optional machine-readable capture for later verification or table generation:

```bash
python -m pytest -s -q benchmark/test_sort.py --mode cudagraph --record json --output sort_cudagraph.json
python -m pytest -s -q benchmark/test_sort.py --mode kernel --record json --output sort_kernel.json
```

Recording rules:

- Speedup is **PyTorch latency / FlagGems latency**.
- Each timing mode covers 9 shapes, 5 dtypes and both operators: 45 measurements
  for `sort`, 45 for `sort_stable`, and 90 combined per platform.
- Summary geometric means use full-precision benchmark values with equal weight
  per measurement; display individual speedups to three decimal places.
- Report `Speedup >= 0.95x` as a count out of the relevant measurement total.
- If a single row is noisy, rerun that dtype with `--dtypes <dtype>` (for
  example, `--dtypes float32`) and note the rerun and latency in the platform
  notes instead of silently replacing data.
- For MThreads Graph results, state whether the supplemental MUSA Graph timing
  shim was used; keep it labeled as supplemental if the PR description treats it
  that way.

## PR Summary Tables

### CUDA Graph (`--mode cudagraph`)

| Platform | Measurements | Min | Max | Geometric mean | Speedup ≥ 0.95× |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hygon BW | 90 | | | | |
| MetaX C550 | 90 | | | | |
| MThreads S5000 | 90 | | | | |
| PPU ZW810E | 90 | 1.131× | 7.535× | 2.519× | 90 / 90 |

### Kernel (`--mode kernel`)

| Platform | Measurements | Min | Max | Geometric mean | Speedup ≥ 0.95× |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hygon BW | 90 | | | | |
| MetaX C550 | 90 | | | | |
| MThreads S5000 | 90 | | | | |
| PPU ZW810E | 90 | 1.105× | 5.227× | 2.236× | 90 / 90 |

## Detailed Results

### Hygon BW

#### Summary

| Mode | Operator | Measurements | Min | Max | Geometric mean | Speedup ≥ 0.95× |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `cudagraph` | `sort` | 45 | | | | |
| `cudagraph` | `sort_stable` | 45 | | | | |
| `cudagraph` | both | 90 | | | | |
| `kernel` | `sort` | 45 | | | | |
| `kernel` | `sort_stable` | 45 | | | | |
| `kernel` | both | 90 | | | | |

<details>
<summary>Per-shape speedup tables</summary>

**CUDA Graph — `sort`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | | | | | |
| `(256, 256)` | | | | | |
| `(1024, 1024)` | | | | | |
| `(4096, 4096)` | | | | | |
| `(1024, 65536)` | | | | | |
| `(1024, 1)` | | | | | |
| `(1024, 512)` | | | | | |
| `(16, 131072)` | | | | | |
| `(8, 262144)` | | | | | |

**CUDA Graph — `sort_stable`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | | | | | |
| `(256, 256)` | | | | | |
| `(1024, 1024)` | | | | | |
| `(4096, 4096)` | | | | | |
| `(1024, 65536)` | | | | | |
| `(1024, 1)` | | | | | |
| `(1024, 512)` | | | | | |
| `(16, 131072)` | | | | | |
| `(8, 262144)` | | | | | |

**Kernel — `sort`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | | | | | |
| `(256, 256)` | | | | | |
| `(1024, 1024)` | | | | | |
| `(4096, 4096)` | | | | | |
| `(1024, 65536)` | | | | | |
| `(1024, 1)` | | | | | |
| `(1024, 512)` | | | | | |
| `(16, 131072)` | | | | | |
| `(8, 262144)` | | | | | |

**Kernel — `sort_stable`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | | | | | |
| `(256, 256)` | | | | | |
| `(1024, 1024)` | | | | | |
| `(4096, 4096)` | | | | | |
| `(1024, 65536)` | | | | | |
| `(1024, 1)` | | | | | |
| `(1024, 512)` | | | | | |
| `(16, 131072)` | | | | | |
| `(8, 262144)` | | | | | |

</details>

#### Raw output and notes

- CUDA Graph JSON/log: TBD
- Kernel JSON/log: TBD
- Reruns / outliers / non-contiguous checks: TBD

### MetaX C550

#### Summary

| Mode | Operator | Measurements | Min | Max | Geometric mean | Speedup ≥ 0.95× |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `cudagraph` | `sort` | 45 | | | | |
| `cudagraph` | `sort_stable` | 45 | | | | |
| `cudagraph` | both | 90 | | | | |
| `kernel` | `sort` | 45 | | | | |
| `kernel` | `sort_stable` | 45 | | | | |
| `kernel` | both | 90 | | | | |

<details>
<summary>Per-shape speedup tables</summary>

**CUDA Graph — `sort`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | | | | | |
| `(256, 256)` | | | | | |
| `(1024, 1024)` | | | | | |
| `(4096, 4096)` | | | | | |
| `(1024, 65536)` | | | | | |
| `(1024, 1)` | | | | | |
| `(1024, 512)` | | | | | |
| `(16, 131072)` | | | | | |
| `(8, 262144)` | | | | | |

**CUDA Graph — `sort_stable`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | | | | | |
| `(256, 256)` | | | | | |
| `(1024, 1024)` | | | | | |
| `(4096, 4096)` | | | | | |
| `(1024, 65536)` | | | | | |
| `(1024, 1)` | | | | | |
| `(1024, 512)` | | | | | |
| `(16, 131072)` | | | | | |
| `(8, 262144)` | | | | | |

**Kernel — `sort`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | | | | | |
| `(256, 256)` | | | | | |
| `(1024, 1024)` | | | | | |
| `(4096, 4096)` | | | | | |
| `(1024, 65536)` | | | | | |
| `(1024, 1)` | | | | | |
| `(1024, 512)` | | | | | |
| `(16, 131072)` | | | | | |
| `(8, 262144)` | | | | | |

**Kernel — `sort_stable`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | | | | | |
| `(256, 256)` | | | | | |
| `(1024, 1024)` | | | | | |
| `(4096, 4096)` | | | | | |
| `(1024, 65536)` | | | | | |
| `(1024, 1)` | | | | | |
| `(1024, 512)` | | | | | |
| `(16, 131072)` | | | | | |
| `(8, 262144)` | | | | | |

</details>

#### Raw output and notes

- CUDA Graph JSON/log: TBD
- Kernel JSON/log: TBD
- Reruns / outliers / non-contiguous checks: TBD

### MThreads S5000

#### Summary

| Mode | Operator | Measurements | Min | Max | Geometric mean | Speedup ≥ 0.95× |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `cudagraph` | `sort` | 45 | | | | |
| `cudagraph` | `sort_stable` | 45 | | | | |
| `cudagraph` | both | 90 | | | | |
| `kernel` | `sort` | 45 | | | | |
| `kernel` | `sort_stable` | 45 | | | | |
| `kernel` | both | 90 | | | | |

<details>
<summary>Per-shape speedup tables</summary>

**CUDA Graph — `sort`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | | | | | |
| `(256, 256)` | | | | | |
| `(1024, 1024)` | | | | | |
| `(4096, 4096)` | | | | | |
| `(1024, 65536)` | | | | | |
| `(1024, 1)` | | | | | |
| `(1024, 512)` | | | | | |
| `(16, 131072)` | | | | | |
| `(8, 262144)` | | | | | |

**CUDA Graph — `sort_stable`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | | | | | |
| `(256, 256)` | | | | | |
| `(1024, 1024)` | | | | | |
| `(4096, 4096)` | | | | | |
| `(1024, 65536)` | | | | | |
| `(1024, 1)` | | | | | |
| `(1024, 512)` | | | | | |
| `(16, 131072)` | | | | | |
| `(8, 262144)` | | | | | |

**Kernel — `sort`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | | | | | |
| `(256, 256)` | | | | | |
| `(1024, 1024)` | | | | | |
| `(4096, 4096)` | | | | | |
| `(1024, 65536)` | | | | | |
| `(1024, 1)` | | | | | |
| `(1024, 512)` | | | | | |
| `(16, 131072)` | | | | | |
| `(8, 262144)` | | | | | |

**Kernel — `sort_stable`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | | | | | |
| `(256, 256)` | | | | | |
| `(1024, 1024)` | | | | | |
| `(4096, 4096)` | | | | | |
| `(1024, 65536)` | | | | | |
| `(1024, 1)` | | | | | |
| `(1024, 512)` | | | | | |
| `(16, 131072)` | | | | | |
| `(8, 262144)` | | | | | |

</details>

#### Raw output and notes

- CUDA Graph JSON/log: TBD
- Kernel JSON/log: TBD
- MUSA Graph timing shim used: TBD
- Reruns / outliers / non-contiguous checks: TBD

### PPU ZW810E

#### Summary

| Mode | Operator | Measurements | Min | Max | Geometric mean | Speedup ≥ 0.95× |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `cudagraph` | `sort` | 45 | 1.133× | 7.520× | 2.518× | 45 / 45 |
| `cudagraph` | `sort_stable` | 45 | 1.131× | 7.535× | 2.520× | 45 / 45 |
| `cudagraph` | both | 90 | 1.131× | 7.535× | 2.519× | 90 / 90 |
| `kernel` | `sort` | 45 | 1.105× | 5.227× | 2.234× | 45 / 45 |
| `kernel` | `sort_stable` | 45 | 1.118× | 5.227× | 2.238× | 45 / 45 |
| `kernel` | both | 90 | 1.105× | 5.227× | 2.236× | 90 / 90 |

<details>
<summary>Per-shape speedup tables</summary>

**CUDA Graph — `sort`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | 5.638× | 6.491× | 5.100× | 6.265× | 5.436× |
| `(256, 256)` | 6.705× | 7.520× | 6.853× | 7.055× | 6.763× |
| `(1024, 1024)` | 2.199× | 1.642× | 2.096× | 1.595× | 2.052× |
| `(4096, 4096)` | 1.426× | 1.172× | 1.391× | 1.133× | 1.381× |
| `(1024, 65536)` | 1.254× | 1.375× | 1.210× | 1.347× | 1.199× |
| `(1024, 1)` | 4.113× | 4.127× | 4.148× | 3.629× | 4.046× |
| `(1024, 512)` | 4.157× | 3.419× | 3.987× | 3.289× | 3.973× |
| `(16, 131072)` | 1.547× | 1.303× | 1.624× | 1.332× | 1.718× |
| `(8, 262144)` | 1.533× | 1.191× | 1.631× | 1.214× | 1.696× |

**CUDA Graph — `sort_stable`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | 5.298× | 6.566× | 5.111× | 6.274× | 5.254× |
| `(256, 256)` | 6.712× | 7.535× | 6.824× | 7.074× | 6.764× |
| `(1024, 1024)` | 2.198× | 1.641× | 2.095× | 1.596× | 2.047× |
| `(4096, 4096)` | 1.431× | 1.172× | 1.389× | 1.131× | 1.380× |
| `(1024, 65536)` | 1.252× | 1.374× | 1.206× | 1.348× | 1.195× |
| `(1024, 1)` | 4.197× | 4.156× | 4.113× | 4.129× | 4.055× |
| `(1024, 512)` | 4.159× | 3.410× | 3.965× | 3.269× | 3.961× |
| `(16, 131072)` | 1.552× | 1.298× | 1.633× | 1.336× | 1.707× |
| `(8, 262144)` | 1.537× | 1.178× | 1.633× | 1.214× | 1.681× |

**Kernel — `sort`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | 4.300× | 4.728× | 4.363× | 4.804× | 4.627× |
| `(256, 256)` | 5.139× | 5.227× | 5.108× | 5.014× | 5.108× |
| `(1024, 1024)` | 1.623× | 1.592× | 1.549× | 1.561× | 1.529× |
| `(4096, 4096)` | 1.420× | 1.166× | 1.392× | 1.126× | 1.381× |
| `(1024, 65536)` | 1.258× | 1.374× | 1.213× | 1.344× | 1.201× |
| `(1024, 1)` | 4.225× | 3.739× | 3.778× | 3.739× | 4.250× |
| `(1024, 512)` | 3.070× | 3.088× | 3.023× | 3.000× | 2.977× |
| `(16, 131072)` | 1.484× | 1.219× | 1.577× | 1.239× | 1.644× |
| `(8, 262144)` | 1.452× | 1.105× | 1.560× | 1.134× | 1.601× |

**Kernel — `sort_stable`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | 4.275× | 4.728× | 4.653× | 4.804× | 4.627× |
| `(256, 256)` | 5.139× | 5.227× | 5.108× | 5.005× | 5.102× |
| `(1024, 1024)` | 1.615× | 1.589× | 1.565× | 1.557× | 1.531× |
| `(4096, 4096)` | 1.420× | 1.165× | 1.394× | 1.126× | 1.381× |
| `(1024, 65536)` | 1.258× | 1.376× | 1.209× | 1.346× | 1.203× |
| `(1024, 1)` | 4.250× | 3.739× | 3.778× | 3.739× | 4.250× |
| `(1024, 512)` | 3.057× | 3.075× | 3.018× | 2.998× | 2.974× |
| `(16, 131072)` | 1.484× | 1.226× | 1.579× | 1.241× | 1.645× |
| `(8, 262144)` | 1.452× | 1.118× | 1.560× | 1.136× | 1.599× |

</details>

#### Raw output and notes

- CUDA Graph JSON/log: Full 90-measurement run via `benchmark/test_sort.py --mode cudagraph --record json`; BF16 rerun via `--mode cudagraph --dtypes bfloat16 --record json`.
- Kernel JSON/log: Full 90-measurement run via `benchmark/test_sort.py --mode kernel --record json`.
- Reruns / outliers / non-contiguous checks: The original CUDA Graph run recorded BF16 `sort_stable` `(1024, 1)` at 2.262× (0.007387 ms PyTorch / 0.003266 ms FlagGems), an outlier versus the ~4.1× other dtypes. A `--dtypes bfloat16` rerun recorded 4.055× (0.006417 ms / 0.001583 ms); the CUDA Graph BF16 column uses that rerun. All 90/90 measurements in each mode met ≥ 0.95×. Runs used a single isolated PPU device (`CUDA_VISIBLE_DEVICES=0`).

## PR Description Update Checklist

- [ ] Fill the Environment table for all four platforms.
- [ ] Fill the CUDA Graph and Kernel PR summary tables.
- [ ] Fill the per-platform summary and per-shape tables, or attach the raw
  benchmark outputs.
- [ ] Record any reruns, outliers and supplemental timing notes.
- [ ] Update the Performance section of PR #8070 with the four refreshed rows.
- [ ] Update the Progress checklist in PR #8070.
