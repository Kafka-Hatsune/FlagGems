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
| PPU ZW810E | TBD | TBD | TBD | TBD | TBD | `8fdc69ea99e` | TBD |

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
| PPU ZW810E | 90 | | | | |

### Kernel (`--mode kernel`)

| Platform | Measurements | Min | Max | Geometric mean | Speedup ≥ 0.95× |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hygon BW | 90 | | | | |
| MetaX C550 | 90 | | | | |
| MThreads S5000 | 90 | | | | |
| PPU ZW810E | 90 | | | | |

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

## PR Description Update Checklist

- [ ] Fill the Environment table for all four platforms.
- [ ] Fill the CUDA Graph and Kernel PR summary tables.
- [ ] Fill the per-platform summary and per-shape tables, or attach the raw
  benchmark outputs.
- [ ] Record any reruns, outliers and supplemental timing notes.
- [ ] Update the Performance section of PR #8070 with the four refreshed rows.
- [ ] Update the Progress checklist in PR #8070.
