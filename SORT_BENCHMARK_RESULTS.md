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
| Hygon BW | Hygon HCU BW (`gfx936`) | 80 | 2.4.1+das.opt1.dtk25041 | FlagTree Triton 3.6.0 (`triton.experimental.tle`) | DTK 25.04.1 / HIP 6.3.25211 | `8fdc69ea99e` | 2026-12-23 |
| MetaX C550 | MetaX C550 | 104 | `2.10.0+metax3.8.1.0` | Triton `3.6.0` / FlagTree `0.7.0+metax3.6` | MX-SMI `2.3.4` / Kernel `3.10.14` / MACA `3.8.1.3` | `8fdc69ea99e` | 2026-12-23 |
| MThreads S5000 | MTT S5000 (81,829 MiB) | 60 | `2.9.1+musa5.2.0` / `torch_musa 2.9.1+a18d871` | Triton `3.6.0` / FlagTree `0.7.0+mthreads3.6` | MUSA toolkit/runtime `5.2.0` / `torchada 0.1.112` | `8fdc69ea99e` | 2026-12-23 |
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
| Hygon BW | 90 | 1.004× | 15.970× | 3.661× | 90 / 90 |
| MetaX C550 | 90 | 1.621× | 21.410× | 5.702× | 90 / 90 |
| MThreads S5000 | 90 | 0.633× | 191.130× | 2.507× | 86 / 90 |
| PPU ZW810E | 90 | 1.131× | 7.535× | 2.519× | 90 / 90 |

### Kernel (`--mode kernel`)

| Platform | Measurements | Min | Max | Geometric mean | Speedup ≥ 0.95× |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hygon BW | 90 | 0.864× | 6.582× | 2.002× | 82 / 90 |
| MetaX C550 | 90 | 1.681× | 5.391× | 3.235× | 90 / 90 |
| MThreads S5000 | 90 | 0.641× | 157.635× | 2.409× | 88 / 90 |
| PPU ZW810E | 90 | 1.105× | 5.227× | 2.236× | 90 / 90 |

## Detailed Results

### Hygon BW

#### Summary

| Mode | Operator | Measurements | Min | Max | Geometric mean | Speedup ≥ 0.95× |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `cudagraph` | `sort` | 45 | 1.004× | 15.032× | 3.603× | 45 / 45 |
| `cudagraph` | `sort_stable` | 45 | 1.007× | 15.970× | 3.720× | 45 / 45 |
| `cudagraph` | both | 90 | 1.004× | 15.970× | 3.661× | 90 / 90 |
| `kernel` | `sort` | 45 | 0.864× | 6.582× | 2.006× | 40 / 45 |
| `kernel` | `sort_stable` | 45 | 0.883× | 6.121× | 1.998× | 42 / 45 |
| `kernel` | both | 90 | 0.864× | 6.582× | 2.002× | 82 / 90 |

<details>
<summary>Per-shape speedup tables</summary>

**CUDA Graph — `sort`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | 11.155× | 12.916× | 10.940× | 12.978× | 10.812× |
| `(256, 256)` | 10.980× | 13.944× | 10.571× | 15.032× | 10.570× |
| `(1024, 1024)` | 2.411× | 3.677× | 2.351× | 4.076× | 2.237× |
| `(4096, 4096)` | 3.624× | 3.324× | 3.468× | 3.774× | 3.412× |
| `(1024, 65536)` | 1.864× | 2.390× | 1.951× | 2.482× | 2.010× |
| `(1024, 1)` | 4.073× | 4.609× | 4.080× | 4.555× | 4.609× |
| `(1024, 512)` | 4.423× | 7.178× | 4.284× | 8.189× | 4.280× |
| `(16, 131072)` | 1.450× | 1.066× | 1.302× | 1.063× | 1.264× |
| `(8, 262144)` | 1.401× | 1.004× | 1.243× | 1.007× | 1.220× |

**CUDA Graph — `sort_stable`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | 11.614× | 13.603× | 11.445× | 13.599× | 11.277× |
| `(256, 256)` | 13.911× | 14.178× | 10.680× | 15.288× | 10.701× |
| `(1024, 1024)` | 2.414× | 3.688× | 2.354× | 4.081× | 2.244× |
| `(4096, 4096)` | 3.608× | 3.309× | 3.490× | 3.922× | 3.450× |
| `(1024, 65536)` | 1.862× | 2.390× | 1.950× | 2.483× | 2.009× |
| `(1024, 1)` | 4.752× | 4.296× | 4.264× | 4.719× | 4.752× |
| `(1024, 512)` | 4.433× | 7.225× | 4.303× | 15.970× | 4.284× |
| `(16, 131072)` | 1.440× | 1.070× | 1.302× | 1.064× | 1.262× |
| `(8, 262144)` | 1.388× | 1.008× | 1.249× | 1.007× | 1.217× |

**Kernel — `sort`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | 0.989× | 1.117× | 0.944× | 1.062× | 1.015× |
| `(256, 256)` | 2.050× | 2.594× | 1.826× | 2.614× | 2.095× |
| `(1024, 1024)` | 3.714× | 3.600× | 3.391× | 3.887× | 3.626× |
| `(4096, 4096)` | 3.586× | 3.306× | 3.455× | 3.781× | 3.416× |
| `(1024, 65536)` | 1.866× | 2.389× | 1.952× | 2.483× | 2.010× |
| `(1024, 1)` | 2.400× | 1.682× | 1.479× | 1.964× | 1.466× |
| `(1024, 512)` | 4.428× | 5.442× | 3.786× | 6.582× | 3.383× |
| `(16, 131072)` | 1.266× | 0.875× | 1.078× | 0.943× | 1.084× |
| `(8, 262144)` | 1.199× | 0.864× | 1.052× | 0.935× | 1.051× |

**Kernel — `sort_stable`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | 1.025× | 1.161× | 1.029× | 1.157× | 1.036× |
| `(256, 256)` | 1.956× | 2.388× | 1.949× | 2.749× | 1.952× |
| `(1024, 1024)` | 3.711× | 3.589× | 3.394× | 3.893× | 3.623× |
| `(4096, 4096)` | 3.550× | 3.300× | 3.450× | 3.757× | 3.409× |
| `(1024, 65536)` | 1.866× | 2.394× | 1.951× | 2.487× | 2.018× |
| `(1024, 1)` | 1.770× | 1.636× | 1.612× | 1.636× | 1.549× |
| `(1024, 512)` | 3.889× | 5.300× | 3.821× | 6.121× | 3.905× |
| `(16, 131072)` | 1.252× | 0.901× | 1.094× | 0.968× | 1.083× |
| `(8, 262144)` | 1.192× | 0.883× | 1.067× | 0.949× | 1.050× |

</details>

#### Raw output and notes

- CUDA Graph JSON/log: 按 dtype 分别重跑，`/tmp/sort_cudagraph_rerun_{int16,int32,float16,float32,bfloat16}.json` 及同名 `.log`（每个 dtype 均为 `2 passed`）。
- Kernel JSON/log: `/tmp/sort_kernel_run1.json`、`/tmp/sort_kernel_run1.log`（`2 passed in 398.43s`，90 组全部成功）。
- Reruns / outliers / non-contiguous checks:
  - 首次 CUDA Graph 全量运行中部分 shape 的 PyTorch 基线出现瞬时偏高噪声，因此按 dtype 重跑；上表采用重跑结果。
  - `float32 sort_stable (1024, 512)` 的 Torch CUDA Graph 基线约 `0.492 ms`（FlagGems `0.0308 ms`，`15.970×`）；两次 `float32` 重跑均复现，保留实测值并作为异常项记录。同 shape 的 `sort` 基线约 `0.253 ms`（FlagGems `0.0309 ms`，`8.189×`）。
  - Kernel 模式低于 `0.95×` 的 8 项：`sort` INT32 `(8, 262144)` `0.864×`、INT32 `(16, 131072)` `0.875×`、FP32 `(8, 262144)` `0.935×`、FP32 `(16, 131072)` `0.943×`、FP16 `(64, 64)` `0.944×`；`sort_stable` INT32 `(8, 262144)` `0.883×`、INT32 `(16, 131072)` `0.901×`、FP32 `(8, 262144)` `0.949×`。
  - 非连续输入检查：FP32 `(1024, 32768)`、stride `(65536, 2)` 下，`sort` 和 `sort_stable` 的值与索引均与 `torch.sort` 一致；`sort` 为 `14.0958 ms` vs `5.2866 ms`（`2.666×`），`sort_stable` 为 `14.1258 ms` vs `5.2813 ms`（`2.675×`）。
  - Tested `benchmark/sort` HEAD `57aba3fde1` (executable code identical to base commit `8fdc69ea99e`).

### MetaX C550

#### Summary

| Mode | Operator | Measurements | Min | Max | Geometric mean | Speedup ≥ 0.95× |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `cudagraph` | `sort` | 45 | 1.649× | 21.234× | 5.702× | 45 / 45 |
| `cudagraph` | `sort_stable` | 45 | 1.621× | 21.410× | 5.703× | 45 / 45 |
| `cudagraph` | both | 90 | 1.621× | 21.410× | 5.702× | 90 / 90 |
| `kernel` | `sort` | 45 | 1.699× | 5.370× | 3.233× | 45 / 45 |
| `kernel` | `sort_stable` | 45 | 1.681× | 5.391× | 3.237× | 45 / 45 |
| `kernel` | both | 90 | 1.681× | 5.391× | 3.235× | 90 / 90 |

<details>
<summary>Per-shape speedup tables</summary>

**CUDA Graph — `sort`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | 10.324× | 13.377× | 10.592× | 12.806× | 10.476× |
| `(256, 256)` | 16.069× | 21.216× | 15.919× | 21.234× | 15.394× |
| `(1024, 1024)` | 4.573× | 3.201× | 4.355× | 3.170× | 4.312× |
| `(4096, 4096)` | 5.169× | 4.165× | 4.854× | 4.163× | 4.856× |
| `(1024, 65536)` | 3.829× | 4.511× | 3.133× | 3.881× | 2.741× |
| `(1024, 1)` | 16.434× | 16.081× | 16.287× | 15.958× | 16.267× |
| `(1024, 512)` | 8.198× | 7.510× | 7.929× | 7.482× | 7.811× |
| `(16, 131072)` | 1.960× | 2.149× | 2.189× | 2.018× | 2.253× |
| `(8, 262144)` | 1.649× | 1.941× | 1.890× | 1.824× | 1.925× |

**CUDA Graph — `sort_stable`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | 10.371× | 13.604× | 10.679× | 12.871× | 10.467× |
| `(256, 256)` | 16.055× | 21.410× | 15.909× | 21.222× | 15.391× |
| `(1024, 1024)` | 4.562× | 3.198× | 4.366× | 3.158× | 4.309× |
| `(4096, 4096)` | 5.173× | 4.164× | 4.851× | 4.160× | 4.848× |
| `(1024, 65536)` | 3.839× | 4.510× | 3.138× | 3.875× | 2.744× |
| `(1024, 1)` | 16.496× | 16.118× | 16.346× | 15.962× | 16.333× |
| `(1024, 512)` | 8.177× | 7.541× | 7.892× | 7.428× | 7.837× |
| `(16, 131072)` | 1.777× | 2.348× | 2.288× | 1.898× | 2.183× |
| `(8, 262144)` | 1.621× | 2.125× | 1.985× | 1.715× | 1.863× |

**Kernel — `sort`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | 3.469× | 3.903× | 3.581× | 3.857× | 3.492× |
| `(256, 256)` | 4.500× | 5.187× | 4.408× | 5.158× | 4.394× |
| `(1024, 1024)` | 3.482× | 2.726× | 3.378× | 2.706× | 3.365× |
| `(4096, 4096)` | 5.102× | 4.123× | 4.795× | 4.123× | 4.788× |
| `(1024, 65536)` | 3.818× | 4.515× | 3.126× | 3.866× | 2.735× |
| `(1024, 1)` | 2.130× | 2.148× | 2.055× | 1.983× | 2.091× |
| `(1024, 512)` | 4.658× | 5.370× | 4.566× | 5.331× | 4.525× |
| `(16, 131072)` | 1.931× | 2.170× | 2.567× | 2.001× | 2.518× |
| `(8, 262144)` | 1.699× | 1.973× | 2.242× | 1.807× | 2.157× |

**Kernel — `sort_stable`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | 3.548× | 3.903× | 3.548× | 3.919× | 3.492× |
| `(256, 256)` | 4.514× | 5.173× | 4.380× | 5.132× | 4.366× |
| `(1024, 1024)` | 3.482× | 2.721× | 3.378× | 2.706× | 3.365× |
| `(4096, 4096)` | 5.108× | 4.122× | 4.790× | 4.115× | 4.785× |
| `(1024, 65536)` | 3.825× | 4.510× | 3.128× | 3.879× | 2.735× |
| `(1024, 1)` | 2.073× | 2.093× | 2.073× | 2.132× | 2.093× |
| `(1024, 512)` | 4.658× | 5.391× | 4.579× | 5.313× | 4.525× |
| `(16, 131072)` | 1.953× | 2.168× | 2.570× | 2.007× | 2.515× |
| `(8, 262144)` | 1.681× | 1.969× | 2.236× | 1.824× | 2.152× |

</details>

#### Raw output and notes

- CUDA Graph JSON/log: full 90-case capture via `python -m pytest -s -q benchmark/test_sort.py --mode cudagraph --record json --output sort_cudagraph.json` (`2 passed in 293.48s`).
- Kernel JSON/log: full 90-case capture via `python -m pytest -s -q benchmark/test_sort.py --mode kernel --record json --output sort_kernel.json` (`2 passed in 158.84s`).
- Reruns / outliers / non-contiguous checks: no reruns or outliers; both modes retained as measured. `tests/test_sort.py`: `712 passed, 16 skipped` in 506.01s (includes non-contiguous, signed-zero and NaN/radix checks). Tested `benchmark/sort` HEAD `57aba3fde1` (executable code identical to base commit `8fdc69ea99e`).

### MThreads S5000

#### Summary

| Mode | Operator | Measurements | Min | Max | Geometric mean | Speedup ≥ 0.95× |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `cudagraph` | `sort` | 45 | 0.979× | 3.034× | 1.676× | 45 / 45 |
| `cudagraph` | `sort_stable` | 45 | 0.633× | 191.130× | 3.750× | 41 / 45 |
| `cudagraph` | both | 90 | 0.633× | 191.130× | 2.507× | 86 / 90 |
| `kernel` | `sort` | 45 | 0.957× | 3.800× | 1.616× | 45 / 45 |
| `kernel` | `sort_stable` | 45 | 0.641× | 157.635× | 3.591× | 43 / 45 |
| `kernel` | both | 90 | 0.641× | 157.635× | 2.409× | 88 / 90 |

<details>
<summary>Per-shape speedup tables</summary>

**CUDA Graph — `sort`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | 2.697× | 1.900× | 2.561× | 2.067× | 2.974× |
| `(256, 256)` | 2.152× | 2.766× | 2.134× | 3.034× | 2.403× |
| `(1024, 1024)` | 2.170× | 1.481× | 2.101× | 1.599× | 2.290× |
| `(4096, 4096)` | 1.788× | 1.602× | 1.453× | 1.592× | 1.438× |
| `(1024, 65536)` | 1.200× | 1.518× | 1.019× | 1.427× | 1.055× |
| `(1024, 1)` | 1.656× | 1.792× | 1.588× | 1.660× | 1.630× |
| `(1024, 512)` | 2.817× | 2.586× | 2.677× | 2.766× | 2.970× |
| `(16, 131072)` | 1.059× | 1.022× | 1.035× | 1.036× | 1.044× |
| `(8, 262144)` | 1.025× | 0.990× | 1.006× | 0.979× | 1.013× |

**CUDA Graph — `sort_stable`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | 6.117× | 7.911× | 6.112× | 7.949× | 8.116× |
| `(256, 256)` | 5.635× | 13.645× | 5.631× | 13.753× | 7.577× |
| `(1024, 1024)` | 1.974× | 2.498× | 1.945× | 2.508× | 0.692× |
| `(4096, 4096)` | 1.790× | 1.601× | 1.449× | 1.600× | 0.633× |
| `(1024, 65536)` | 1.248× | 1.565× | 1.045× | 1.487× | 1.076× |
| `(1024, 1)` | 95.872× | 189.189× | 93.973× | 191.130× | 94.212× |
| `(1024, 512)` | 5.241× | 8.912× | 4.988× | 8.863× | 5.223× |
| `(16, 131072)` | 1.059× | 1.020× | 1.036× | 1.035× | 0.934× |
| `(8, 262144)` | 1.025× | 0.998× | 1.004× | 0.999× | 0.934× |

**Kernel — `sort`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | 3.800× | 1.885× | 2.578× | 2.090× | 2.948× |
| `(256, 256)` | 2.227× | 2.760× | 2.164× | 3.047× | 2.435× |
| `(1024, 1024)` | 1.626× | 1.318× | 1.585× | 1.421× | 1.728× |
| `(4096, 4096)` | 1.801× | 1.582× | 1.455× | 1.568× | 1.441× |
| `(1024, 65536)` | 1.225× | 1.511× | 1.011× | 1.433× | 1.028× |
| `(1024, 1)` | 1.677× | 1.540× | 1.680× | 1.516× | 1.750× |
| `(1024, 512)` | 2.372× | 2.579× | 2.251× | 2.749× | 2.523× |
| `(16, 131072)` | 0.982× | 1.015× | 0.997× | 1.009× | 1.009× |
| `(8, 262144)` | 0.957× | 0.989× | 0.970× | 0.988× | 0.982× |

**Kernel — `sort_stable`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | 6.912× | 8.770× | 6.658× | 8.687× | 9.550× |
| `(256, 256)` | 5.899× | 14.337× | 5.805× | 14.300× | 7.873× |
| `(1024, 1024)` | 1.495× | 2.253× | 1.488× | 2.250× | 0.670× |
| `(4096, 4096)` | 1.801× | 1.582× | 1.453× | 1.568× | 0.641× |
| `(1024, 65536)` | 1.215× | 1.538× | 1.016× | 1.429× | 1.022× |
| `(1024, 1)` | 66.680× | 157.524× | 79.413× | 157.635× | 68.699× |
| `(1024, 512)` | 4.460× | 9.017× | 4.316× | 8.872× | 5.149× |
| `(16, 131072)` | 0.984× | 1.009× | 0.994× | 1.008× | 0.961× |
| `(8, 262144)` | 0.957× | 0.991× | 0.972× | 0.988× | 0.955× |

</details>

#### Raw output and notes

- CUDA Graph JSON/log: `/tmp/mthreads_sort_cudagraph_benchmark_sort.json` and `/tmp/mthreads_sort_cudagraph_benchmark_sort.log` (90 records; pytest `2 passed in 247.66s`).
- Kernel JSON/log: `/tmp/mthreads_sort_kernel_benchmark_sort.json` and `/tmp/mthreads_sort_kernel_benchmark_sort.log` (90 records; pytest `2 passed in 183.44s`).
- MUSA Graph timing shim used: Yes (supplemental) — `benchmark/conftest.py::setup_once` imported `torchada 0.1.112` to provide CUDA-to-MUSA graph aliases. Its optional C++ ops failed to compile (`cmath` not found), but all 90 graph captures completed successfully. Benchmarked `benchmark/sort` @ `57aba3fde` (code base `8fdc69ea99e`).
- Reruns / outliers / non-contiguous checks: No reruns; results are reported as measured. BF16 `sort_stable` is the reproducible slowdown (kernel `(1024, 1024)` 0.670× and `(4096, 4096)` 0.641×; cudagraph 0.692× and 0.633×; `(16, 131072)` and `(8, 262144)` also measured 0.934× in cudagraph) because `_mthreads/ops/bf16_sort.py` routes stable BF16 requests to `stable_rows`. Non-contiguous FP32 `(1024, 32768)` with stride `(65536, 2)` matched native MUSA values, indices, gather and permutation checks (and CPU stable indices); kernel timings were `sort` 14.827 vs 10.315 ms (1.437×) and `sort_stable` 15.020 vs 10.338 ms (1.453×).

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
