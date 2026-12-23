### PR Category

Operator

### Type of Change

Performance Optimization

### Description

Optimizes `sort` and `sort_stable` on Hopper, MetaX, Hygon, MThreads and PPU. The backends use common sort kernels and key-handling utilities in `sort_impl.py` and `sort_utils.py`. Backend options and tuning select the row-sort, packed-merge or radix path for a given workload.

The refactor shares key encoding with `argsort`, preserves NaN payloads and signed zero when gathering sorted values, and uses the output index buffer as packed-key workspace where applicable. The singleton path copies values into a separate output. The stable test calls `flag_gems.sort_stable` directly.

### Issue

N/A

### Progress

- [ ] Code review complete.
- [x] H800 correctness and performance retested.
- [x] Hygon, MetaX, MThreads and PPU performance retested.

### Performance

Tested on December 6, 2026 with an NVIDIA H800 (132 SMs), PyTorch `2.11.0+cu130` and FlagTree/Triton `3.6.0`. Tested commit [`0d897005e`](https://github.com/flagos-ai/FlagGems/commit/0d897005eec67fab65eaf5fd3cb0a74f9a66fea7).

The four non-Hopper platforms (Hygon BW, MetaX C550, MThreads S5000 and PPU ZW810E) were refreshed on December 23, 2026 against base commit [`8fdc69ea99e`](https://github.com/flagos-ai/FlagGems/commit/8fdc69ea99edbeae4e8c5574dd03d753c8562e70). Full environments, raw-output notes, reruns, outliers and per-shape tables are in [SORT_BENCHMARK_RESULTS.md](https://github.com/Kafka-Hatsune/FlagGems/blob/38506149d18ec49d89a4b735588133ce3cc8ad98/SORT_BENCHMARK_RESULTS.md).

On H800, `tests/test_sort.py` finished with **702 passed, 24 skipped**. The shared `argsort` regression suite (`tests/test_argsort.py`) finished with **143 passed, 1 skipped**.

```bash
python -m pytest -q tests/test_sort.py
python -m pytest -q tests/test_argsort.py
python -m pytest -s -q benchmark/test_sort.py --mode cudagraph
python -m pytest -s -q benchmark/test_sort.py --mode kernel
```

Speedup is **PyTorch latency / FlagGems latency**. Each timing mode covers 9 shapes, 5 dtypes and both operators. All geometric means and threshold counts use full-precision benchmark values with equal weight per measurement.

MThreads CUDA Graph measurements use a supplemental `torchada` MUSA Graph timing shim and are included as supplemental results.

#### CUDA Graph (`--mode cudagraph`)

| Platform / operator | Measurements | Min | Max | Geometric mean | Speedup ≥ 0.95× |
| --- | ---: | ---: | ---: | ---: | ---: |
| H800 · `sort` | 45 | 0.974× | 7.349× | 2.503× | 45 / 45 |
| H800 · `sort_stable` | 45 | 0.975× | 7.439× | 2.516× | 45 / 45 |
| **H800 · both operators** | 90 | 0.974× | 7.439× | 2.509× | 90 / 90 |
| Hygon BW | 90 | 1.004× | 15.970× | 3.661× | 90 / 90 |
| MetaX C550 | 90 | 1.621× | 21.410× | 5.702× | 90 / 90 |
| MThreads S5000 (supplemental MUSA Graph) | 90 | 0.633× | 191.130× | 2.507× | 86 / 90 |
| PPU ZW810E | 90 | 1.131× | 7.535× | 2.519× | 90 / 90 |

H800 met 0.95× on 90 of 90 measurements. The minimum was `sort`, FP32 `(4096, 4096)` (607.17 µs for PyTorch, 623.20 µs for FlagGems). A complete run on a second H800 reached 0.95× on 90/90 cases, with a 2.514× geometric mean.

<details>
<summary>H800 CUDA Graph — speedup vs. PyTorch</summary>

**`sort`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | 5.465× | 6.695× | 6.290× | 6.538× | 6.321× |
| `(256, 256)` | 7.183× | 6.488× | 7.349× | 7.305× | 7.339× |
| `(1024, 1024)` | 2.015× | 1.335× | 1.988× | 1.309× | 1.949× |
| `(4096, 4096)` | 1.392× | 0.991× | 1.346× | 0.974× | 1.321× |
| `(1024, 65536)` | 1.476× | 1.446× | 1.392× | 1.413× | 1.380× |
| `(1024, 1)` | 5.431× | 5.484× | 5.506× | 5.465× | 5.545× |
| `(1024, 512)` | 3.807× | 3.043× | 3.733× | 2.992× | 3.695× |
| `(16, 131072)` | 1.028× | 1.747× | 1.102× | 1.658× | 1.144× |
| `(8, 262144)` | 1.003× | 1.595× | 1.074× | 1.511× | 1.113× |

**`sort_stable`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | 6.458× | 6.763× | 6.412× | 6.514× | 6.146× |
| `(256, 256)` | 7.247× | 6.517× | 7.439× | 7.357× | 7.403× |
| `(1024, 1024)` | 2.014× | 1.339× | 1.969× | 1.312× | 1.939× |
| `(4096, 4096)` | 1.393× | 0.995× | 1.344× | 0.975× | 1.322× |
| `(1024, 65536)` | 1.476× | 1.446× | 1.392× | 1.413× | 1.379× |
| `(1024, 1)` | 5.548× | 5.534× | 5.563× | 5.513× | 5.549× |
| `(1024, 512)` | 3.821× | 3.054× | 3.724× | 2.997× | 3.684× |
| `(16, 131072)` | 1.018× | 1.746× | 1.102× | 1.657× | 1.141× |
| `(8, 262144)` | 0.999× | 1.593× | 1.079× | 1.512× | 1.114× |

</details>

#### Kernel (`--mode kernel`)

| Platform / operator | Measurements | Min | Max | Geometric mean | Speedup ≥ 0.95× |
| --- | ---: | ---: | ---: | ---: | ---: |
| H800 · `sort` | 45 | 0.304× | 2.661× | 1.372× | 38 / 45 |
| H800 · `sort_stable` | 45 | 0.713× | 2.492× | 1.390× | 39 / 45 |
| **H800 · both operators** | 90 | 0.304× | 2.661× | 1.381× | 77 / 90 |
| Hygon BW | 90 | 0.864× | 6.582× | 2.002× | 82 / 90 |
| MetaX C550 | 90 | 1.681× | 5.391× | 3.235× | 90 / 90 |
| MThreads S5000 | 90 | 0.641× | 157.635× | 2.409× | 88 / 90 |
| PPU ZW810E | 90 | 1.105× | 5.227× | 2.236× | 90 / 90 |

H800 met 0.95× on 77 of 90 measurements. The minimum was `sort`, INT16 `(64, 64)` (16.90 µs for PyTorch, 55.49 µs for FlagGems). A complete run on a second H800 reached 0.95× on 77/90 cases, with a 1.390× geometric mean.

The same 13 Kernel cases fell below 0.95× on both GPUs. Twelve were INT32 and FP32 at `(1024, 1024)`, `(16, 131072)` and `(8, 262144)` across both operators. The remaining case was INT16 `sort` at `(64, 64)`.

<details>
<summary>H800 Kernel — speedup vs. PyTorch</summary>

**`sort`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | 0.304× | 1.223× | 1.096× | 1.199× | 1.140× |
| `(256, 256)` | 1.620× | 2.006× | 1.616× | 1.982× | 1.650× |
| `(1024, 1024)` | 1.987× | 0.856× | 1.944× | 0.846× | 1.928× |
| `(4096, 4096)` | 1.384× | 0.991× | 1.341× | 0.969× | 1.312× |
| `(1024, 65536)` | 1.470× | 1.445× | 1.387× | 1.413× | 1.376× |
| `(1024, 1)` | 2.294× | 2.269× | 2.263× | 2.275× | 2.265× |
| `(1024, 512)` | 2.076× | 2.661× | 2.094× | 2.638× | 2.069× |
| `(16, 131072)` | 1.054× | 0.807× | 1.137× | 0.785× | 1.154× |
| `(8, 262144)` | 1.015× | 0.720× | 1.106× | 0.710× | 1.140× |

**`sort_stable`**

| Shape (M, N) | INT16 | INT32 | FP16 | FP32 | BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 64)` | 1.048× | 1.156× | 1.038× | 1.168× | 1.087× |
| `(256, 256)` | 1.532× | 1.822× | 1.554× | 2.008× | 1.674× |
| `(1024, 1024)` | 1.981× | 0.849× | 1.934× | 0.842× | 1.908× |
| `(4096, 4096)` | 1.377× | 0.991× | 1.332× | 0.970× | 1.308× |
| `(1024, 65536)` | 1.468× | 1.446× | 1.387× | 1.414× | 1.375× |
| `(1024, 1)` | 2.260× | 2.244× | 2.271× | 2.254× | 2.257× |
| `(1024, 512)` | 2.052× | 2.402× | 1.993× | 2.492× | 2.004× |
| `(16, 131072)` | 1.057× | 0.799× | 1.138× | 0.789× | 1.176× |
| `(8, 262144)` | 1.023× | 0.727× | 1.109× | 0.713× | 1.145× |

</details>
