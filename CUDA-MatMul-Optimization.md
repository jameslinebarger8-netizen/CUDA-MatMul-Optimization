# CUDA MatMul Optimization: A GPU Performance Engineering Worklog

Portfolio project for James Linebarger. AI-assisted starter implementation; GPU measurements and independent validation are pending.

## Objective
Compare a straightforward FP32 matrix multiplication kernel with a shared-memory tiled implementation and NVIDIA cuBLAS. Measure correctness, execution latency, GFLOP/s and relative speedup rather than assuming any particular performance target.

## Engineering worklog
1. Baseline: one thread computes one output element using global-memory reads.
2. Tiling: load 16x16 tiles into shared memory, synchronize threads and reuse operands within each block. Hypothesis: fewer redundant global reads improve throughput.
3. Reference: compare against cuBLAS SGEMM, using reversed operands to accommodate row-major storage.
4. Next experiments: register blocking, tile-size sweeps, vectorized loads and warp tiling. These are proposed, not implemented.

## Run
Requires an NVIDIA CUDA-capable GPU, CUDA Toolkit and cuBLAS.

```sh
nvcc -O3 benchmark.cu -lcublas -o benchmark
./benchmark 1024
./benchmark 2048
ncu --set full ./benchmark 1024
```

The benchmark uses CUDA events, warm-up iterations, 10 timed iterations, and compares each kernel against cuBLAS and sampled CPU dot products. Inputs are deterministic. Report GPU model, CUDA version, compiler flags and measured values.

| Kernel | Mean ms | GFLOP/s | Speedup vs baseline |
|---|---|---|---|
| Baseline | Pending | Pending | 1.0 |
| Shared-memory tiled | Pending | Pending | Pending |
| cuBLAS | Pending | Pending | Pending |

## Interpretation
Throughput = 2*N^3 / (elapsed milliseconds * 10^6). Compare relative speed and correctness across matrix sizes. Use Nsight Compute to investigate memory throughput, occupancy and stalls. No measured performance claims have been made.

## Inspiration
Simon Boehm, [How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog](https://siboehm.com/articles/22/CUDA-MMM). This starter uses a separate, minimal implementation and does not claim the reference project's results.
