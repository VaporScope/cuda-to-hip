# CUDA to HIP: matrix multiplication

## Results: RTX 5060 Ti (CUDA), 2048 x 2048

| Kernel | Time (ms) | GFLOP/s |
|---|---|---|
| Simple | 11.85 | 1449 |
| Tiled (16 x 16) | 8.58 | 2003 |

The tiled kernel was about 38% faster. AMD results: coming next.
