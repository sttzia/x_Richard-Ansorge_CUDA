# matmulT (Example 11.1) — CUDA Matrix Multiply

This program implements two GPU matrix multiplication paths for benchmarking and comparison, along with a simple host reference:

- Tiled CUDA kernel (`gputiled`) for broad GPU support (Maxwell and newer)
- Tensor Core WMMA kernel (`matmulT`) for Volta+ architectures (SM 70+)
- Host reference multiply (`host_mult`) for correctness and timing context

## Current Workspace Configuration

- Target GPU: NVIDIA GTX 970 (Maxwell, SM 5.2)
- Tensor Cores: Not available on Maxwell (WMMA disabled at runtime)
- Build script: `build_matmulT.cu.bat` targets `sm_52`
- CUDA runtime: Linked by nvcc; Visual Studio environment set via `vcvars64.bat`

## Files

- `matmulT.cu` — CUDA implementation (host, tiled GPU, and WMMA TC kernel guarded by arch)
- `build_matmulT.cu.bat` — nvcc build script for Windows + MSVC toolchain
- `cx.h`, `cxtimers.h` — utilities (timing, constants, CUDA helpers)

## Building

1. Open a Developer Command Prompt (or let the script do it):
2. From the workspace root, run:

```powershell
.\build_matmulT.cu.bat
```

This compiles and links `matmulT.cu` using:

- `nvcc -allow-unsupported-compiler -arch=sm_52 -o matmulT.exe matmulT.cu`

Notes:

- On Maxwell (`sm_52`), WMMA/TC code is compiled out; a harmless stub exists to satisfy symbol references.
- If you target a newer GPU, update gencode/arch flags accordingly (e.g., `sm_70+` for Tensor Cores).

## Running

Program arguments (in order):

```
Arow Acol Bcol show host gpu TC reps
```

- **Arow**: Rows of A (and C)
- **Acol**: Columns of A; also rows of B
- **Bcol**: Columns of B (and C)
- **show**: Non-zero prints the 16×16 top-left corner of the result
- **host**: Non-zero runs host reference multiply once
- **gpu**: Non-zero runs tiled CUDA kernel
- **TC**: Non-zero runs Tensor Core WMMA kernel (SM 70+ only)
- **reps**: Number of repetitions for timing

### Examples

- Maxwell (GTX 970), tiled kernel only, no print, 100 repetitions:

```powershell
.\matmulT.exe 100 1024 1024 0 0 1 0 100
```

- With matrix print (16×16 corner) and fewer reps:

```powershell
.\matmulT.exe 100 1024 1024 1 0 1 0 10
```

- Capture stderr to see CUDA errors if the app exits early:

```powershell
.\matmulT.exe 10 256 256 256 0 0 1 0 2>&1
```

## Architecture Guarding & Fixes Implemented

- Wrapped `mma.h`, `using namespace nvcuda;`, and the WMMA kernel under `#if __CUDA_ARCH__ >= 700`.
- Provided a stub `__global__ void matmulT(...) {}` for SM < 70 to satisfy references when TC path is present.
- Ensured `main()` is outside any WMMA guards so the translation unit always contains a valid entry point.
- Removed dependency on `helper_cuda.h` in `cx.h` to avoid missing CUDA Samples headers (`helper_string.h`).
- Guarded CUDA/thrust-specific types and aliases in `cx.h` for host-only compilation (used by `piH.cpp`).

## Common Pitfalls & Troubleshooting

- **Argument order matters**: Passing `reps=0` results in zero work and NaN GFlops.
- **TC on Maxwell**: GTX 970 does not support Tensor Cores; set `TC=0`.
- **No output / early exit**: Errors are printed to stderr; use `2>&1` to see them in PowerShell.
- **Linker errors (entry point)**: Ensure `main()` isn’t inside architecture guards; the current file is fixed accordingly.

## Adapting to Newer GPUs

If you run on Volta/Turing/Ampere/Ada (SM 70+), you can enable the Tensor Core path (`TC=1`) and build with matching arch flags, e.g.:

```powershell
nvcc -allow-unsupported-compiler -arch=sm_86 -o matmulT.exe matmulT.cu
```

For broader coverage, add multiple `-gencode` pairs to your build script.

## Optional Enhancement for Maxwell

To simplify and avoid FP16 usage on older GPUs, you can convert `A` and `B` to `float`. If you’d like this refactor, I can apply it and update the build/run notes accordingly.
