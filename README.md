# CUDA Programming Examples

This workspace contains educational CUDA programming examples from the book **"Programming in Parallel with CUDA"** by Richard Ansorge (Cambridge University Press). The examples demonstrate various parallel computing concepts using NVIDIA CUDA and GPU programming techniques.

## System Requirements

- **CUDA Toolkit**: v12.6 or compatible
- **NVIDIA GPU**: CUDA-capable GPU (tested on GTX 970, RTX 2070, RTX 3080)
- **Visual Studio**: 2017–2022 (nvcc v12.6 limitation; uses `-allow-unsupported-compiler` for VS 2026)
- **Windows**: Build scripts configured for Windows with MSVC toolchain

## Projects Overview

### 1. GPU Sum (gpusum.cu)

Computes a numerical integral of sin(x) from 0 to π using the Trapezoidal Rule with Taylor series approximation on the GPU.

**Features**:

- GPU parallel computation using CUDA kernels
- Thread reduction using Thrust library
- Performance comparison with CPU implementations
- Large-scale numerical integration (up to 1 billion steps)

**Expected Result**: 2.0 (integral of sin(x) from 0 to π)

**Build**: `.\build_gpusum.bat`  
**Run**: `.\gpusum.exe [steps] [terms]`  
**Example**: `.\gpusum.exe 1000000000 1000`

**Documentation**: [README_gpusum.md](README_gpusum.md)

---

### 2. Grid 3D (grid3D.cu)

Demonstrates 3D grid and block organization, thread indexing calculations, and multi-dimensional thread mapping.

**Features**:

- 3D grid of thread blocks (16 × 64 × 128 = 131,072 blocks)
- 3D blocks (32 × 8 × 2 = 512 threads per block)
- Total: 67,108,864 threads processing 512 × 512 × 256 array
- Thread rank calculation (block and grid scope)
- Educational demonstration of CUDA thread organization

**Build**: `.\build_grid3d.bat`  
**Run**: `.\grid3D.exe [thread_rank_id]`  
**Example**: `.\grid3D.exe 12345`

**Documentation**: [README_grid3D.md](README_grid3D.md)

---

### 3. Matrix Multiply (matmulT.cu)

GPU matrix multiplication with two kernel implementations for performance comparison.

**Features**:

- Tiled CUDA kernel for Maxwell and newer GPUs
- Tensor Core WMMA kernel for Volta+ architectures (SM 70+)
- Host reference implementation
- Performance benchmarking
- Architecture-specific optimizations

**Build**: `.\build_matmulT.cu.bat`  
**Run**: `.\matmulT.exe [Arow] [Acol] [Bcol] [show] [host] [gpu] [TC] [reps]`  
**Example**: `.\matmulT.exe 1024 1024 1024 0 0 1 0 100`

**Documentation**: [README_matmulT.md](README_matmulT.md)

---

### 4. GPU Log (gpulog.cu)

Examples 10.1 & 10.2 - GPU logarithm computation and integration.

**Features**:

- GPU-based logarithm calculation
- Numerical integration on GPU
- Performance comparison with host implementation
- Error analysis and accuracy measurements

**Build**: `.\build_gpulog.bat`  
**Run**: `.\gpulog.exe [args...]`

---

### 5. Pi Estimation (piH.cpp)

Host-based Monte Carlo estimation of π using random number generation.

**Features**:

- Monte Carlo method for π estimation
- Fast integer random number generator
- Host-only computation (no GPU)
- Accuracy vs. performance trade-off demonstration

**Build**: `.\build_piH.bat`  
**Run**: `.\piH.exe [passes] [seed]`  
**Example**: `.\piH.exe 1000 123456`

**Expected Result**: π ≈ 3.14159265...

---

### 6. CPU Sum (cpusum.cpp)

Single-threaded CPU implementation of numerical integration using Taylor series.

**Features**:

- Baseline CPU implementation
- Sin(x) approximation via Taylor series
- Trapezoidal rule integration
- Benchmark reference for GPU comparison

**Build**: Manual build required  
**Run**: `.\cpusum.exe [steps] [terms]`  
**Example**: `.\cpusum.exe 1000000 1000`

---

### 7. OpenMP Sum (ompsum.cpp)

Multi-threaded CPU implementation using OpenMP for parallel integration.

**Features**:

- OpenMP parallel computation
- Configurable thread count
- CPU multi-core utilization
- Performance comparison with single-threaded version

**Build**: Manual build with OpenMP support required  
**Run**: `.\ompsum.exe [steps] [terms] [threads]`  
**Example**: `.\ompsum.exe 1000000 1000 8`

---

## Utility Headers

The workspace includes a comprehensive set of utility headers for CUDA development:

- **cx.h** - Core CUDA utilities, type aliases, constants, error checking
- **cxbinio.h** - Binary I/O functions for POD types
- **cxcode.h** - GPU reduction kernels with warp-level primitives
- **cxconfun.h** - Compile-time mathematical functions (constexpr)
- **cxpinned.h** - Pinned memory management utilities
- **cxtextures.h** - CUDA texture memory helpers
- **cxtimers.h** - High-precision timing utilities
- **helper_cuda.h**, **helper_math.h**, **helper_string.h** - NVIDIA helper utilities
- **scanner.h** - Scanning and parsing utilities

**Full Documentation**: [README_headers.md](README_headers.md)

---

## Building Projects

### Using Batch Scripts (Recommended)

Each project includes a build batch script:

```powershell
.\build_gpusum.bat
.\build_grid3d.bat
.\build_matmulT.cu.bat
.\build_gpulog.bat
.\build_piH.bat
```

These scripts automatically:

1. Load Visual Studio environment via `vcvars64.bat`
2. Configure CUDA paths
3. Invoke nvcc with appropriate flags
4. Generate executable files

### Manual Build

Open **Visual Studio Developer Command Prompt** and run:

```bash
nvcc -allow-unsupported-compiler -o [output].exe [source].cu
```

---

## General Usage Patterns

### GPU Programs

Most GPU programs accept command-line arguments for customization:

- Problem size parameters (steps, dimensions, matrix sizes)
- Algorithm parameters (terms, iterations, accuracy)
- Performance parameters (repetitions for timing)

### Performance Measurement

All programs include timing instrumentation to measure:

- GPU kernel execution time
- Host computation time
- Speedup factors (GPU vs. CPU)
- Throughput metrics (GFlops, elements/second)

---

## Common Issues & Notes

1. **Visual Studio 2026 Compatibility**: Use `-allow-unsupported-compiler` flag with nvcc
2. **Tensor Cores**: Only available on Volta+ GPUs (SM 70+); Maxwell/Pascal will use fallback kernels
3. **CUDA Runtime**: Automatically linked by nvcc; no manual library management needed
4. **Path Separators**: Windows batch scripts configured; PowerShell users should use `.\` prefix
5. **Output Files**: `.exe`, `.exp`, and `.lib` files are generated during build (excluded from git)

---

## Architecture Support

- **Maxwell** (GTX 9xx series, SM 5.0-5.3): Basic CUDA kernels
- **Pascal** (GTX 10xx series, SM 6.0-6.2): All tiled kernels
- **Volta/Turing** (RTX 20xx, SM 7.0-7.5): Tensor Core support
- **Ampere/Ada** (RTX 30xx/40xx, SM 8.0-8.9): Full feature support

---

## Additional Documentation

- [Windows Linker Byproducts](README_Windows_linker_byproducts.md) - Information about .exp and .lib files

---

## License

This code is from **"Programming in Parallel with CUDA"** by Richard Ansorge  
Copyright 2021 - Licensed under CC BY-NC 4.0 for non-commercial use  
The code may be freely changed but please retain an acknowledgement

---

## Contact & Resources

- **Book**: "Programming in Parallel with CUDA" - Cambridge University Press
- **Author**: Richard Ansorge
- **CUDA Documentation**: https://docs.nvidia.com/cuda/
- **NVIDIA Developer**: https://developer.nvidia.com/

---

_This README provides an overview of all projects in the workspace. For detailed information on specific projects, refer to the individual README files linked above._
