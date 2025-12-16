# GPU Sum (gpusum) - CUDA Project

A CUDA program that computes a numerical integral of sin(x) from 0 to π using the **Trapezoidal Rule** with **Taylor series approximation** on the GPU.

## Overview

This project demonstrates:

- GPU computation using CUDA kernels
- Parallel thread reduction using Thrust library
- Performance comparison with CPU implementations (ompsum.cpp, cpusum.cpp)
- Large-scale numerical integration (up to 1 billion steps)

### Expected Output

The integral of sin(x) from 0 to π is **2.0**. The GPU sum should approximate this value:

```
gpu sum = 1.9999999662, steps 1000000 terms 500 time 7.784 ms
```

## Build Requirements

### System Requirements

- **CUDA Toolkit**: v12.6 or compatible
- **NVIDIA GPU**: With compute capability support
- **Visual Studio**: 2017–2022 (nvcc v12.6 limitation; uses `-allow-unsupported-compiler` for VS 2026)
- **Thrust Library**: Included with CUDA Toolkit

### Dependencies

- `gpusum.cu` – Main CUDA kernel and application
- `cx.h` – Minimal helper header (thrust includes)
- `cxtimers.h` – Timer utilities for performance measurement

## Building

### Option 1: Using the Provided Batch Script (Recommended)

```batch
cd e:\x_Richard Ansorge_CUDA
build_gpusum.bat
```

This script:

1. Loads the Visual Studio 2026 environment via `vcvars64.bat`
2. Invokes nvcc with the `-allow-unsupported-compiler` flag
3. Generates `gpusum.exe`

### Option 2: Manual Build (VS 2026 Developer Command Prompt)

Open **Visual Studio 2026 Developer Command Prompt for x64** and run:

```bash
nvcc -allow-unsupported-compiler -o gpusum.exe gpusum.cu
```

### Option 3: From PowerShell

```powershell
cmd /c build_gpusum.bat
```

## Running

### Basic Run (Default Parameters)

```bash
.\gpusum.exe
```

**Default parameters:**

- Steps: 10,000,000
- Terms: 1,000 (Taylor series accuracy)

### Custom Parameters

```bash
.\gpusum.exe <steps> <terms>
```

**Example: 1 billion steps, 1000 terms**

```bash
.\gpusum.exe 1000000000 1000
```

**Example: 100 million steps, 500 terms**

```bash
.\gpusum.exe 100000000 500
```

## Output Format

```
gpu sum = <result>, steps <N> terms <T> time <ms> ms
```

- **gpu sum**: Numerical approximation of ∫sin(x)dx from 0 to π (expected: ~2.0)
- **steps**: Number of integration points
- **terms**: Number of Taylor series terms (higher = more accurate)
- **time**: GPU execution time in milliseconds

## Performance Notes

- **GPU Memory**: For 1 billion steps, allocates ~4 GB (float array)
- **Typical Times** (RTX 2070/3080):
  - 1 billion steps, 1000 terms: ~700–1800 ms
  - 100 million steps, 1000 terms: ~70–180 ms
- The time measurement includes GPU kernel execution and Thrust reduction

## Project Files

```
gpusum.cu           - Main CUDA program
cx.h                - Helper header (thrust, std includes)
cxtimers.h          - Timing utilities
build_gpusum.bat    - Build script (Windows)
README_gpusum.md    - This file
```

## VS Code Integration

Add a task to `.vscode/tasks.json` for one-click builds:

```json
{
  "label": "CUDA: Build gpusum.exe",
  "type": "shell",
  "command": "cmd",
  "args": ["/c", "build_gpusum.bat"],
  "group": "build",
  "presentation": {
    "reveal": "always",
    "panel": "dedicated"
  }
}
```

Then use **Ctrl+Shift+B** → select "CUDA: Build gpusum.exe" to build.

## Troubleshooting

### "Cannot find compiler 'cl.exe' in PATH"

- **Solution**: Use the batch script (`build_gpusum.bat`) or open Visual Studio Developer Command Prompt

### "unsupported Microsoft Visual Studio version"

- **Note**: This is expected with VS 2026; the build script uses `-allow-unsupported-compiler` flag to override

### CUDA Out of Memory

- **Solution**: Reduce the number of steps (e.g., `1000000` instead of `1000000000`)

## Accuracy vs Performance

- **Higher terms** (e.g., 2000) = More accurate approximation, slower execution
- **Larger steps** (e.g., 1B) = Higher precision integral, more GPU memory needed
- **Trade-off**: Balance terms and steps for desired accuracy and runtime

## License

Copyright 2021 Richard Ansorge  
Licensed under CC BY-NC 4.0 for non-commercial use  
Code provided as supporting material for "Programming in Parallel with CUDA"

## Related Projects

- `ompsum.cpp` – OpenMP CPU implementation (4 threads)
- `cpusum.cpp` – Serial CPU implementation
