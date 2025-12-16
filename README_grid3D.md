# Grid 3D (grid3D) - CUDA Thread Indexing Demonstration

A CUDA program that demonstrates **3D grid and block organization**, **thread indexing calculations**, and **multi-dimensional thread mapping** to device memory.

## Overview

This is an educational example from "Programming in Parallel with CUDA" (Example 2.3) that:

- Launches a 3D grid of thread blocks on the GPU
- Maps each thread to a unique position in a 3D array
- Calculates thread rank (position) in both the block and the entire grid
- Demonstrates how to convert 3D thread coordinates to 1D linear indices
- Outputs thread and block information for a specific thread ID

### Core Concept

This program illustrates the critical relationship between:

- **3D block/thread indexing** (how CUDA organizes threads in blocks)
- **3D array memory layout** (how to access 3D data in GPU memory)
- **Thread rank calculation** (converting block/grid coordinates to linear indices)

## Architecture

### GPU Grid & Block Configuration

```
Grid:   16 x 64 x 128 = 131,072 blocks
Block:  32 x  8 x   2 =     512 threads per block
Total:  131,072 × 512 = 67,108,864 threads
Array:  512 × 512 × 256 = 67,108,864 elements
```

Perfect match: one thread per array element (each thread processes exactly one data point).

### Device Arrays

Two 3D device arrays allocated in GPU global memory:

```cuda
__device__ int   a[256][512][512];    // Integer data
__device__ float b[256][512][512];    // Float data (square root of a)
```

### Kernel Logic (grid3D)

For each thread:

1. Calculate 3D coordinates `(x, y, z)` from block/thread indices
2. Validate thread is within array bounds
3. Calculate thread rank (position) in multiple scopes:
   - **Rank in block**: Position within the thread block (0 to block_size-1)
   - **Rank in grid**: Position within the entire grid (0 to total_threads-1)
   - **Block rank in grid**: Which block this thread belongs to
4. Store the thread rank to `a[z][y][x]`
5. Compute square root and store in `b[z][y][x]`
6. If this thread matches the target ID, print diagnostic information

## Building

### Windows (Batch Script)

```batch
cmd /c build_gpusum.bat
```

Or create a similar batch for grid3D:

```batch
@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
nvcc -allow-unsupported-compiler -o grid3D.exe grid3D.cu
```

### Manual Build (VS 2026 Developer Command Prompt)

```bash
nvcc -allow-unsupported-compiler -o grid3D.exe grid3D.cu
```

## Running

### Default Run (Thread ID = 12345)

```bash
.\grid3D.exe
```

Finds and reports information about thread rank 12345 in the grid.

### Query a Specific Thread (Thread Rank ID)

```bash
.\grid3D.exe <thread_rank_id>
```

**Examples:**

```bash
# Report thread 0 (first thread)
.\grid3D.exe 0

# Report thread 511 (last thread in first block)
.\grid3D.exe 511

# Report thread 1234567 (arbitrary thread rank)
.\grid3D.exe 1234567

# Report a thread in block 2411, thread 135 of that block
.\grid3D.exe 1234567    # Maps to the above location
```

## Output Example

When running `grid3D.exe 511`:

```
array size   512 x 512 x 256 = 67108864
thread block  32 x   8 x   2 = 512
thread  grid  16 x  64 x 128 = 131072
total number of threads in grid 67108864
a[1][7][31] = 511 and b[1][7][31] = 22.605309
rank_in_block = 511 rank_in_grid = 511 rank of block_rank_in_grid = 0
```

**Interpretation:**

- Thread rank 511 is in block 0 (block_rank_in_grid = 0)
- It is at 3D position `[1][7][31]` in the array
- Within its block, it's the last thread (rank_in_block = 511, block has 512 threads)
- The value stored is its own rank (511)
- The square root is ≈22.61

### Another Example: `grid3D.exe 1234567`

```
array size   512 x 512 x 256 = 67108864
thread block  32 x   8 x   2 = 512
thread  grid  16 x  64 x 128 = 131072
total number of threads in grid 67108864
a[4][180][359] = 1234567 and b[4][180][359] = 1111.110718
rank_in_block = 135 rank_in_grid = 1234567 rank of block_rank_in_grid = 2411
```

**Interpretation:**

- Thread rank 1234567 is in block 2411
- It is thread 135 within its block
- Its 3D array position is `[4][180][359]`
- The value stored is its own rank (1234567)
- The square root is ≈1111.11

## Key Concepts Demonstrated

### 1. **3D Thread Indexing**

```cuda
int x = blockIdx.x*blockDim.x+threadIdx.x;
int y = blockIdx.y*blockDim.y+threadIdx.y;
int z = blockIdx.z*blockDim.z+threadIdx.z;
```

Maps block-relative thread coordinates to global 3D positions.

### 2. **Thread Rank in Block (3D → 1D)**

```cuda
int thread_rank_in_block = (threadIdx.z*blockDim.y+threadIdx.y)*blockDim.x+threadIdx.x;
```

Converts 3D thread index within block to linear index (0 to block_size-1).

### 3. **Block Rank in Grid (3D → 1D)**

```cuda
int block_rank_in_grid = (blockIdx.z*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
```

Converts 3D block index to linear block number (0 to grid_size-1).

### 4. **Thread Rank in Grid (1D)**

```cuda
int thread_rank_in_grid = thread_rank_in_block + block_size*block_rank_in_grid;
```

Combines block rank and thread rank to get absolute thread position.

## Performance Notes

- **Execution time**: Typically < 1 ms on modern GPUs (RTX 2070/3080)
- **Memory footprint**: ~256 MB (device arrays)
- **Launch overhead**: Dominated by kernel setup rather than computation
- **printf synchronization**: `cudaDeviceSynchronize()` ensures printf output appears (required in Linux)

## Educational Value

This example is ideal for learning:

- How CUDA maps 3D logical thread organization to linear GPU execution
- How to convert between 3D and 1D indices (critical for real applications)
- How blocks and grids relate to memory layout
- Understanding thread/block hierarchy in CUDA
- Debugging thread positions and block assignments

## Troubleshooting

### No Output

- Ensure `cudaDeviceSynchronize()` is called after the kernel launch (prevents printf buffering).
- Verify the CUDA capability and compiler match.

### Out of Range

- If the thread ID exceeds total threads (67,108,864), no thread will match; no output will be printed.

## Related Examples

- `gpusum.cu` – GPU numerical integration using Thrust reduction
- `ompsum.cpp` – CPU OpenMP version of the same integral
- `cpusum.cpp` – Serial CPU version

## License

Copyright 2021 Richard Ansorge  
Licensed under CC BY-NC 4.0 for non-commercial use  
Supporting material for "Programming in Parallel with CUDA"
