# Header Files Documentation

This document provides information on the 11 header files in the CUDA project workspace. These headers are part of the utility suite developed for the book "Programming in Parallel with CUDA" by Richard Ansorge (Cambridge University Press).

---

## 1. cx.h

**Purpose**: Main CUDA Examples utility header - core definitions and type aliases

**Key Features**:

- Type aliases for unsigned types (`uchar`, `ushort`, `uint`, `ulong`, `ullong`, `llong`)
- Const type aliases (`cuchar`, `cint`, `cfloat`, etc.)
- CUDA-specific pointer types with `__restrict__` qualifiers (`r_Ptr`, `cr_Ptr`, `cvr_Ptr`, `ccr_Ptr`)
- Thrust vector type aliases (`thrustHvec`, `thrustDvec`, `thrustHvecPin`)
- Mathematical constants (`pi`, `pi2`, `piby2`) as constexpr templates
- Error checking macro `ok()` for CUDA API calls
- Utility functions: `tail()`, `codecheck()`, `swap()`, `pow2ceil()`, `pow2floor()`
- Workarounds for CUDA 12 pinned memory issues

**Namespace**: `cx`

**Dependencies**: cuda_runtime.h, thrust headers, cxpinned.h (for CUDA 12+)

---

## 2. cxbinio.h

**Purpose**: Binary I/O functions for Plain Old Data (POD) types

**Key Features**:

- Template-based binary file operations
- `read_raw()` - Read data from binary file
- `write_raw()` - Write data to binary file (overwrites existing files)
- `append_raw()` - Append data to existing file
- `read_raw_skip()` - Read data with byte offset
- `length_of()` - Get file length in type-T words
- `can_be_opened()` - Test if file exists and is readable
- Optional verbose parameter for operation feedback
- Returns 0 on success, 1 on error

**Namespace**: `cx`

**Dependencies**: stdio.h, stdlib.h, string.h

**Note**: Uses C-style file I/O (fopen, fread, fwrite) rather than iostream for simplicity and conciseness

---

## 3. cxcode.h

**Purpose**: GPU reduction kernel using warp-level primitives

**Key Features**:

- `warp_reduce()` - Templated kernel for array reduction
- Uses cooperative groups for warp-level synchronization
- Implements warp shuffle operations for efficient reduction
- Two-stage reduction pattern:
  1. First call: reduces data array to block-level sums
  2. Second call: reduces block sums to final result
- Uses atomic operations for inter-block accumulation
- Assumes block size is multiple of 32

**Usage Pattern**:

```cpp
warp_reduce<<<blocks,threads>>>(b,a,n);    // Stage 1
warp_reduce<<<1,blocks>>>(c,b,blocks);      // Stage 2
// Result in c[0]
```

**Dependencies**: Cooperative Groups API

---

## 4. cxconfun.h

**Purpose**: Compile-time mathematical functions using constexpr

**Key Features**:

- `fact()` - Factorial function (demonstration)
- `sin_cx()` - Sine function using power series (12 iterations)
- `cos_cx()` - Cosine function using power series (12 iterations)
- `tan_cx()` - Tangent function with singularity cutoff at 10^9
- `sqrt_cx()` - Square root using iterative refinement (32 iterations)
- All functions evaluate at compile time when possible
- Good accuracy for angles in range [-2π, 2π]

**Namespace**: `cx`

**Dependencies**: None (pure constexpr implementations)

**Note**: Requires fixed iteration counts for constexpr compatibility

---

## 5. cxpinned.h

**Purpose**: Custom pinned memory allocator for thrust vectors

**Key Features**:

- Template class `Pallocator<T>` implementing C++ allocator interface
- Uses `cudaMallocHost()` for allocation (pinned/page-locked memory)
- Uses `cudaFreeHost()` for deallocation
- Compatible with STL containers (specifically thrust::host_vector)
- Replacement for broken thrust pinned allocator in CUDA SDK 12.0+
- Standard allocator interface (allocate, deallocate, comparison operators)

**Namespace**: `cx`

**Dependencies**: cuda_runtime.h

**Usage**: Intended for use with `thrustHvecPin` type alias in cx.h

**Note**: Based on Microsoft C++ Standard Library allocator example, modified for CUDA pinned memory

---

## 6. cxtextures.h

**Purpose**: Helper classes for 1D, 2D, and 3D CUDA texture objects

**Key Features**:

- `txs1D<T>` - 1D texture wrapper class
- `txs2D<T>` - 2D texture wrapper class
- `txs3D<T>` - 3D texture wrapper class
- Automatic texture object creation and destruction
- Configurable address modes (Wrap, Clamp, Mirror, Border)
- Configurable filter modes (Point, Linear)
- Configurable read modes (ElementType, NormalizedFloat)
- Coordinate modes: normalized [0,1] or natural indices
- Member functions: `copyTo()`, `copyFrom()` for data transfer
- Supports cudaArrayDefault and other array types
- Safe to pass entire object or individual members as kernel arguments

**Namespace**: `cx`

**Dependencies**: cuda_runtime.h, device_launch_parameters.h, helper_cuda.h

**Defines**: `cudaCoordNormalized` (1), `cudaCoordNatural` (0)

---

## 7. cxtimers.h

**Purpose**: High-resolution timing utility class

**Key Features**:

- `timer` class using C++ `<chrono>` for accurate timing
- Multiple resolution options:
  - `lap_ms()`, `lap_us()`, `lap_ns()` - Time since last lap/start
  - `spot_ms()`, `spot_us()`, `spot_ns()` - Time from construction
- Accumulation mode:
  - `start()` - Begin timing interval
  - `add()` - End interval and accumulate duration
  - `time()` - Get accumulated duration
- `reset()` - Reset both lap and accumulated time
- Constructor automatically starts timer

**Namespace**: `cx`

**Dependencies**: chrono

**Usage Patterns**:

- **Lap timing**: Call `lap_ms()` repeatedly for interval times
- **Accumulation**: Use `start()`/`add()` pairs, then `time()` for total

---

## 8. helper_cuda.h

**Purpose**: NVIDIA CUDA helper functions for error checking and initialization

**Origin**: Part of NVIDIA CUDA Samples SDK

**Key Features**:

- Error string conversion for CUDA Runtime, Driver API, cuBLAS, cuFFT, cuSPARSE, cuSOLVER, cuRAND, NPP, nvJPEG
- Comprehensive error checking macros
- Device initialization and selection utilities
- Memory allocation helpers
- Device properties query functions
- Exit code definitions (EXIT_WAIVED = 2)

**Dependencies**: cuda_runtime.h, helper_string.h

**File Size**: 988 lines

**Copyright**: NVIDIA Corporation 2022

**License**: BSD-style license (see file header for details)

---

## 9. helper_math.h

**Purpose**: Mathematical operations on CUDA vector types

**Origin**: Part of NVIDIA CUDA Samples SDK

**Key Features**:

- Overloaded operators for vector types (float2, float3, float4, int2, int3, int4, uint2, uint3, uint4)
- Vector arithmetic: addition, subtraction, multiplication, division
- Scalar operations with vectors
- Vector utility functions:
  - `length()`, `normalize()`, `dot()`, `cross()`
  - `fminf()`, `fmaxf()`, `lerp()`, `clamp()`
  - Component-wise min/max operations
- Host and device compatible (`__host__ __device__`)
- Modeled after Cg standard library syntax
- Type constructors and conversion functions

**Dependencies**: cuda_runtime.h

**File Size**: 1469 lines

**Copyright**: NVIDIA Corporation 2022

**Note**: Operations not provided as standard by CUDA, essential for vector math

---

## 10. helper_string.h

**Purpose**: String parsing and manipulation utilities for SDK samples

**Origin**: Part of NVIDIA CUDA Samples SDK

**Key Features**:

- Cross-platform string function macros:
  - Windows: `_stricmp`, `_strnicmp`, `strcpy_s`, `fopen_s`, `sscanf_s`, `sprintf_s`
  - Linux: `strcasecmp`, `strncasecmp`, `strcpy`, `fopen`, `sscanf`, `sprintf`
- Unified macros: `STRCASECMP`, `STRNCASECMP`, `STRCPY`, `FOPEN`, `SSCANF`, `SPRINTF`
- String parsing utilities:
  - `stringRemoveDelimiter()` - Remove leading delimiters
  - Path and filename manipulation
  - Command-line argument parsing helpers
- File handling utilities

**Dependencies**: stdio.h, stdlib.h, fstream, string, strings.h (Linux)

**File Size**: 428 lines

**Copyright**: NVIDIA Corporation 2022

**Purpose**: Abstracts platform differences for portable SDK samples

---

## 11. scanner.h

**Purpose**: PET (Positron Emission Tomography) scanner definitions and utilities

**Key Features**:

**Data Structures**:

- `Lor` - Line of Response definition (z1, c1, z2, c2)
- `smLor` - Translation-invariant base LOR
- `smPart` - System matrix element (8-byte: key + value)
- `Hit` - Packed 32-bit LOR representation
- `Ray` - 3D ray (point + direction + parameters)
- `Roi` / `PRoi` - Region of Interest definitions
- `smTab` - System matrix table complement
- `sm_full_part` - Full system matrix part

**Scanner Parameters** (constexpr):

- Detector: 400 crystals/ring, 64 rings, 4×4mm crystals, 20mm depth
- LSO/BGO attenuation lengths
- Block detector specifications (8×8 crystals)
- Voxel grid parameters (200mm radius, 100 radial divisions)
- Sinogram and reconstruction parameters

**Utility Functions**:

- `key2lor()`, `lor2key()` - LOR packing/unpacking
- `phi2cry()`, `cry2phi()` - Coordinate conversions
- `cyc_add()`, `cyc_sub()`, `cyc_inc()`, `cyc_dec()` - Cyclic indexing
- `myatan2()` - atan2 with [0, 2π] range

**Dependencies**: vector_types.h, cxconfun.h

**Note**: Host and device compatible functions, specific to PET imaging applications

---

## Summary Table

| Header          | Lines | Purpose                             | Namespace |
| --------------- | ----- | ----------------------------------- | --------- |
| cx.h            | 170   | Core utilities and type definitions | cx        |
| cxbinio.h       | ~100  | Binary file I/O                     | cx        |
| cxcode.h        | ~30   | GPU reduction kernel                | -         |
| cxconfun.h      | ~75   | Compile-time math functions         | cx        |
| cxpinned.h      | ~60   | Pinned memory allocator             | cx        |
| cxtextures.h    | 238   | Texture object wrappers             | cx        |
| cxtimers.h      | ~95   | High-resolution timing              | cx        |
| helper_cuda.h   | 988   | CUDA error checking (NVIDIA)        | -         |
| helper_math.h   | 1469  | Vector math operations (NVIDIA)     | -         |
| helper_string.h | 428   | String utilities (NVIDIA)           | -         |
| scanner.h       | 266   | PET scanner definitions             | -         |

---

## Usage Notes

### cx Headers (Author: Richard Ansorge)

Headers with the `cx` prefix (cx.h, cxbinio.h, etc.) are custom utilities developed for the book examples. They use the `cx` namespace and provide:

- Simplified CUDA programming patterns
- Type safety and consistency
- Workarounds for CUDA version issues
- Domain-specific utilities (timing, I/O, textures)

### helper Headers (Author: NVIDIA)

Headers with the `helper` prefix are from NVIDIA's CUDA Samples repository. They provide:

- Standard error checking patterns
- Cross-platform compatibility
- Mathematical operations on vector types
- String and file handling utilities

### Compilation Requirements

- Most headers require CUDA toolkit and `__CUDACC__` macro defined
- Projects using cxpinned.h may need to be compiled as CUDA projects for proper linking
- CUDA SDK 12.0+ requires cxpinned.h instead of thrust experimental pinned allocator

---

## Version Information

- **cx headers**: Version 2.50 (February/March 2023)
- **helper headers**: Copyright 2022, NVIDIA Corporation
- **CUDA compatibility**: Designed for CUDA 11.x and 12.x

---

## Contact

For questions about the cx utility suite:

- Author: Richard Ansorge
- Email: rea1@cam.ac.uk
- Book: "Programming in Parallel with CUDA" (Cambridge University Press, 2020)
