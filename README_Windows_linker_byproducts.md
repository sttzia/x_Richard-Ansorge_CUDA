# Windows Linker Byproducts (MSVC + nvcc)

This note explains the extra files you may see when building CUDA/CPU binaries with the Microsoft Visual C++ (MSVC) toolchain — directly (cl/link) or indirectly via `nvcc`.

## What gets produced

- `.exe`: Final Windows executable you run (e.g., `gpusum.exe`).
- `.obj`: Object files produced from each translation unit (intermediate build artifacts).
- `.lib` (import or static library):
  - For an `.exe` build, MSVC often emits an **import library** alongside the executable (message: "Creating library <name>.lib and object <name>.exp"). This import library lists exported symbols so other projects can link to them.
  - For a library project, `.lib` can also be a **static library** that contains compiled object code.
- `.exp`: Export information file created by the linker when producing an `.exe` or `.dll` with exports. It is used to generate the import library.
- `.pdb`: Program database with debug symbols (created when building with debug info). Useful for debugging; not required to run.
- `.ilk`: Incremental link file (debug/incremental builds). Speeds up subsequent links.
- `.map`: Optional link map file if requested (shows memory layout and symbol addresses).
- `.manifest`: Application manifest that may be embedded or emitted as a sidecar file depending on settings.

## Why you see them with nvcc

When you run `nvcc` on Windows, it:

1. Compiles host code with MSVC (`cl.exe`) and device code with NVIDIA's toolchain.
2. Invokes the MSVC linker (`link.exe`) to produce the final binary.
3. During the link step, MSVC may print:

   ```
   Creating library gpusum.lib and object gpusum.exp
   ```

   which emits `gpusum.lib` (import library) and `gpusum.exp` (export table) alongside `gpusum.exe`.

## Do you need these files at runtime?

- To **run** the program (`.exe`): only the `.exe` (and any required DLLs) is needed.
- `.lib` and `.exp` are **not required** at runtime. They are used when **other projects link** against your binary or when you perform certain advanced link scenarios.
- `.pdb` is optional but helpful for debugging (stack traces with line numbers, etc.).

## Safe to delete?

- You can safely delete `.lib`, `.exp`, `.obj`, `.ilk`, and `.map` files if you don’t need them. They will be regenerated on the next build.
- Keep `.pdb` if you plan to debug; otherwise it can be deleted as well.

## Typical cleanup (.gitignore)

If you use Git, consider adding these patterns to ignore transient outputs:

```
# Build outputs
*.obj
*.lib
*.exp
*.ilk
*.pdb
*.ipdb
*.iobj
*.map
*.manifest
*.pch
*.idb
*.tlog/
*.tmp
*.log

# Binaries (keep if you want to version outputs)
*.exe
*.dll
```

## Controlling outputs

- Output names/locations are generally controlled by your build system or by passing flags to `cl/link`. Via `nvcc`, you can forward linker options using `-Xlinker` (repeat per option), for example:

  ```bat
  nvcc -o bin\gpusum.exe gpusum.cu \
       -Xlinker /PDB:bin\gpusum.pdb \
       -Xlinker /INCREMENTAL:NO
  ```

  Notes:

  - On Windows, `nvcc` forwards each `-Xlinker <option>` item individually; repeat `-Xlinker` for multiple options.
  - Use `-Xcompiler` to pass options to `cl.exe` (host compiler), e.g., `/Zi` for debug info.

## In this project (gpusum)

- Building `gpusum.cu` with `nvcc` (MSVC toolchain) produced `gpusum.exe` and the message:

  > Creating library gpusum.lib and object gpusum.exp

- `gpusum.lib` and `gpusum.exp` are byproducts of the link step. They are **not required** to run `gpusum.exe` and may be deleted.

## Troubleshooting tips

- If you get warnings or errors about unsupported Visual Studio versions with recent VS releases, add the nvcc flag:

  ```bat
  -allow-unsupported-compiler
  ```

  (Use with caution; prefer a supported VS version when possible.)

- If linking fails with unresolved symbols, ensure all required libraries are passed to the linker (via `-Xlinker` or your build system) and that the CUDA/VS environments are initialized (e.g., `vcvars64.bat`).
