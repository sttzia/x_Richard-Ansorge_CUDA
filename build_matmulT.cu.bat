@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 (
  echo Failed to run vcvars64.bat
  exit /b 1
)

echo Building matmulT.cu for Maxwell (GTX 970, sm_52)...
nvcc -allow-unsupported-compiler -arch=sm_52 -o matmulT.exe matmulT.cu

if errorlevel 1 (
  echo Build failed!
  exit /b 1
)

echo Build succeeded: matmulT.exe
