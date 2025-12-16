@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 (
  echo Failed to run vcvars64.bat
  exit /b 1
)
nvcc -allow-unsupported-compiler -o gpulog.exe gpulog.cu
