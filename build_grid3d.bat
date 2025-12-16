@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 (
  echo Failed to run vcvars64.bat
  exit /b 1
)
nvcc -allow-unsupported-compiler -o grid3D.exe grid3D.cu
if errorlevel 1 (
  echo Failed to compile grid3D.cu
  exit /b 1
)
echo Build successful. Running grid3D.exe with default parameter (thread ID 12345)...
.\grid3D.exe
