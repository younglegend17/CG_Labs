@echo off
setlocal
cd /d "%~dp0"
where cmake >nul 2>nul
if errorlevel 1 goto failed
cmake -S . -B build-local -G "Visual Studio 17 2022" -A x64
if errorlevel 1 goto failed
cmake --build build-local --config Release --target vulkan-starter-app --parallel
if errorlevel 1 goto failed
if not exist "build-local\Release\vulkan-starter-app.exe" goto failed
start "" /wait "build-local\Release\vulkan-starter-app.exe"
if errorlevel 1 goto failed
exit /b 0
:failed
echo Build or launch failed. Check CMake, Visual Studio, Vulkan SDK and the graphics driver.
pause
exit /b 1
