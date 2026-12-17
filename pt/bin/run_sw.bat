@echo off
rem ============================================================
rem  Launcher for compute-only / software-Vulkan hosts. The application now
rem  runs on a normal Vulkan 1.3 iGPU through its compute BVH fallback. If Mesa
rem  lavapipe is installed at the default location, this script selects it;
rem  otherwise the system ICD is used. Set VK_DRIVER_FILES to override.
rem  Usage:
rem    run_sw.bat                        default: built-in cornell scene, 960x540, interactive
rem    run_sw.bat --scene proc:3 --w 800 --h 450
rem    run_sw.bat --frames 10 --shot out.bmp --denoiser tfsr
rem  Note: this wrapper is only a fallback for hosts without ray tracing.
rem  On a host with an RTX GPU, run PathTracer.exe directly.
rem ============================================================
setlocal
if not defined VK_DRIVER_FILES if exist "%USERPROFILE%\Tools\lavapipe\lvp_icd.x86_64.json" set "VK_DRIVER_FILES=%USERPROFILE%\Tools\lavapipe\lvp_icd.x86_64.json"
if defined VK_DRIVER_FILES set "VK_ICD_FILENAMES=%VK_DRIVER_FILES%"
cd /d "%~dp0"

if "%~1"=="" (
    rem No arguments: use the same default scene as PathTracer.exe itself (cornell),
    rem so a software-Vulkan host shows exactly what a ray-tracing host shows.
    PathTracer.exe --w 960 --h 540 --no-dlss --fp32
    goto :eof
)

set "ARGS=%*"
echo %ARGS% | findstr /C:"--no-dlss" >nul || set "ARGS=%ARGS% --no-dlss"
echo %ARGS% | findstr /C:"--fp32" >nul || set "ARGS=%ARGS% --fp32"
PathTracer.exe %ARGS%