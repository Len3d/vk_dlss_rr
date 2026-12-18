@echo off
rem ============================================================
rem  Launcher for hosts without hardware ray tracing. The application runs on a
rem  normal Vulkan 1.3 compute device (integrated GPU included) through its
rem  compute BVH fallback; device selection is left to the Vulkan loader.
rem  Usage:
rem    run_sw.bat                        default: built-in cornell scene, 960x540, interactive
rem    run_sw.bat --scene proc:3 --w 800 --h 450
rem    run_sw.bat --frames 10 --shot out.bmp --denoiser tfsr
rem  Note: this wrapper is only a fallback for hosts without ray tracing.
rem  On a host with an RTX GPU, run PathTracer.exe directly.
rem ============================================================
setlocal
cd /d "%~dp0"

if "%~1"=="" (
    rem No arguments: use the same default scene as PathTracer.exe itself (cornell),
    rem so a compute-only host shows exactly what a ray-tracing host shows.
    PathTracer.exe --w 960 --h 540 --no-dlss --fp32
    goto :eof
)

set "ARGS=%*"
echo %ARGS% | findstr /C:"--no-dlss" >nul || set "ARGS=%ARGS% --no-dlss"
echo %ARGS% | findstr /C:"--fp32" >nul || set "ARGS=%ARGS% --fp32"
PathTracer.exe %ARGS%
