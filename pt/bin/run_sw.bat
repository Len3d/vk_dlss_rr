@echo off
rem ============================================================
rem  Fallback launcher for hosts without hardware ray tracing.
rem  Points VK_DRIVER_FILES at the Mesa lavapipe (software Vulkan)
rem  ICD so the app starts without VK_KHR_ray_query support.
rem  Unpack the Mesa Windows build "x64" folder anywhere and either
rem  pre-set VK_DRIVER_FILES or drop it at the default location
rem  below (%USERPROFILE%\Tools\lavapipe).
rem  Usage:
rem    run_sw.bat                        default: built-in cornell scene, 960x540, interactive
rem    run_sw.bat --scene proc:3 --w 800 --h 450
rem    run_sw.bat --frames 10 --shot out.bmp --denoiser tfsr
rem  Note: this wrapper is only a fallback for hosts without ray tracing.
rem  On a host with an RTX GPU, run PathTracer.exe directly.
rem ============================================================
setlocal
if not defined VK_DRIVER_FILES set "VK_DRIVER_FILES=%USERPROFILE%\Tools\lavapipe\lvp_icd.x86_64.json"
set "VK_ICD_FILENAMES=%VK_DRIVER_FILES%"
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