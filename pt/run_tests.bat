@echo off
rem Runs the automatic DLSS flicker tests at the app's default resolution (1600x900) for DLAA, Quality and Performance.
setlocal
cd /d %~dp0bin
set RC=0
for %%D in (custom dlss) do (
  for %%M in (0 1 3) do (
    call :run fly_%%D_m%%M    --denoiser %%D --test --mode %%M
    call :run live_%%D_m%%M   --denoiser %%D --test --test-live --test-frames 360 --test-hold 40 --mode %%M
    call :run static_%%D_m%%M --denoiser %%D --test-static --mode %%M
    call :run long_%%D_m%%M   --denoiser %%D --test-long 1500 --mode %%M
  )
)
if %RC%==0 (echo ALL TESTS PASSED) else (echo SOME TESTS FAILED)
exit /b %RC%

:run
set N=%1
shift
PathTracer.exe %1 %2 %3 %4 %5 %6 %7 %8 %9 --no-save --out test_out_%N% > test_%N%.log 2>&1
echo [%N%]
findstr /C:"FAIL:" /C:"RESULT" test_%N%.log
findstr /C:"RESULT: PASS" test_%N%.log >nul || set RC=1
exit /b 0

