@echo off
setlocal
set ROOT=%~dp0
set DLSS=%ROOT%..\dlss
if "%BUILD_OUT%"=="" (set "OUT=%ROOT%bin") else (set "OUT=%BUILD_OUT%")
if not exist "%OUT%" mkdir "%OUT%"
if "%VULKAN_SDK%"=="" set VULKAN_SDK=C:\VulkanSDK\1.4.363.0

set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS%" set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
call "%VCVARS%" >nul || exit /b 1

set "DXC=%VULKAN_SDK%\Bin\dxc.exe"
echo Using DXC: %DXC%
"%DXC%" -nologo -spirv -fspv-target-env=vulkan1.2 -fspv-extension=SPV_KHR_ray_query -fspv-extension=SPV_EXT_descriptor_indexing -T cs_6_5 -E PT -O3 -Fo "%OUT%\PT.spv" "%ROOT%pt.hlsl" || exit /b 1
for %%E in (SvTemporal SvVariance SvAtrous SvModulate FsrEasu FsrRcas SvTaa) do (
  "%DXC%" -nologo -spirv -fspv-target-env=vulkan1.2 -T cs_6_5 -E %%E -O3 -Fo "%OUT%\%%E.spv" "%ROOT%svgf.hlsl" || exit /b 1
)
"%DXC%" -nologo -spirv -fspv-target-env=vulkan1.2 -fspv-extension=SPV_KHR_ray_query -fspv-extension=SPV_EXT_descriptor_indexing -T cs_6_5 -E Tonemap -O3 -Fo "%OUT%\Tonemap.spv" "%ROOT%pt.hlsl" || exit /b 1
rem Pure-compute BVH fallback: must not require SPV_KHR_ray_query.
"%DXC%" -nologo -spirv -fspv-target-env=vulkan1.2 -fspv-extension=SPV_EXT_descriptor_indexing -DUSE_SW_BVH=1 -T cs_6_5 -E PT -O3 -Fo "%OUT%\PT_sw.spv" "%ROOT%pt.hlsl" || exit /b 1
"%DXC%" -nologo -spirv -fspv-target-env=vulkan1.2 -fspv-extension=SPV_EXT_descriptor_indexing -DUSE_SW_BVH=1 -T cs_6_5 -E Tonemap -O3 -Fo "%OUT%\Tonemap_sw.spv" "%ROOT%pt.hlsl" || exit /b 1
for %%E in (DnPrep DnConv DnFinal DnFinalSR DnFinalSR10 DnAfLevel DnAfNz DnAfDown DnAfLevelC DnAfUp DnCoarseTA DnTfQKV DnTfAttn DnTfMLP) do "%DXC%" -nologo -spirv -fspv-target-env=vulkan1.2 -T cs_6_5 -E %%E -O3 -Fo "%OUT%\%%E.spv" "%ROOT%dn.hlsl" || exit /b 1

for %%E in (CONV CONV8 QKV ATTN MLP) do "%VULKAN_SDK%\Bin\glslangValidator.exe" --quiet --target-env vulkan1.3 -S comp -D%%E -o "%OUT%\DnMma%%E.spv" "%ROOT%dnmma.glsl" || exit /b 1

cl /nologo /std:c++17 /O2 /EHsc /MD /W3 /bigobj /I"%DLSS%\include" /I"%ROOT%ext" /I"%VULKAN_SDK%\Include" "%ROOT%main.cpp" /Fo"%OUT%\main.obj" /Fe"%OUT%\PathTracer.exe" /link /SUBSYSTEM:CONSOLE /LIBPATH:"%DLSS%\lib\Windows_x86_64\x64" /LIBPATH:"%VULKAN_SDK%\Lib" user32.lib advapi32.lib setupapi.lib wintrust.lib crypt32.lib ole32.lib shell32.lib version.lib || exit /b 1
copy /y "%DLSS%\lib\Windows_x86_64\rel\nvngx_dlssd.dll" "%OUT%\" >nul
echo Build OK
