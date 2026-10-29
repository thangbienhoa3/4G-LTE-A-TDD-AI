@echo off
rem Separate FMA prototype; does not overwrite the existing AVX2 DLL.
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
if not exist artifacts\results\depthwise_fma mkdir artifacts\results\depthwise_fma
cl /nologo /O2 /EHsc /std:c++17 /fp:strict /arch:AVX2 /DDEPTHWISE_FMA /LD /Iartifacts\results\film_avx2_model\sdk src\benchmarks\depthwise_ort_avx2.cpp /Foartifacts\results\depthwise_fma\depthwise_fma.obj /Feartifacts\results\depthwise_fma\depthwise_fma.dll /link /IMPLIB:artifacts\results\depthwise_fma\depthwise_fma.lib
