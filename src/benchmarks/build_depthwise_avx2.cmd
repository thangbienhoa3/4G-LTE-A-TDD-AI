@echo off
rem Run from repository root. Reuse the official API-20 headers from the FiLM experiment.
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
if not exist artifacts\results\depthwise_avx2 mkdir artifacts\results\depthwise_avx2
cl /nologo /O2 /EHsc /std:c++17 /fp:strict /arch:AVX2 /LD /Iartifacts\results\film_avx2_model\sdk src\benchmarks\depthwise_ort_avx2.cpp /Foartifacts\results\depthwise_avx2\depthwise.obj /Feartifacts\results\depthwise_avx2\depthwise.dll /link /IMPLIB:artifacts\results\depthwise_avx2\depthwise.lib
