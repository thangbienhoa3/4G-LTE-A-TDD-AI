@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
if not exist artifacts\results\pointwise_avx2 mkdir artifacts\results\pointwise_avx2
cl /nologo /O2 /EHsc /std:c++17 /fp:strict /arch:AVX2 /LD /Iartifacts\results\film_avx2_model\sdk src\benchmarks\pointwise_ort_avx2.cpp /Foartifacts\results\pointwise_avx2\pointwise.obj /Feartifacts\results\pointwise_avx2\pointwise.dll /link /IMPLIB:artifacts\results\pointwise_avx2\pointwise.lib
