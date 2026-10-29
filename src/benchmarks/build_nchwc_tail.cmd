@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
if not exist artifacts\results\nchwc_tail mkdir artifacts\results\nchwc_tail
cl /nologo /O2 /EHsc /std:c++17 /fp:strict /arch:AVX2 /LD /Iartifacts\results\film_avx2_model\sdk src\benchmarks\nchwc_tail_ort.cpp /Foartifacts\results\nchwc_tail\tail.obj /Feartifacts\results\nchwc_tail\tail.dll /link /IMPLIB:artifacts\results\nchwc_tail\tail.lib
