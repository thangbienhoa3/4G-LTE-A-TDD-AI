@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
if not exist artifacts\results\student_fusion_native mkdir artifacts\results\student_fusion_native
cl /nologo /O2 /EHsc /std:c++17 /fp:strict /arch:AVX2 /LD /Iartifacts\results\film_avx2_model\sdk src\benchmarks\student_residual_film.cpp /Foartifacts\results\student_fusion_native\fusion.obj /Feartifacts\results\student_fusion_native\fusion.dll /link /IMPLIB:artifacts\results\student_fusion_native\fusion.lib
if errorlevel 1 exit /b 1
cl /nologo /O2 /EHsc /std:c++17 /fp:strict /Iartifacts\results\film_avx2_model\sdk src\benchmarks\student_ort_native.cpp /Foartifacts\results\student_fusion_native\native.obj /Feartifacts\results\student_fusion_native\native.exe
