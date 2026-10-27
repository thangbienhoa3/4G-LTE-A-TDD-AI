@echo off
setlocal
cd /d "%~dp0\..\.."
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
if not exist build\student_cpu mkdir build\student_cpu
cl /nologo /O2 /EHsc /std:c++17 /fp:strict /arch:AVX2 /LD /Iartifacts\results\film_avx2_model\sdk src\benchmarks\student_residual_film.cpp /Fobuild\student_cpu\fusion.obj /Febuild\student_cpu\fusion.dll /link /IMPLIB:build\student_cpu\fusion.lib
if errorlevel 1 exit /b 1
call src\benchmarks\build_student_fast.cmd
if errorlevel 1 exit /b 1
set PYTHONPATH=src
.venv\Scripts\python.exe -m deployment.prepare_optional_student --library build\student_cpu\fusion.dll --fast-library build\student_fast\fast.dll
exit /b %errorlevel%
