@echo off
setlocal
cd /d "%~dp0\..\.."
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
if not exist build\student_fast mkdir build\student_fast
cl /nologo /O2 /EHsc /std:c++17 /fp:precise /arch:AVX2 /LD /Iartifacts\results\film_avx2_model\sdk src\deployment\student_fast_ops.cpp /Fobuild\student_fast\fast.obj /Febuild\student_fast\fast.dll /link /IMPLIB:build\student_fast\fast.lib
exit /b %errorlevel%
