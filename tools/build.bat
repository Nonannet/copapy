@echo off
REM Builds the stencil object files and the runners on Windows: the Windows
REM runner (build\runner\coparun.exe) with MSVC, the stencils and the Linux
REM runners in WSL by tools/build.sh.
REM
REM Usage: tools\build.bat [target ...]   (default: x86_64, all: all targets)
REM Targets: see tools/build_stencils.sh

setlocal
set TARGETS=%*
if "%TARGETS%"=="" set TARGETS=x86_64

mkdir build\runner 2>nul

echo %TARGETS% | findstr /r /c:"\<x86_64\>" /c:"\<all\>" >nul
if errorlevel 1 goto WSL_BUILD

echo -------------- Windows runner --------------
call "%~dp0vcvars.bat" x64
if errorlevel 1 exit /b 1

REM Reassemble the entry wrapper from the committed hex
python tools\hexdump_annotated.py -r src\coparun\x86_64_abi_shim.hex build\runner\x86_64_abi_shim.obj
if errorlevel 1 exit /b 1

cl /Zi /O2 /DENABLE_LOGGING /Fobuild\runner\ ^
    src\coparun\runmem.c ^
    src\coparun\tasks.c ^
    src\coparun\coparun.c ^
    src\coparun\mem_man.c ^
    build\runner\x86_64_abi_shim.obj ^
    /Fe:build\runner\coparun.exe
if errorlevel 1 exit /b 1

:WSL_BUILD
wsl bash tools/build.sh %TARGETS%
if errorlevel 1 exit /b 1

echo Build completed for %TARGETS%
endlocal
