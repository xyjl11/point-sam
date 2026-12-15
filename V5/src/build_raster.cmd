@echo off
setlocal
cd /d "%~dp0"
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
cl /nologo /O2 /MT /LD /fp:precise /W4 /Fo"%TEMP%\v4_raster.obj" raster_fast.c /link /NOIMPLIB /OUT:raster_fast_x64.dll
