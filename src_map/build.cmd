@echo off
rem Run from a Visual Studio x64 developer prompt.
cd /d "%~dp0.."
if not exist build\out mkdir build\out
cl /nologo /std:c++20 /O2 /MT /W3 /EHsc /LD /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS /Isrc_map /Ithird_party\vise\include src_map\ls_map.cpp /Fo:build\ls_map.obj /Fe:build\out\ls_map.asi
