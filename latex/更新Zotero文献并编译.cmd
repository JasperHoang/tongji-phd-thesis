@echo off
setlocal
cd /d "%~dp0"
set "LANG=C"
set "LC_ALL=C"
if exist "%USERPROFILE%\texlive\2026\bin\windows\latexmk.exe" set "PATH=%USERPROFILE%\texlive\2026\bin\windows;%PATH%"
echo Reading your local Zotero library. Please keep Zotero open.
python.exe -X utf8 "tools\refresh_zotero.py"
if errorlevel 1 goto export_failed
latexmk.exe -xelatex -synctex=1 -interaction=nonstopmode -file-line-error -halt-on-error graduate.tex
if errorlevel 1 goto build_failed
echo PDF ready: graduate.pdf
if /i not "%~1"=="--quiet" pause
exit /b 0
:export_failed
echo Export failed. Check Zotero, Better BibTeX and citation keys. The PDF was not rebuilt.
if /i not "%~1"=="--quiet" pause
exit /b 1
:build_failed
echo Build failed. See graduate.log and graduate.blg.
if /i not "%~1"=="--quiet" pause
exit /b 1
