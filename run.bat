@echo off
if not exist "C:\vdj-ai\Scripts\pythonw.exe" (
    echo Please run install.bat first!
    pause
    exit /b 1
)
start "" "C:\vdj-ai\Scripts\pythonw.exe" "%~dp0gui_autocue.py"
