@echo off
title AI DJ Auto-Cue Installer
echo ============================================
echo   AI DJ Auto-Cue - One-Click Windows Setup
echo ============================================
echo.

where python >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed!
    echo Please install Python 3.10 - 3.13 from python.org and check "Add Python to PATH".
    pause
    exit /b 1
)

echo [1/4] Installing FFmpeg via Windows Package Manager...
winget install --id Gyan.FFmpeg -e --accept-package-agreements --accept-source-agreements

echo.
echo [2/4] Creating short virtual environment at C:\vdj-ai...
python -m venv C:\vdj-ai

echo.
echo [3/4] Checking for NVIDIA GPU and installing PyTorch + AI packages...
C:\vdj-ai\Scripts\python.exe -m pip install --upgrade pip

where nvidia-smi >nul 2>nul
if %errorlevel% equ 0 (
    echo   -> NVIDIA GPU detected! Installing CUDA-accelerated PyTorch...
    C:\vdj-ai\Scripts\python.exe -m pip install torch torchaudio --index-url https://pytorch.org
) else (
    echo   -> No NVIDIA GPU detected. Installing standard CPU PyTorch...
    C:\vdj-ai\Scripts\python.exe -m pip install torch torchaudio
)

C:\vdj-ai\Scripts\python.exe -m pip install all-in-one-infer mutagen

echo.
echo [4/4] Copying app files to C:\vdj-ai...
copy /Y "%~dp0gui_autocue.py" "C:\vdj-ai\gui_autocue.py" >nul
copy /Y "%~dp0run.bat" "C:\vdj-ai\run.bat" >nul
copy /Y "%~dp0gui_autocue.py" "C:\vdj-ai\gui_autocue.py" >nul
copy /Y "%~dp0run.bat" "C:\vdj-ai\run.bat" >nul

echo.
echo ============================================
echo   Installation Complete!
echo   Double-click run.bat anytime to launch.
echo ============================================
pause
