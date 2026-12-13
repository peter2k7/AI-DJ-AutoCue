@echo off
title AI DJ Auto-Cue Installer
echo ============================================
echo   AI DJ Auto-Cue - One-Click Windows Setup
echo ============================================
echo.

set "PYTHON312=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not exist "%PYTHON312%" set "PYTHON312=%ProgramFiles%\Python312\python.exe"
if not exist "%PYTHON312%" (
    echo Installing Python 3.12...
    winget install --id Python.Python.3.12 -e --accept-package-agreements --accept-source-agreements
)
if not exist "%PYTHON312%" (
    echo [ERROR] Python 3.12 could not be installed automatically.
    echo Install Python 3.12 from python.org, then run install.bat again.
    if not defined AUTOCUE_INSTALLER_NO_PAUSE pause
    exit /b 1
)

echo [1/4] Installing FFmpeg via Windows Package Manager...
winget install --id Gyan.FFmpeg -e --accept-package-agreements --accept-source-agreements
winget install --id shinchiro.mpv -e --accept-package-agreements --accept-source-agreements

echo.
echo [2/4] Creating clean Python 3.12 environment at C:\vdj-ai...
"%PYTHON312%" -m venv --clear C:\vdj-ai

echo.
echo [3/4] Detecting GPU (NVIDIA CUDA / AMD Radeon / Intel Arc) and installing AI packages...
C:\vdj-ai\Scripts\python.exe -m pip install --upgrade pip

set "HAS_NVIDIA=0"
where nvidia-smi >nul 2>nul
if %errorlevel% equ 0 set "HAS_NVIDIA=1"
if exist "C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe" set "HAS_NVIDIA=1"
if "%HAS_NVIDIA%"=="1" (
    echo   -^> NVIDIA GPU detected! Replacing any stale CPU/DirectML Torch build with pinned CUDA PyTorch...
    C:\vdj-ai\Scripts\python.exe -m pip uninstall -y torch-directml torchvision
    C:\vdj-ai\Scripts\python.exe -m pip install --force-reinstall --no-cache-dir torch==2.4.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu124
    C:\vdj-ai\Scripts\python.exe -m pip install -r "%~dp0requirements-release-common.txt"
) else (
    echo   -^> Checking for AMD Radeon / Intel Arc GPU (DirectML) or CPU...
    C:\vdj-ai\Scripts\python.exe -m pip install -r "%~dp0requirements-release-windows.txt"
)

echo.
echo [4/4] Copying app files to C:\vdj-ai...
copy /Y "%~dp0gui_autocue.py" "C:\vdj-ai\gui_autocue.py" >nul
copy /Y "%~dp0run.bat" "C:\vdj-ai\run.bat" >nul
if not exist "C:\vdj-ai\assets" mkdir "C:\vdj-ai\assets"
if exist "%~dp0assets\powered-by-ixoye.png" copy /Y "%~dp0assets\powered-by-ixoye.png" "C:\vdj-ai\assets\powered-by-ixoye.png" >nul
if exist "%~dp0train_turbo_model.py" copy /Y "%~dp0train_turbo_model.py" "C:\vdj-ai\train_turbo_model.py" >nul
if exist "%~dp0turbo_cuenet.pt" copy /Y "%~dp0turbo_cuenet.pt" "C:\vdj-ai\turbo_cuenet.pt" >nul
if exist "%~dp0turbo_cuenet.onnx" copy /Y "%~dp0turbo_cuenet.onnx" "C:\vdj-ai\turbo_cuenet.onnx" >nul

echo.
echo ============================================
echo   Installation Complete!
echo   Double-click run.bat anytime to launch.
echo ============================================
if not defined AUTOCUE_INSTALLER_NO_PAUSE pause
