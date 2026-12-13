import ctypes
import os
import shutil
import subprocess
import sys


RUNTIME_DIRECTORY = r"C:\vdj-ai"
RUNTIME_PYTHON = os.path.join(RUNTIME_DIRECTORY, "Scripts", "python.exe")
RUNTIME_PYTHONW = os.path.join(RUNTIME_DIRECTORY, "Scripts", "pythonw.exe")


def bundle_directory():
    return getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))


def show_error(message):
    ctypes.windll.user32.MessageBoxW(0, message, "AI DJ Auto-Cue CUDA Launcher", 0x10)


def cuda_runtime_ready():
    if not os.path.isfile(RUNTIME_PYTHON):
        return False
    completed = subprocess.run(
        [
            RUNTIME_PYTHON,
            "-c",
            "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    return completed.returncode == 0


def install_runtime(source_directory):
    installer = os.path.join(source_directory, "install.bat")
    if not os.path.isfile(installer):
        raise FileNotFoundError("Bundled install.bat is missing")
    environment = os.environ.copy()
    environment["AUTOCUE_INSTALLER_NO_PAUSE"] = "1"
    completed = subprocess.run(
        ["cmd.exe", "/d", "/c", installer],
        cwd=source_directory,
        env=environment,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"CUDA runtime installation failed with exit code {completed.returncode}")


def copy_current_app(source_directory):
    os.makedirs(RUNTIME_DIRECTORY, exist_ok=True)
    for filename in ("gui_autocue.py", "train_turbo_model.py", "turbo_cuenet.pt", "turbo_cuenet.onnx"):
        source = os.path.join(source_directory, filename)
        if os.path.isfile(source):
            shutil.copy2(source, os.path.join(RUNTIME_DIRECTORY, filename))
    assets_source = os.path.join(source_directory, "assets")
    assets_target = os.path.join(RUNTIME_DIRECTORY, "assets")
    if os.path.isdir(assets_source):
        shutil.copytree(assets_source, assets_target, dirs_exist_ok=True)


def main():
    source_directory = bundle_directory()
    try:
        if not cuda_runtime_ready():
            install_runtime(source_directory)
        if not cuda_runtime_ready():
            raise RuntimeError("The CUDA runtime did not become available after installation")
        copy_current_app(source_directory)
        subprocess.Popen(
            [RUNTIME_PYTHONW, os.path.join(RUNTIME_DIRECTORY, "gui_autocue.py")],
            cwd=RUNTIME_DIRECTORY,
            close_fds=True,
        )
        return 0
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        show_error(str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
