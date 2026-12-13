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
    ctypes.windll.user32.MessageBoxW(0, message, "AI DJ Auto-Cue Accelerated Launcher", 0x10)


def has_nvidia_gpu():
    candidates = [shutil.which("nvidia-smi"), r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"]
    return any(candidate and os.path.isfile(candidate) for candidate in candidates)


def runtime_backend():
    if not os.path.isfile(RUNTIME_PYTHON):
        return "none"
    completed = subprocess.run(
        [
            RUNTIME_PYTHON,
            "-c",
            (
                "import sys,torch; "
                "backend='cuda' if torch.cuda.is_available() else 'cpu'; "
                "dml=None; "
                "\ntry:\n import torch_directml; dml=torch_directml.device()\nexcept Exception: pass\n"
                "sys.stdout.write('directml' if dml is not None else backend)"
            ),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    if completed.returncode != 0:
        return "none"
    backend = completed.stdout.strip().casefold()
    return backend if backend in ("cuda", "directml", "cpu") else "none"


def runtime_is_suitable(backend):
    if backend == "cuda":
        return True
    if has_nvidia_gpu():
        return False
    return backend in ("directml", "cpu")


def install_runtime(source_directory):
    installer = os.path.join(source_directory, "install.bat")
    if not os.path.isfile(installer):
        raise FileNotFoundError("Bundled install.bat is missing")
    environment = os.environ.copy()
    environment["AUTOCUE_INSTALLER_NO_PAUSE"] = "1"
    log_directory = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "AI-DJ-AutoCue")
    os.makedirs(log_directory, exist_ok=True)
    log_path = os.path.join(log_directory, "runtime-install.log")
    with open(log_path, "w", encoding="utf-8", errors="replace") as log_file:
        completed = subprocess.run(
            ["cmd.exe", "/d", "/c", installer],
            cwd=source_directory,
            env=environment,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Accelerated runtime installation failed with exit code {completed.returncode}. "
            f"See {log_path}"
        )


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
        backend = runtime_backend()
        if not runtime_is_suitable(backend):
            try:
                install_runtime(source_directory)
            except (OSError, RuntimeError, subprocess.SubprocessError):
                backend = runtime_backend()
                if backend == "none":
                    raise
            backend = runtime_backend()
        if backend == "none":
            raise RuntimeError("No usable PyTorch runtime became available after installation")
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
