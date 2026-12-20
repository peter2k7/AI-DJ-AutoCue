import base64
import binascii
import atexit
import colorsys
import copy
import faulthandler
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from importlib import metadata as importlib_metadata
import glob
import io
import json
import math
import socket
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
import ctypes
from ctypes import wintypes
import urllib.error
import urllib.parse
import urllib.request
import tkinter as tk
from tkinter import filedialog, font as tkfont, messagebox, simpledialog, ttk
import customtkinter as ctk
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape as xml_escape
import numpy as np
import torch
import torchaudio
import allin1_infer
from PIL import Image, ImageDraw, ImageFont, ImageTk
from mutagen import File as MutagenFile
from mutagen.id3 import ID3, GEOB, ID3NoHeaderError
from mutagen.flac import FLAC
from mutagen.aiff import AIFF


_ACTIVE_MPV_PROCESSES = set()
_AUDIO_JOB_HANDLE = None


class _JobBasicLimitInformation(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", ctypes.c_ulong),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_ulong),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_ulong),
        ("SchedulingClass", ctypes.c_ulong),
    ]


class _IoCounters(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_ulonglong),
        ("WriteOperationCount", ctypes.c_ulonglong),
        ("OtherOperationCount", ctypes.c_ulonglong),
        ("ReadTransferCount", ctypes.c_ulonglong),
        ("WriteTransferCount", ctypes.c_ulonglong),
        ("OtherTransferCount", ctypes.c_ulonglong),
    ]


class _JobExtendedLimitInformation(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JobBasicLimitInformation),
        ("IoInfo", _IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def _ensure_audio_job():
    global _AUDIO_JOB_HANDLE
    if os.name != "nt" or _AUDIO_JOB_HANDLE is not None:
        return _AUDIO_JOB_HANDLE
    try:
        kernel32 = ctypes.windll.kernel32
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None
        information = _JobExtendedLimitInformation()
        information.BasicLimitInformation.LimitFlags = 0x2000
        kernel32.SetInformationJobObject.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_ulong,
        ]
        kernel32.SetInformationJobObject.restype = ctypes.c_int
        if not kernel32.SetInformationJobObject(
            job,
            9,
            ctypes.byref(information),
            ctypes.sizeof(information),
        ):
            kernel32.CloseHandle(job)
            return None
        _AUDIO_JOB_HANDLE = job
    except (AttributeError, OSError, TypeError, ValueError):
        return None
    return _AUDIO_JOB_HANDLE


def register_mpv_process(process):
    if process is None:
        return
    _ACTIVE_MPV_PROCESSES.add(process)
    job = _ensure_audio_job()
    if job is not None and os.name == "nt":
        try:
            ctypes.windll.kernel32.AssignProcessToJobObject(
                job,
                int(process._handle),
            )
        except (AttributeError, OSError, TypeError, ValueError):
            pass


def unregister_mpv_process(process):
    _ACTIVE_MPV_PROCESSES.discard(process)


def cleanup_mpv_processes():
    for process in list(_ACTIVE_MPV_PROCESSES):
        try:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=1.0)
        except (OSError, subprocess.TimeoutExpired):
            try:
                process.kill()
            except OSError:
                pass
    _ACTIVE_MPV_PROCESSES.clear()
    if os.name == "nt" and _AUDIO_JOB_HANDLE is not None:
        try:
            ctypes.windll.kernel32.CloseHandle(_AUDIO_JOB_HANDLE)
        except OSError:
            pass


atexit.register(cleanup_mpv_processes)

try:
    import torch_directml as _torch_dml
except Exception:
    _torch_dml = None

try:
    import onnxruntime as _ort
except Exception:
    _ort = None

try:
    from tkinterdnd2 import DND_ALL, DND_FILES, TkinterDnD
    try:
        from tkinterdnd2 import DND_TEXT
    except ImportError:
        DND_TEXT = "DND_Text"
except Exception:
    DND_ALL = None
    DND_FILES = None
    DND_TEXT = None
    TkinterDnD = None


_LOCAL_AUDIO_SUFFIXES = (".mp3", ".flac", ".aif", ".aiff", ".wav", ".m4a", ".aac", ".ogg")


def _drop_payload_fragments(drop_data, splitlist=None):
    original_text = None if isinstance(drop_data, (tuple, list)) else str(drop_data)
    if isinstance(drop_data, (tuple, list)):
        raw_items = [str(item) for item in drop_data]
    else:
        raw_items = []
        if splitlist is not None:
            try:
                raw_items = [str(item) for item in splitlist(str(drop_data))]
            except (tk.TclError, TypeError, ValueError):
                raw_items = []
        if not raw_items:
            raw_items = [str(drop_data)]
    fragments = []
    for raw_item in raw_items:
        values = [raw_item]
        stripped = raw_item.strip()
        if stripped.startswith(("{", "[")):
            try:
                decoded = json.loads(stripped)
                values = [
                    str(value)
                    for value in (
                        decoded if isinstance(decoded, list) else decoded.values()
                    )
                    if isinstance(value, (str, int, float))
                ] or values
            except (TypeError, ValueError, json.JSONDecodeError):
                pass
        for value in values:
            fragments.extend(
                fragment.strip()
                for fragment in re.split(r"[\r\n\0]+", str(value))
                if fragment.strip()
            )
        raw_fragment = raw_item.strip().strip("{}")
        if raw_fragment and raw_fragment not in fragments:
            fragments.append(raw_fragment)
    if original_text is not None:
        original_fragment = original_text.strip().strip("{}")
        if original_fragment and original_fragment not in fragments:
            fragments.append(original_fragment)
    return fragments


def _local_audio_path_candidates(payload):
    value = str(payload).strip().strip("{}\"'")
    decoded = urllib.parse.unquote(value)
    candidates = []
    if decoded.lower().startswith("file:"):
        parsed = urllib.parse.urlparse(decoded)
        path = urllib.request.url2pathname(parsed.path or parsed.netloc)
        if os.name == "nt" and re.match(r"^[\\/][A-Za-z]:[\\/]", path):
            path = path[1:]
        candidates.append(path)
    candidates.append(decoded)
    path_pattern = re.compile(
        r"(?i)(?<![A-Za-z0-9_])([A-Za-z]:[\\/][^\r\n\"']*?\.(?:mp3|flac|aif|aiff|wav|m4a|aac|ogg))"
    )
    candidates.extend(path_pattern.findall(decoded))
    uri_pattern = re.compile(
        r"(?i)(file://[^\r\n\"']*?\.(?:mp3|flac|aif|aiff|wav|m4a|aac|ogg))"
    )
    for uri in uri_pattern.findall(decoded):
        parsed = urllib.parse.urlparse(urllib.parse.unquote(uri))
        path = urllib.request.url2pathname(parsed.path or parsed.netloc)
        if os.name == "nt" and re.match(r"^[\\/][A-Za-z]:[\\/]", path):
            path = path[1:]
        candidates.append(path)
    return list(dict.fromkeys(str(item).strip().strip("{}\"'") for item in candidates if str(item).strip()))


def _widget_background(widget):
    if widget is None:
        return THEME["body"]
    try:
        style_name = str(widget.cget("style") or "TFrame")
        styled_bg = ttk.Style(widget).lookup(style_name, "background")
        if styled_bg:
            return styled_bg
    except (tk.TclError, AttributeError, ValueError):
        pass
    try:
        value = widget.cget("fg_color")
        if isinstance(value, (tuple, list)):
            value = value[1] if ctk.get_appearance_mode().lower() == "dark" and len(value) > 1 else value[0]
        if str(value).lower() == "transparent":
            parent = getattr(widget, "master", None)
            if parent is not None and parent is not widget:
                return _widget_background(parent)
        if value:
            return value
    except (tk.TclError, AttributeError, ValueError):
        pass
    for attribute in ("background", "bg"):
        try:
            value = str(widget.cget(attribute))
            if value:
                return value
        except (tk.TclError, AttributeError, ValueError):
            pass
    return THEME["body"]


class RoundedButton(ctk.CTkButton):
    _COLORS = {
        "Accent.TButton": ("#2786F3", "#3B94FF", "#FFFFFF"),
        "Danger.TButton": ("#C53B55", "#DA4B66", "#FFFFFF"),
        "default": ("#2A3442", "#34465A", "#E6EDF3"),
    }

    def __init__(self, master=None, text="", command=None, style=None, state="normal", width=None, **kwargs):
        palette = self._COLORS.get(style, self._COLORS["default"])
        textvariable = kwargs.pop("textvariable", None)
        resolved_text = str(textvariable.get() if textvariable is not None else text)
        kwargs.pop("takefocus", None)
        kwargs.pop("default", None)
        kwargs.pop("underline", None)
        kwargs.pop("padding", None)
        font = kwargs.pop("font", ("Segoe UI", 11, "bold"))
        height = int(kwargs.pop("height", 27))
        if width is not None:
            width = max(34, int(width) * 8 + 24)
        else:
            width = max(58, len(resolved_text) * 8 + 28)
        super().__init__(
            master,
            text=resolved_text,
            textvariable=textvariable,
            command=command,
            width=width,
            height=height,
            corner_radius=12,
            border_width=1,
            border_color="#40516A",
            border_spacing=5,
            fg_color=palette[0],
            hover_color=palette[1],
            bg_color=_widget_background(master),
            text_color=palette[2],
            text_color_disabled="#FFFFFF" if style == "Danger.TButton" else "#697582",
            font=font,
            state=state,
            **kwargs,
        )

    def configure(self, require_redraw=False, **kwargs):
        kwargs.pop("style", None)
        if "width" in kwargs:
            kwargs["width"] = max(34, int(kwargs["width"]) * 8 + 24)
        kwargs["border_color"] = "#40516A"
        return super().configure(require_redraw=require_redraw, **kwargs)

    config = configure

    def state(self, states=None):
        if states is None:
            return (str(self.cget("state")),)
        for item in states:
            if str(item) == "disabled":
                self.configure(state="disabled")
            elif str(item) == "!disabled":
                self.configure(state="normal")
        return (str(self.cget("state")),)


ctk.set_appearance_mode("dark")


def _enable_windows_dark_title_bar(window):
    if os.name != "nt":
        return
    try:
        window.update_idletasks()
        get_parent = ctypes.windll.user32.GetParent
        get_parent.restype = ctypes.c_void_p
        get_parent.argtypes = [ctypes.c_void_p]
        dwm_set = ctypes.windll.dwmapi.DwmSetWindowAttribute
        dwm_set.restype = ctypes.c_long
        dwm_set.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_uint]
        child_hwnd = int(window.winfo_id())
        try:
            parent_hwnd = get_parent(child_hwnd)
        except Exception:
            parent_hwnd = None
        hwnds = [h for h in (parent_hwnd, child_hwnd) if h]
        value = ctypes.c_int(1)
        DWMWA_USE_IMMERSIVE_DARK_MODE = 20
        DWMWA_USE_IMMERSIVE_DARK_MODE_BEFORE_20H1 = 19
        DWMWA_WINDOW_CORNER_PREFERENCE = 33
        DWMWA_CAPTION_COLOR = 35
        DWMWA_TEXT_COLOR = 36
        DWMWCP_ROUND = 2
        corner = ctypes.c_int(DWMWCP_ROUND)
        dark_caption = ctypes.c_int(0x0017110D)
        light_text = ctypes.c_int(0x00FCF6F0)
        for hwnd in hwnds:
            dwm_set(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, ctypes.byref(value), ctypes.sizeof(value))
            dwm_set(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE_BEFORE_20H1, ctypes.byref(value), ctypes.sizeof(value))
            dwm_set(hwnd, DWMWA_WINDOW_CORNER_PREFERENCE, ctypes.byref(corner), ctypes.sizeof(corner))
            dwm_set(hwnd, DWMWA_CAPTION_COLOR, ctypes.byref(dark_caption), ctypes.sizeof(dark_caption))
            dwm_set(hwnd, DWMWA_TEXT_COLOR, ctypes.byref(light_text), ctypes.sizeof(light_text))
    except Exception:
        pass


_APP_ICON_REF = None


def _set_app_icon(window):
    """Generate and apply a blue waveform app/title-bar icon."""
    global _APP_ICON_REF
    try:
        size = 64
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle((2, 2, size - 3, size - 3), radius=14, fill=(15, 23, 42, 255))
        bars = ["#1F6FEB", "#2F81F7", "#58A6FF", "#3B82F6", "#2F81F7", "#58A6FF", "#1F6FEB", "#3B82F6"]
        heights = [20, 38, 28, 48, 30, 44, 24, 36]
        n = len(bars)
        bw = (size - 16) / n
        for i, color in enumerate(bars):
            x0 = 8 + i * bw + 1
            x1 = 8 + (i + 1) * bw - 1
            h = heights[i]
            y0 = (size - h) // 2
            y1 = (size + h) // 2
            r, g, b = _hex_to_rgb(color)
            draw.rounded_rectangle((x0, y0, x1, y1), radius=3, fill=(r, g, b, 255))
        icon_path = os.path.join(tempfile.gettempdir(), "ai_dj_autocue_icon.png")
        img.save(icon_path)
        _APP_ICON_REF = tk.PhotoImage(file=icon_path)
        window.iconphoto(True, _APP_ICON_REF)
    except Exception:
        pass


_UI_ICON_CACHE = {}


def _ui_control_icon(kind):
    cached = _UI_ICON_CACHE.get(kind)
    if cached is not None:
        return cached
    image = Image.new("RGBA", (24, 24), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    color = (190, 207, 226, 255)
    if kind == "folder":
        draw.rounded_rectangle((2, 6, 22, 20), radius=3, fill=color)
        draw.rounded_rectangle((3, 3, 12, 9), radius=2, fill=color)
        draw.line((5, 10, 20, 10), fill=(45, 61, 82, 255), width=2)
    elif kind == "file":
        draw.rounded_rectangle((5, 2, 19, 22), radius=2, fill=color)
        draw.polygon(((13, 2), (19, 8), (13, 8)), fill=(112, 137, 164, 255))
        for y in (11, 15, 19):
            draw.line((8, y, 16, y), fill=(45, 61, 82, 255), width=1)
    elif kind in ("speaker", "speaker_muted"):
        draw.polygon(((2, 8), (7, 8), (12, 3), (12, 21), (7, 16), (2, 16)), fill=color)
        draw.arc((10, 5, 20, 19), 300, 60, fill=color, width=2)
        draw.arc((13, 8, 22, 16), 300, 60, fill=color, width=2)
        if kind == "speaker_muted":
            draw.line((2, 2, 22, 22), fill=(218, 75, 102, 255), width=3)
    icon = ctk.CTkImage(light_image=image, dark_image=image, size=(18, 18))
    _UI_ICON_CACHE[kind] = icon
    return icon


_WAVE_CHIP_CACHE = {}

THEME = {
    "window": "#0A111C",
    "body": "#0F1626",
    "card": "#1E2736",
    "card_alt": "#1C2534",
    "control": "#222E3E",
    "control_hover": "#2B384A",
    "entry": "#111926",
    "border": "#273341",
    "text": "#E6EDF7",
    "muted": "#8F9CAF",
    "accent": "#2F81F7",
    "accent_hover": "#58A6FF",
    "danger": "#C53B55",
}


class RoundedCard(ctk.CTkFrame):
    def __init__(self, master=None, title=None, padding=(10, 7), **kwargs):
        kwargs.setdefault("fg_color", THEME["card"])
        kwargs.setdefault("border_width", 1)
        kwargs.setdefault("border_color", THEME["border"])
        kwargs.setdefault("corner_radius", 12)
        super().__init__(master, **kwargs)
        self._title_label = None
        content_top_pad = padding[1]
        if title:
            self._title_label = ctk.CTkLabel(
                self,
                text=title,
                text_color=THEME["text"],
                font=("Segoe UI", 13, "bold"),
                anchor="w",
            )
            self._title_label.pack(fill="x", padx=padding[0], pady=(padding[1], 3))
            content_top_pad = 0
        self.content = ctk.CTkFrame(
            self,
            fg_color="transparent",
            corner_radius=10,
        )
        self.content.pack(fill="both", expand=True, padx=padding[0], pady=(content_top_pad, padding[1]))


def _hex_to_rgb(value):
    value = str(value).strip().lstrip("#")
    if len(value) != 6:
        return (58, 68, 84)
    return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))


def _track_bpm_key(track):
    if not isinstance(track, dict):
        return ""
    details = []
    try:
        bpm = float(track.get("bpm", 0.0) or 0.0)
    except (TypeError, ValueError):
        bpm = 0.0
    if bpm > 0:
        details.append(f"{bpm:.1f} BPM")
    key = str(track.get("key") or track.get("musical_key") or "").strip()
    if key:
        details.append(f"Key {key}")
    return " · ".join(details)


def _audio_output_label():
    if os.name == "nt":
        return "WASAPI · Default Device"
    if sys.platform == "darwin":
        return "CoreAudio · Default Device"
    return "System Audio · Default Device"


def _audio_output_options():
    options = [("", _audio_output_label())]
    if MPV_BIN == "mpv" and shutil.which("mpv") is None:
        return options
    try:
        result = subprocess.run(
            [MPV_BIN, "--audio-device=help", "--no-config"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=8,
            check=False,
        )
        for line in str(result.stdout or "").splitlines():
            match = re.search(r"['\"]([^'\"]+)['\"]\s*(?:\((.*?)\))?", line)
            if not match:
                continue
            device_id = match.group(1).strip()
            description = (match.group(2) or device_id).strip()
            if not device_id or device_id == "auto":
                continue
            label = description if len(description) <= 44 else description[:41] + "..."
            options.append((device_id, f"{label} · {device_id.split('/', 1)[0]}"))
    except (OSError, subprocess.SubprocessError):
        pass
    deduped = []
    seen = set()
    for device_id, label in options:
        if device_id in seen:
            continue
        seen.add(device_id)
        deduped.append((device_id, label))
    return deduped


def _chip_wave_image(
    label,
    color_hex,
    width=170,
    height=72,
    dark_text=True,
    cue_time="",
):
    key = (
        str(label),
        str(color_hex).lower(),
        int(width),
        int(height),
        bool(dark_text),
        str(cue_time),
    )
    cached = _WAVE_CHIP_CACHE.get(key)
    if cached is not None:
        return cached
    r, g, b = _hex_to_rgb(color_hex)
    img = Image.new("RGBA", (width, height), (r, g, b, 255))
    draw = ImageDraw.Draw(img, "RGBA")
    mid = height // 2
    amp = max(3, height // 4)
    for x in range(0, width, 4):
        y = int(mid + amp * (0.55 if (x // 8) % 2 == 0 else -0.55))
        h = max(2, (x * 7) % (amp + 2))
        draw.line((x, y - h, x, y + h), fill=(255, 255, 255, 52), width=1)
    draw.rectangle((0, 0, width - 1, height - 1), outline=(255, 255, 255, 28), width=1)
    text_color = (17, 24, 31, 255) if dark_text else (255, 255, 255, 255)
    try:
        label_font = ImageFont.truetype("segoeuib.ttf", 13)
        time_font = ImageFont.truetype("segoeuib.ttf", 10)
    except OSError:
        label_font = ImageFont.load_default()
        time_font = ImageFont.load_default()
    draw.text(
        (width / 2, height * (0.34 if cue_time else 0.5)),
        str(label),
        anchor="mm",
        fill=text_color,
        font=label_font,
    )
    if cue_time:
        draw.text(
            (10, height - 7),
            str(cue_time),
            anchor="ls",
            fill=text_color,
            font=time_font,
        )
    ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=(width, height))
    _WAVE_CHIP_CACHE[key] = ctk_img
    return ctk_img


def _shade_hex(color_hex, factor):
    r, g, b = _hex_to_rgb(color_hex)
    if factor >= 0:
        r = int(r + (255 - r) * factor)
        g = int(g + (255 - g) * factor)
        b = int(b + (255 - b) * factor)
    else:
        f = 1.0 + factor
        r, g, b = int(r * f), int(g * f), int(b * f)
    r, g, b = max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b))
    return f"#{r:02X}{g:02X}{b:02X}"


class CuePreviewBar(tk.Canvas):
    """Canvas-drawn cue chip strip with labels and cue timestamps."""

    _WAVE_PATTERN = [
        0.30, 0.52, 0.74, 0.46, 0.88, 0.60, 0.34, 0.68, 0.92, 0.50,
        0.40, 0.80, 0.58, 0.96, 0.44, 0.70, 0.36, 0.84, 0.54, 0.64,
        0.42, 0.90, 0.48, 0.76, 0.32, 0.62, 0.86, 0.50, 0.72, 0.38,
    ]

    def __init__(self, master=None, on_click=None, click_with_index=False, height=34, gap=4, bg="#182235"):
        super().__init__(master, height=height, bd=0, highlightthickness=0, bg=bg)
        self._on_click = on_click
        self._click_with_index = bool(click_with_index)
        self._chips = []
        self._gap = gap
        self.bind("<Configure>", lambda _e: self._redraw())
        self.bind("<Button-1>", self._handle_click)

    def _handle_click(self, event):
        if callable(self._on_click):
            if self._click_with_index and self._chips:
                gap = self._gap
                chip_width = (max(1, self.winfo_width()) - gap * (len(self._chips) - 1)) / float(len(self._chips))
                index = max(0, min(len(self._chips) - 1, int(event.x / max(1.0, chip_width + gap))))
                self._on_click(index)
                return
            try:
                self._on_click()
            except Exception:
                pass

    def set_chips(self, chips):
        self._chips = list(chips)
        self._redraw()

    def _rounded_rect(self, x0, y0, x1, y1, r, **kwargs):
        r = max(0, min(r, (x1 - x0) / 2, (y1 - y0) / 2))
        points = [
            x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r,
            x1, y1 - r, x1, y1, x1 - r, y1, x0 + r, y1,
            x0, y1, x0, y1 - r, x0, y0 + r, x0, y0,
        ]
        return self.create_polygon(points, smooth=True, **kwargs)

    def _redraw(self):
        self.delete("all")
        chips = self._chips
        n = len(chips)
        if n == 0:
            return
        w = self.winfo_width()
        h = self.winfo_height()
        if w <= 1 or h <= 1:
            return
        gap = self._gap
        chip_w = (w - gap * (n - 1)) / float(n)
        pattern = self._WAVE_PATTERN
        plen = len(pattern)
        for i, chip in enumerate(chips):
            if len(chip) >= 4:
                label, color, dark_text, cue_time = chip[:4]
            else:
                label, color, dark_text = chip[:3]
                cue_time = ""
            x0 = i * (chip_w + gap)
            x1 = x0 + chip_w
            self._rounded_rect(x0, 1, x1, h - 1, 13, fill=color, outline="")
            mid = h / 2.0
            amp = max(4, (h - 8) / 2.0)
            wave_color = _shade_hex(color, -0.30)
            step = 3
            x = x0 + 6
            pi = i * 3
            text = str(label)
            cx = (x0 + x1) / 2.0
            text_half_width = max(18, len(text) * 6.2) / 2.0
            text_left = cx - text_half_width - 5
            text_right = cx + text_half_width + 5
            while x < x1 - 6:
                if x < text_left or x > text_right:
                    bar = 1.5 + amp * pattern[pi % plen]
                    self.create_line(x, mid - bar, x, mid + bar, fill=wave_color, width=1)
                x += step
                pi += 1
            text_color = "#11181F"
            self.create_text(
                cx,
                h * 0.5,
                text=text,
                fill=text_color,
                font=("Segoe UI", 11, "bold"),
            )
            if cue_time:
                self.create_text(
                    x0 + 9,
                    h - 4,
                    text=str(cue_time),
                    anchor="sw",
                    fill=text_color,
                    font=("Segoe UI", 9, "bold"),
                )


class WaveCueButton(tk.Canvas):
    _WAVE_PATTERN = CuePreviewBar._WAVE_PATTERN

    def __init__(self, master, label, color, cue_time, command, height=68):
        super().__init__(
            master,
            height=height,
            bd=0,
            highlightthickness=0,
            bg=THEME["card"],
            cursor="hand2",
        )
        self.label = str(label)
        self.color = str(color)
        self.cue_time = str(cue_time)
        self.command = command
        self.bind("<Configure>", lambda _event: self._draw())
        self.bind("<Button-1>", self._activate)

    def _activate(self, _event=None):
        if callable(self.command):
            self.command()

    def _rounded_rect(self, x0, y0, x1, y1, radius, **kwargs):
        radius = max(
            0,
            min(radius, (x1 - x0) / 2.0, (y1 - y0) / 2.0),
        )
        return self.create_polygon(
            [
                x0 + radius, y0, x1 - radius, y0,
                x1, y0, x1, y0 + radius,
                x1, y1 - radius, x1, y1,
                x1 - radius, y1, x0 + radius, y1,
                x0, y1, x0, y1 - radius,
                x0, y0 + radius, x0, y0,
            ],
            smooth=True,
            splinesteps=18,
            **kwargs,
        )

    def _draw(self):
        self.delete("all")
        width = max(1, self.winfo_width())
        height = max(1, self.winfo_height())
        self._rounded_rect(
            1,
            1,
            width - 1,
            height - 1,
            14,
            fill=self.color,
            outline="",
        )
        wave_color = _shade_hex(self.color, -0.30)
        text_width = max(28, len(self.label) * 6.8)
        text_left = width / 2.0 - text_width / 2.0 - 6
        text_right = width / 2.0 + text_width / 2.0 + 6
        x = 7.0
        index = len(self.label) * 3
        pattern = self._WAVE_PATTERN
        mid = height / 2.0
        amplitude = max(7.0, height * 0.38)
        while x < width - 7:
            if x < text_left or x > text_right:
                bar = 2 + amplitude * pattern[index % len(pattern)]
                self.create_line(
                    x,
                    mid - bar,
                    x,
                    mid + bar,
                    fill=wave_color,
                    width=1,
                )
            x += 3
            index += 1
        self.create_text(
            width / 2.0,
            height * 0.34,
            text=self.label,
            fill="#11181F",
            font=("Segoe UI", 12, "bold"),
        )
        self.create_text(
            10,
            height - 7,
            text=self.cue_time,
            anchor="sw",
            fill="#11181F",
            font=("Segoe UI", 9, "bold"),
        )


class DeckVuMeter(tk.Canvas):
    def __init__(self, master, height=150):
        super().__init__(
            master,
            width=24,
            height=height,
            bg=THEME["card"],
            bd=0,
            highlightthickness=0,
        )
        self.levels = (0.0, 0.0)

    def set_levels(self, left, right):
        self.levels = (
            max(0.0, min(1.0, float(left))),
            max(0.0, min(1.0, float(right))),
        )
        self._draw()

    def _draw(self):
        self.delete("all")
        width = max(24, self.winfo_width())
        height = max(150, self.winfo_height())
        gap = 3
        channel_width = max(6, (width - gap - 4) // 2)
        segment_count = 12
        segment_height = max(4, (height - 18) // segment_count - 2)
        for channel, value in enumerate(self.levels):
            x0 = 2 + channel * (channel_width + gap)
            x1 = x0 + channel_width
            for index in range(segment_count):
                y1 = height - 9 - index * (segment_height + 2)
                y0 = y1 - segment_height
                active = index < int(round(value * segment_count))
                if index >= 10:
                    color = "#DA4B66"
                elif index >= 7:
                    color = "#F2B84B"
                else:
                    color = "#45D483"
                self.create_rectangle(
                    x0,
                    y0,
                    x1,
                    y1,
                    fill=color if active else "#26313F",
                    outline="",
                )
            self.create_text(
                (x0 + x1) / 2,
                5,
                text="L" if channel == 0 else "R",
                fill=THEME["muted"],
                font=("Segoe UI", 7, "bold"),
            )


def _beat_bar_position(position, bpm, grid_anchor=None, beats_per_bar=4):
    try:
        bpm = float(bpm)
        position = float(position)
        beats_per_bar = int(beats_per_bar)
    except (TypeError, ValueError):
        return None
    if not 30.0 <= bpm <= 300.0 or beats_per_bar < 1:
        return None
    try:
        anchor = float(grid_anchor) if grid_anchor is not None else 0.0
    except (TypeError, ValueError):
        anchor = 0.0
    beat_index = max(0, int(math.floor((position - anchor) * bpm / 60.0 + 0.000001)))
    return beat_index // beats_per_bar + 1, beat_index % beats_per_bar + 1


def _phrase_position(bar, bars_per_phrase=16):
    try:
        bar = max(1, int(bar))
        bars_per_phrase = max(1, int(bars_per_phrase))
    except (TypeError, ValueError):
        return None
    phrase = (bar - 1) // bars_per_phrase + 1
    phrase_bar = (bar - 1) % bars_per_phrase + 1
    return phrase, phrase_bar


def _bar_count_text(total_beats):
    try:
        total_beats = max(1, int(total_beats))
    except (TypeError, ValueError):
        return "—"
    bar = (total_beats - 1) // 4
    beat = (total_beats - 1) % 4 + 1
    return f"{bar}.{beat}"


def _phrase_progress(total_beats, phrase_bars):
    try:
        total_beats = max(1, int(total_beats))
        phrase_bars = max(1, int(phrase_bars))
    except (TypeError, ValueError):
        return 0.0
    phrase_beats = phrase_bars * 4
    phrase_beat = (total_beats - 1) % phrase_beats + 1
    return phrase_beat / phrase_beats


def _phrase_boundary_time(phrase_number, phrase_bars, bpm, grid_anchor, offset_bars=0):
    try:
        phrase_number = int(phrase_number)
        phrase_bars = max(1, int(phrase_bars))
        bpm = float(bpm)
        grid_anchor = float(grid_anchor)
        offset_bars = int(offset_bars)
    except (TypeError, ValueError):
        return 0.0
    if not 30.0 <= bpm <= 300.0:
        return float(grid_anchor)
    return grid_anchor + (offset_bars + phrase_number * phrase_bars) * 4.0 * 60.0 / bpm


def _phrase_grid_marker(beat_number, phrase_bars, offset_bars=0):
    try:
        phrase_bars = max(1, int(phrase_bars))
        beat_number = int(beat_number)
        offset_bars = int(offset_bars)
    except (TypeError, ValueError):
        return False, 0
    relative = beat_number - offset_bars * 4
    if relative % (phrase_bars * 4) != 0:
        return False, 0
    return True, relative // (phrase_bars * 4) + 1


class BeatBarIndicator(tk.Canvas):
    def __init__(
        self,
        master,
        deck_label="",
        width=178,
        height=64,
        playback_provider=None,
        phrase_bars=16,
        on_phrase_bars_changed=None,
        compact=False,
    ):
        super().__init__(
            master,
            width=width,
            height=height,
            bg=_widget_background(master) if compact else THEME["body"],
            bd=0,
            highlightthickness=0,
        )
        self.deck_label = str(deck_label)
        self.playback_provider = playback_provider
        self.on_phrase_bars_changed = on_phrase_bars_changed
        self.compact = bool(compact)
        try:
            self.phrase_bars = max(4, min(32, int(phrase_bars)))
        except (TypeError, ValueError):
            self.phrase_bars = 16
        if self.phrase_bars not in (4, 8, 16, 32):
            self.phrase_bars = 16
        self.phrase_bars_var = tk.StringVar(value=str(self.phrase_bars))
        if self.compact:
            self.phrase_bars_button = ctk.CTkButton(
                self,
                textvariable=self.phrase_bars_var,
                command=self._cycle_phrase_bars,
                width=39,
                height=22,
                corner_radius=7,
                fg_color="#2A3442",
                hover_color="#34465A",
                text_color="#FFFFFF",
                bg_color=_widget_background(master),
                font=("Segoe UI", 7, "bold"),
            )
            self.phrase_bars_button.place(x=53, y=20)
        else:
            self.phrase_bars_button = ttk.Button(
                self,
                textvariable=self.phrase_bars_var,
                command=self._cycle_phrase_bars,
                width=3,
            )
            self.phrase_bars_button.place(x=110, y=5)
        Tooltip(self.phrase_bars_button, "Click to cycle phrase length: 4, 8, 16, 32 bars")
        self._last_state = None
        self._base_position = 0.0
        self._sampled_at = 0.0
        self._bpm = 0.0
        self._grid_anchor = None
        self._playing = False
        self._rate = 0.0
        self._last_input_position = None
        self._tick_after = None
        self.bind("<Configure>", lambda _event: self._draw())
        self._tick_after = self.after(30, self._tick)

    def destroy(self):
        if self._tick_after is not None:
            try:
                self.after_cancel(self._tick_after)
            except tk.TclError:
                pass
            self._tick_after = None
        super().destroy()

    def _cycle_phrase_bars(self):
        options = (4, 8, 16, 32)
        current_index = options.index(self.phrase_bars) if self.phrase_bars in options else 2
        selected = options[(current_index + 1) % len(options)]
        self.phrase_bars = selected
        self.phrase_bars_var.set(str(selected))
        self._draw()
        if callable(self.on_phrase_bars_changed):
            self.on_phrase_bars_changed(selected)

    @staticmethod
    def _rounded_perimeter_points(x0, y0, x1, y1, radius, progress):
        radius = max(0, min(radius, (x1 - x0) / 2.0, (y1 - y0) / 2.0))
        progress = max(0.0, min(1.0, float(progress)))
        points = []

        def add(x, y):
            point = (round(x, 2), round(y, 2))
            if not points or points[-1] != point:
                points.append(point)

        def line(start, end, steps=8):
            for index in range(steps):
                ratio = index / float(steps)
                add(
                    start[0] + (end[0] - start[0]) * ratio,
                    start[1] + (end[1] - start[1]) * ratio,
                )

        def arc(center_x, center_y, start_angle, end_angle, steps=10):
            for index in range(steps):
                angle = math.radians(start_angle + (end_angle - start_angle) * index / steps)
                add(
                    center_x + math.cos(angle) * radius,
                    center_y + math.sin(angle) * radius,
                )

        top_start = ((x0 + x1) / 2.0, y0)
        line(top_start, (x1 - radius, y0), 14)
        arc(x1 - radius, y0 + radius, -90, 0)
        line((x1, y0 + radius), (x1, y1 - radius), 12)
        arc(x1 - radius, y1 - radius, 0, 90)
        line((x1 - radius, y1), (x0 + radius, y1), 14)
        arc(x0 + radius, y1 - radius, 90, 180)
        line((x0, y1 - radius), (x0, y0 + radius), 12)
        arc(x0 + radius, y0 + radius, 180, 270)
        line((x0 + radius, y0), top_start, 14)
        add(*top_start)
        visible = max(2, int(math.ceil(len(points) * progress)))
        return points[:visible]

    def _rounded_rect(self, x0, y0, x1, y1, radius, **kwargs):
        radius = max(0, min(radius, (x1 - x0) / 2.0, (y1 - y0) / 2.0))
        return self.create_polygon(
            [
                x0 + radius, y0, x1 - radius, y0,
                x1, y0, x1, y0 + radius,
                x1, y1 - radius, x1, y1,
                x1 - radius, y1, x0 + radius, y1,
                x0, y1, x0, y1 - radius,
                x0, y0 + radius, x0, y0,
            ],
            smooth=True,
            splinesteps=18,
            **kwargs,
        )

    def set_playback(self, position, bpm, grid_anchor=None, playing=False, rate=1.0):
        try:
            input_position = max(0.0, float(position))
        except (TypeError, ValueError):
            input_position = 0.0
        playing = bool(playing)
        try:
            playback_rate = max(0.0, float(rate)) if playing else 0.0
        except (TypeError, ValueError):
            playback_rate = 1.0 if playing else 0.0
        if playing and playback_rate <= 0.0:
            playback_rate = 1.0
        position_changed = (
            self._last_input_position is None
            or abs(input_position - self._last_input_position) >= 0.0001
        )
        timing_changed = (
            bpm != self._bpm
            or grid_anchor != self._grid_anchor
            or playing != self._playing
            or abs(playback_rate - self._rate) >= 0.001
        )
        if position_changed or timing_changed:
            self._base_position = input_position
            self._sampled_at = time.monotonic()
            self._last_input_position = input_position
            self._bpm = bpm
            self._grid_anchor = grid_anchor
            self._playing = playing
            self._rate = playback_rate
        self._refresh_phase()

    def _refresh_phase(self):
        elapsed = max(0.0, time.monotonic() - self._sampled_at)
        position = self._base_position + elapsed * self._rate
        state = (
            _beat_bar_position(position, self._bpm, self._grid_anchor),
            self._playing,
        )
        if state != self._last_state:
            self._last_state = state
            self._draw()

    def _tick(self):
        self._tick_after = None
        try:
            if not self.winfo_exists():
                return
            if callable(self.playback_provider):
                playback = self.playback_provider()
                if playback is not None:
                    self.set_playback(*playback)
            self._refresh_phase()
            self._tick_after = self.after(30, self._tick)
        except (tk.TclError, TypeError, ValueError):
            return

    def _draw(self):
        self.delete("all")
        width = max(1, self.winfo_width())
        height = max(1, self.winfo_height())
        phase, playing = self._last_state or (None, False)
        if phase is not None:
            phrase, phrase_bar = _phrase_position(phase[0], self.phrase_bars)
            active_beat = phase[1] if playing else 0
        else:
            phrase, phrase_bar, active_beat = None, 0, 0
        if not self.compact:
            self._rounded_rect(
                1,
                1,
                width - 1,
                height - 1,
                12,
                fill=THEME["entry"],
                outline=THEME["border"],
                width=1,
            )
        if phase is not None:
            total_beat = (phase[0] - 1) * 4 + phase[1]
            progress = _phrase_progress(total_beat, self.phrase_bars)
            progress_color = "#39D98A" if phrase_bar <= self.phrase_bars / 2 else "#FF3B4F"
            self.create_line(
                *BeatBarIndicator._rounded_perimeter_points(
                    2,
                    2,
                    width - 2,
                    height - 2,
                    12,
                    progress,
                ),
                fill=progress_color,
                width=2,
                capstyle="round",
                joinstyle="round",
            )
        if self.compact:
            led_width = 14
            led_height = 11
            led_top = 5
            led_left = 10
            led_gap = 5
        else:
            led_width = 10
            led_height = min(16, max(10, height - 14))
            led_top = (height - led_height) / 2.0
            led_left = 7
            led_gap = 3
        for index in range(4):
            active = index + 1 == active_beat
            x0 = led_left + index * (led_width + led_gap)
            green_half = phase is None or phrase_bar <= self.phrase_bars / 2
            active_color = "#39D98A" if green_half else "#FF3B4F"
            fill = active_color if active else "#26353A" if green_half else "#3A2630"
            outline = "#75F0B3" if active and green_half else "#FF687A"
            self._rounded_rect(
                x0,
                led_top,
                x0 + led_width,
                led_top + led_height,
                led_width / 2.0,
                fill=fill,
                outline=outline if active else "#59404A",
                width=1,
            )
        if phase is None:
            beat_counter = "BEAT —"
            bar_counter = "BAR —"
            phrase_counter = "PHR—"
        else:
            bar, beat = phase
            total_beat = (bar - 1) * 4 + beat
            beat_counter = f"BEAT {total_beat:03d}"
            bar_counter = f"BAR {_bar_count_text(total_beat)}"
            phrase_counter = f"PHR {phrase:02d}"
        if self.compact:
            self.create_text(
                8,
                31,
                anchor="w",
                text="Bars:",
                fill=THEME["muted"],
                font=("Segoe UI", 7, "bold"),
            )
            self.create_text(
                90,
                10,
                anchor="w",
                text=f"P{phrase:02d}" if phase is not None else "P—",
                fill="#58A6FF" if phase is not None else THEME["muted"],
                font=("Segoe UI", 7, "bold"),
            )
            self.create_text(
                8,
                55,
                anchor="w",
                text=f"BEAT {total_beat:03d}" if phase is not None else "BEAT —",
                fill="#FFFFFF" if phase is not None else THEME["muted"],
                font=("Segoe UI", 8, "bold"),
            )
            self.create_text(
                66,
                55,
                anchor="w",
                text=(
                    f"BAR {_bar_count_text(total_beat)}"
                    if phase is not None
                    else "BAR —"
                ),
                fill="#FFFFFF" if phase is not None else THEME["muted"],
                font=("Segoe UI", 8, "bold"),
            )
            return
        self.create_text(
            62,
            18,
            anchor="w",
            text="Phrase:",
            fill=THEME["muted"],
            font=("Segoe UI", 7, "bold"),
        )
        readout_x = 62
        if self.deck_label:
            self.create_text(
                readout_x,
                40,
                anchor="w",
                text=self.deck_label,
                fill=THEME["muted"],
                font=("Segoe UI", 7, "bold"),
            )
            readout_x += 17
        self.create_text(
            readout_x,
            40,
            anchor="w",
            text=beat_counter,
            fill="#FFFFFF" if phase is not None else THEME["muted"],
            font=("Segoe UI", 8, "bold"),
        )
        self.create_text(
            readout_x,
            56,
            anchor="w",
            text=bar_counter,
            fill="#FFFFFF" if phase is not None else THEME["muted"],
            font=("Segoe UI", 8, "bold"),
        )
        self.create_text(
            readout_x + 63,
            56,
            anchor="w",
            text=phrase_counter,
            fill="#58A6FF" if phase is not None else THEME["muted"],
            font=("Segoe UI", 7, "bold"),
        )


class HorizontalVuMeter(tk.Canvas):
    def __init__(self, master, width=150, height=16):
        super().__init__(
            master,
            width=width,
            height=height,
            bg=THEME["card"],
            bd=0,
            highlightthickness=0,
        )
        self.level = 0.0

    def set_level(self, level):
        self.level = max(0.0, min(1.0, float(level)))
        self.delete("all")
        width = max(40, self.winfo_width())
        height = max(12, self.winfo_height())
        bars = 16
        gap = 2
        bar_width = max(2, (width - gap * (bars - 1) - 4) // bars)
        active = int(round(self.level * bars))
        for index in range(bars):
            if index >= 13:
                color = "#DA4B66"
            elif index >= 10:
                color = "#F2B84B"
            else:
                color = "#45D483"
            x0 = 2 + index * (bar_width + gap)
            self.create_rectangle(
                x0,
                3,
                x0 + bar_width,
                height - 3,
                fill=color if index < active else "#26313F",
                outline="",
            )


class CueWaveformPreview(tk.Canvas):
    def __init__(
        self,
        master=None,
        height=58,
        bg=THEME["card"],
        position_provider=None,
        highlight_sections=False,
        waveform_style="Modern",
        match_cue_colors=False,
    ):
        super().__init__(master, height=height, bd=0, highlightthickness=0, bg=bg)
        self.track = None
        self.peaks = None
        self._future = None
        self._poll_after = None
        self.position_provider = position_provider
        self.highlight_sections = highlight_sections
        self.waveform_style = waveform_style
        self.match_cue_colors = match_cue_colors
        self._last_position = None
        self._position_after = None
        self.bind("<Configure>", lambda _event: self._draw())
        self._position_after = self.after(100, self._tick_position)

    def destroy(self):
        if self._position_after is not None:
            try:
                self.after_cancel(self._position_after)
            except tk.TclError:
                pass
        return super().destroy()

    def _tick_position(self):
        self._position_after = None
        position = None
        if callable(self.position_provider):
            try:
                position = self.position_provider()
            except (AttributeError, RuntimeError, tk.TclError, TypeError, ValueError):
                position = None
        if position != self._last_position:
            self._last_position = position
            self._draw()
        try:
            self._position_after = self.after(80, self._tick_position)
        except tk.TclError:
            self._position_after = None

    def set_track(self, track):
        self.track = track if isinstance(track, dict) else None
        self.peaks = None
        self._future = None
        if self._poll_after is not None:
            try:
                self.after_cancel(self._poll_after)
            except tk.TclError:
                pass
            self._poll_after = None
        filepath = str(self.track.get("filepath", "")) if self.track else ""
        if filepath and os.path.isfile(filepath):
            self._future = prefetch_waveform(filepath)
            self.after(80, self._load_peaks)
        self._draw()

    def set_waveform_style(self, waveform_style):
        self.waveform_style = str(waveform_style or "Modern")
        self._draw()

    def _load_peaks(self):
        self._poll_after = None
        if self._future is None:
            return
        if not self._future.done():
            self._poll_after = self.after(120, self._load_peaks)
            return
        try:
            self.peaks = self._future.result()
        except Exception:
            self.peaks = []
        self._draw()

    def _draw(self):
        self.delete("all")
        width = max(1, self.winfo_width())
        height = max(1, self.winfo_height())
        self.create_rectangle(
            1, 1, max(2, width - 1), max(2, height - 1),
            outline="#40516A", fill="#101721",
        )
        if not self.track:
            self.create_text(
                width / 2, height / 2,
                text="Waveform preview appears when a track is loaded",
                fill=THEME["muted"],
                font=("Segoe UI", 10),
            )
            return
        if not self.peaks:
            self.create_line(8, height / 2, max(9, width - 8), height / 2, fill="#263446", width=1)
            return
        left, right = 6, max(7, width - 6)
        center = height / 2.0
        plot_width = max(1, right - left)
        cues = self.track.get("ai_cues") or self.track.get("cues") or []
        duration = float(self.track.get("duration", 0.0) or 0.0)
        ordered_cues = []
        if duration > 0 and cues and (self.highlight_sections or self.match_cue_colors):
            for cue in cues:
                try:
                    if len(cue) > 2 and str(cue[2]).startswith("#"):
                        ordered_cues.append(
                            (max(0.0, min(duration, float(cue[0]))), str(cue[2]))
                        )
                except (TypeError, ValueError, IndexError):
                    continue
            ordered_cues.sort(key=lambda item: item[0])
        if self.highlight_sections and duration > 0:
            for index, (start, color) in enumerate(ordered_cues):
                end = ordered_cues[index + 1][0] if index + 1 < len(ordered_cues) else duration
                x1 = left + (start / duration) * plot_width
                x2 = left + (end / duration) * plot_width
                self.create_rectangle(
                    x1,
                    3,
                    max(x1 + 1, x2),
                    height - 3,
                    fill=_shade_hex(color, -0.82),
                    outline="",
                )
        bars = max(1, int(plot_width / 2))
        for index in range(bars):
            peak_index = min(len(self.peaks) - 1, int(index * len(self.peaks) / bars))
            sample = self.peaks[peak_index]
            if isinstance(sample, (tuple, list)) and len(sample) >= 4:
                peak, low, mid, high = map(float, sample[:4])
                if low >= mid and low >= high:
                    color = "#45D483"
                elif mid >= high:
                    color = "#4796FF"
                else:
                    color = "#F06A77"
            else:
                peak = float(sample or 0.0)
                color = "#58A6FF"
            x = left + index * 2
            amplitude = max(1.0, peak * (height * 0.42))
            style = self.waveform_style.lower()
            if self.match_cue_colors and duration > 0 and ordered_cues:
                sample_time = (index / max(1, bars - 1)) * duration
                for cue_time, cue_color in reversed(ordered_cues):
                    if sample_time >= cue_time:
                        color = cue_color
                        break
            if style == "centered":
                self.create_line(
                    x, center - amplitude, x, center + amplitude,
                    fill=color, width=1,
                )
            elif style == "flat bottom":
                self.create_line(
                    x, height - 4, x, max(3, height - 4 - amplitude * 2),
                    fill="#58A6FF", width=1,
                )
            elif style == "beats":
                self.create_line(
                    x, height - 4, x, max(3, height - 4 - amplitude * 2),
                    fill="#2DD4BF", width=1,
                )
                if index % 16 == 0:
                    self.create_line(x, 3, x, height - 3, fill="#1F4A50", width=1)
            else:
                self.create_line(x, center - amplitude, x, center + amplitude, fill=color, width=1)
        if duration > 0:
            for cue in cues:
                try:
                    position = max(0.0, min(1.0, float(cue[0]) / duration))
                except (TypeError, ValueError, IndexError):
                    continue
                x = left + position * plot_width
                color = str(cue[2]) if len(cue) > 2 and str(cue[2]).startswith("#") else "#FFFFFF"
                self.create_line(x, 3, x, height - 3, fill=color, width=2)
            if self._last_position is not None:
                position = max(0.0, min(1.0, float(self._last_position) / duration))
                x = left + position * plot_width
                self.create_line(x, 2, x, height - 3, fill="#FFFFFF", width=2)
                self.create_polygon(
                    x - 5, 2, x + 5, 2, x, 9,
                    fill="#58A6FF", outline="#D8EEFF",
                )


def make_scrollable_body(parent, bg, padding=(0, 8)):
    """Wrap a notebook tab in a vertically scrollable inner frame so its
    content is never clipped regardless of window height. Returns the inner
    frame that content should be packed into."""
    canvas = tk.Canvas(parent, bg=bg, highlightthickness=0, bd=0)
    vbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=vbar.set)
    vbar.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)
    inner = ctk.CTkFrame(
        canvas,
        fg_color=bg,
        corner_radius=0,
        border_width=0,
    )
    inner._content_padding = ttk.Frame(inner, style="TFrame", padding=padding)
    inner._content_padding.pack(fill="both", expand=True)
    window_id = canvas.create_window((0, 0), window=inner, anchor="nw")

    vbar_visible = [True]

    def _sync_scrollbar():
        try:
            c_h = max(1, canvas.winfo_height())
            i_h = max(1, inner.winfo_reqheight())
        except Exception:
            return
        needs = i_h > c_h + 2
        if needs and not vbar_visible[0]:
            vbar.pack(side="right", fill="y")
            vbar_visible[0] = True
        elif not needs and vbar_visible[0]:
            vbar.pack_forget()
            vbar_visible[0] = False

    def _on_inner_config(_event=None):
        canvas.configure(scrollregion=canvas.bbox("all"))
        _sync_scrollbar()

    def _on_canvas_config(event):
        canvas.itemconfigure(window_id, width=event.width)
        _sync_scrollbar()

    def _on_wheel(event):
        canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    inner.bind("<Configure>", _on_inner_config)
    canvas.bind("<Configure>", _on_canvas_config)
    canvas.bind("<Enter>", lambda _e: canvas.bind_all("<MouseWheel>", _on_wheel))
    canvas.bind("<Leave>", lambda _e: canvas.unbind_all("<MouseWheel>"))
    return inner._content_padding


class RoundedEntry(ctk.CTkEntry):
    def __init__(self, master=None, **kwargs):
        kwargs.pop("style", None)
        kwargs.pop("padding", None)
        width = kwargs.pop("width", None)
        if width is not None:
            width = max(60, int(width) * 8 + 14)
        else:
            width = 140
        font = kwargs.pop("font", ("Segoe UI", 11))
        super().__init__(
            master,
            width=width,
            height=27,
            corner_radius=11,
            border_width=1,
            fg_color=THEME["entry"],
            bg_color=_widget_background(master),
            border_color=THEME["border"],
            text_color=THEME["text"],
            placeholder_text_color=THEME["muted"],
            font=font,
            **kwargs,
        )

    def configure(self, require_redraw=False, **kwargs):
        kwargs.pop("style", None)
        kwargs.pop("padding", None)
        if "width" in kwargs:
            kwargs["width"] = max(60, int(kwargs["width"]) * 8 + 14)
        if "state" in kwargs and kwargs["state"] == "readonly":
            kwargs["state"] = "normal"
        kwargs["border_color"] = "#40516A"
        return super().configure(require_redraw=require_redraw, **kwargs)

    config = configure

    def cget(self, attribute_name):
        if attribute_name == "text":
            return ""
        return super().cget(attribute_name)

    def state(self, states=None):
        if states is None:
            return (str(self.cget("state")),)
        for item in states:
            token = str(item)
            if token == "disabled":
                self.configure(state="disabled")
            elif token == "!disabled":
                self.configure(state="normal")
        return (str(self.cget("state")),)


class RoundedCombobox(ctk.CTkComboBox):
    def __init__(self, master=None, **kwargs):
        kwargs.pop("style", None)
        kwargs.pop("padding", None)
        self._selected_handlers = []
        self._postcommand = kwargs.pop("postcommand", None)
        width = kwargs.pop("width", None)
        if width is not None:
            width = max(74, int(width) * 9 + 24)
        else:
            width = 160
        values = kwargs.pop("values", [])
        state = kwargs.pop("state", "normal")
        font = kwargs.pop("font", ("Segoe UI", 11))
        textvariable = kwargs.pop("textvariable", None)
        super().__init__(
            master,
            width=width,
            height=27,
            corner_radius=12,
            border_width=1,
            fg_color=THEME["control"],
            bg_color=_widget_background(master),
            border_color="#40516A",
            button_color="#40516A",
            button_hover_color="#526A86",
            text_color=THEME["text"],
            dropdown_fg_color=THEME["card"],
            dropdown_hover_color=THEME["control"],
            dropdown_text_color=THEME["text"],
            state=state,
            values=list(values),
            font=font,
            variable=textvariable,
            command=self._on_selected,
            **kwargs,
        )
        self.bind("<Button-1>", self._before_open, add="+")

    def _draw(self, no_color_updates=False):
        super()._draw(no_color_updates)
        self._restore_right_border()

    def _restore_right_border(self):
        border_color = self._apply_appearance_mode(self._border_color)
        self._canvas.itemconfig(
            "border_parts_right",
            outline=border_color,
            fill=border_color,
        )

    def _before_open(self, _event=None):
        self.after_idle(self._restore_right_border)
        self.after(30, self._restore_right_border)
        self.after(120, self._restore_right_border)
        if callable(self._postcommand):
            try:
                self._postcommand()
            except Exception:
                pass

    def _on_selected(self, _value):
        event = types.SimpleNamespace(widget=self)
        for handler in list(self._selected_handlers):
            try:
                handler(event)
            except Exception:
                pass

    def bind(self, sequence=None, command=None, add=None):
        if sequence == "<<ComboboxSelected>>" and command is not None:
            if add == "+":
                self._selected_handlers.append(command)
            else:
                self._selected_handlers = [command]
            return "rounded-combobox-selected"
        return super().bind(sequence, command, add)

    def configure(self, require_redraw=False, **kwargs):
        kwargs.pop("style", None)
        kwargs.pop("padding", None)
        if "width" in kwargs:
            kwargs["width"] = max(74, int(kwargs["width"]) * 9 + 24)
        if "postcommand" in kwargs:
            self._postcommand = kwargs.pop("postcommand")
        if "values" in kwargs:
            kwargs["values"] = list(kwargs["values"])
        if "textvariable" in kwargs:
            kwargs["variable"] = kwargs.pop("textvariable")
        kwargs["border_color"] = "#40516A"
        return super().configure(require_redraw=require_redraw, **kwargs)

    config = configure

    def cget(self, attribute_name):
        if attribute_name == "text":
            return ""
        return super().cget(attribute_name)

    def state(self, states=None):
        if states is None:
            return (str(self.cget("state")),)
        for item in states:
            token = str(item)
            if token == "disabled":
                self.configure(state="disabled")
            elif token == "readonly":
                self.configure(state="readonly")
            elif token == "!disabled":
                self.configure(state="normal")
        return (str(self.cget("state")),)


class RoundedSpinbox(ctk.CTkFrame):
    def __init__(self, master=None, from_=0, to=10, increment=1, textvariable=None, width=4, state="normal", **kwargs):
        kwargs.pop("style", None)
        self._minimum = float(from_)
        self._maximum = float(to)
        self._increment = float(increment)
        self._state = state
        super().__init__(master, fg_color=THEME["card"], corner_radius=0, width=max(62, int(width) * 9 + 22), height=27)
        self._variable = textvariable or tk.StringVar()
        self.entry = ctk.CTkEntry(
            self, textvariable=self._variable, width=max(38, int(width) * 9),
            height=27, corner_radius=7, border_width=1,
            fg_color=THEME["entry"], border_color=THEME["border"],
            text_color=THEME["text"], font=("Segoe UI", 10), state=state,
        )
        self.entry.pack(side="left")
        stepper = ctk.CTkFrame(self, fg_color=THEME["entry"], corner_radius=0, width=19, height=27)
        stepper.pack(side="left", padx=(1, 0))
        stepper.pack_propagate(False)
        self.up_button = ctk.CTkButton(
            stepper, text="▲", width=18, height=12, corner_radius=3,
            fg_color=THEME["entry"], hover_color=THEME["control_hover"],
            text_color=THEME["muted"], font=("Segoe UI", 6),
            command=lambda: self._step(1), state=state,
        )
        self.up_button.pack(fill="x")
        self.down_button = ctk.CTkButton(
            stepper, text="▼", width=18, height=12, corner_radius=3,
            fg_color=THEME["entry"], hover_color=THEME["control_hover"],
            text_color=THEME["muted"], font=("Segoe UI", 6),
            command=lambda: self._step(-1), state=state,
        )
        self.down_button.pack(fill="x", pady=(1, 0))

    def _step(self, direction):
        try:
            value = float(self._variable.get())
        except (TypeError, ValueError):
            value = self._minimum
        value = max(self._minimum, min(self._maximum, value + direction * self._increment))
        self._variable.set(str(int(value)) if value.is_integer() else f"{value:g}")

    def configure(self, require_redraw=False, **kwargs):
        if "state" in kwargs:
            self._state = kwargs["state"]
            self.entry.configure(state=self._state)
            self.up_button.configure(state=self._state)
            self.down_button.configure(state=self._state)
        kwargs.pop("state", None)
        return super().configure(require_redraw=require_redraw, **kwargs)

    config = configure

    def state(self, states=None):
        if states is None:
            return (str(self._state),)
        self.configure(state=states[-1] if states else "normal")
        return states


class RoundedCheckbutton(ctk.CTkCheckBox):
    def __init__(self, master=None, **kwargs):
        kwargs.pop("style", None)
        variable = kwargs.pop("variable", None)
        text = kwargs.pop("text", "")
        command = kwargs.pop("command", None)
        state = kwargs.pop("state", "normal")
        font = kwargs.pop("font", ("Segoe UI", 11))
        super().__init__(
            master,
            text=text,
            variable=variable,
            command=command,
            state=state,
            font=font,
            height=18,
            bg_color=_widget_background(master),
            checkbox_width=15,
            checkbox_height=15,
            corner_radius=4,
            border_width=1,
            border_color="#3A4658",
            fg_color="#2F81F7",
            hover_color="#3B94FF",
            checkmark_color="#FFFFFF",
            text_color="#E6EDF3",
            **kwargs,
        )

    def configure(self, require_redraw=False, **kwargs):
        kwargs.pop("style", None)
        return super().configure(require_redraw=require_redraw, **kwargs)

    config = configure

    def state(self, states=None):
        if states is None:
            return (str(self.cget("state")),)
        for item in states:
            token = str(item)
            if token == "disabled":
                self.configure(state="disabled")
            elif token == "!disabled":
                self.configure(state="normal")
        return (str(self.cget("state")),)


class RoundedRadiobutton(ctk.CTkRadioButton):
    def __init__(self, master=None, **kwargs):
        kwargs.pop("style", None)
        variable = kwargs.pop("variable", None)
        value = kwargs.pop("value", None)
        command = kwargs.pop("command", None)
        font = kwargs.pop("font", ("Segoe UI", 11))
        super().__init__(
            master,
            text=kwargs.pop("text", ""),
            variable=variable,
            value=value,
            command=command,
            state=kwargs.pop("state", "normal"),
            font=font,
            bg_color=_widget_background(master),
            radiobutton_width=15,
            radiobutton_height=15,
            corner_radius=8,
            border_width_checked=4,
            border_width_unchecked=1,
            border_color="#4A596D",
            fg_color="#2F81F7",
            hover_color="#3B94FF",
            text_color="#E6EDF3",
            **kwargs,
        )

    def configure(self, require_redraw=False, **kwargs):
        kwargs.pop("style", None)
        return super().configure(require_redraw=require_redraw, **kwargs)

    config = configure

    def state(self, states=None):
        if states is None:
            return (str(self.cget("state")),)
        for item in states:
            if item == "disabled":
                self.configure(state="disabled")
            elif item == "!disabled":
                self.configure(state="normal")
        return tuple(states or ())


class SegmentedVolumeSlider(tk.Canvas):
    def __init__(self, master, variable, command=None, width=104, height=18, from_=0.0, to=1.0, full_width_accent=False):
        super().__init__(
            master,
            width=width,
            height=height,
            bg=_widget_background(master),
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        )
        self.variable = variable
        self.command = command
        self.minimum = float(from_)
        self.maximum = float(to)
        self.full_width_accent = bool(full_width_accent)
        self.enabled = True
        self._dragging = False
        self._trace_id = variable.trace_add("write", lambda *_args: self._draw())
        self.bind("<Configure>", lambda _event: self._draw())
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._drag)
        self.bind("<ButtonRelease-1>", self._release)

    def destroy(self):
        try:
            self.variable.trace_remove("write", self._trace_id)
        except tk.TclError:
            pass
        return super().destroy()

    def _draw(self):
        self.delete("all")
        width = max(1, self.winfo_width())
        height = max(1, self.winfo_height())
        left = 2.0
        top = 2.0
        right = max(2.0, float(width - 2))
        bottom = max(2.0, float(height - 2))
        try:
            raw_value = float(self.variable.get())
        except (TypeError, ValueError):
            raw_value = self.minimum
        span = max(1e-9, self.maximum - self.minimum)
        value = max(0.0, min(1.0, (raw_value - self.minimum) / span))
        radius = min(7.0, (bottom - top) / 2.0)
        self.create_polygon(
            [
                left + radius, top,
                right - radius, top,
                right, top,
                right, top + radius,
                right, bottom - radius,
                right, bottom,
                right - radius, bottom,
                left + radius, bottom,
                left, bottom,
                left, bottom - radius,
                left, top + radius,
                left, top,
                left + radius, top,
            ],
            smooth=True,
            splinesteps=18,
            fill=THEME["entry"],
            outline="",
        )
        bars = 12 if self.full_width_accent else 18
        gap = 2.0
        bar_width = max(1.5, (right - gap * (bars - 1) - 9.0) / bars)
        x = 5.0
        active_x = 5.0 + value * max(0.0, right - 9.0)
        for index in range(bars):
            fill = (
                "#7FA9D8"
                if self.enabled and (self.full_width_accent or x + bar_width <= active_x)
                else "#48586C"
            )
            for y in (height / 2.0 - 2.5, height / 2.0 + 2.5):
                self.create_line(
                    x,
                    y,
                    x + bar_width,
                    y,
                    fill=fill,
                    width=1,
                    capstyle=tk.ROUND,
                )
            x += bar_width + gap
        knob_x = max(3.0, min(right - 2.0, active_x))
        knob_color = "#D9E3EE" if self.enabled else "#697582"
        self.create_line(knob_x - 1.5, 2.0, knob_x - 1.5, bottom - 1.0, fill=knob_color, width=1)
        self.create_line(knob_x + 1.5, 2.0, knob_x + 1.5, bottom - 1.0, fill=knob_color, width=1)

    def set_enabled(self, enabled):
        self.enabled = bool(enabled)
        self.configure(cursor="hand2" if self.enabled else "arrow")
        self._draw()

    def _set_from_x(self, x):
        if not self.enabled:
            return
        width = max(1.0, float(self.winfo_width()))
        normalized = max(0.0, min(1.0, (float(x) - 5.0) / max(1.0, width - 10.0)))
        value = self.minimum + normalized * (self.maximum - self.minimum)
        self.variable.set(value)
        if callable(self.command):
            self.command(value)

    def _press(self, event):
        self._dragging = True
        self._set_from_x(event.x)

    def _drag(self, event):
        if self._dragging:
            self._set_from_x(event.x)

    def _release(self, _event):
        self._dragging = False


class SegmentedPitchSlider(SegmentedVolumeSlider):
    def __init__(
        self,
        master,
        variable,
        command=None,
        width=20,
        height=64,
        from_=-8.0,
        to=8.0,
        reset_value=0.0,
        decimal_places=1,
    ):
        super().__init__(
            master,
            variable,
            command=command,
            width=width,
            height=height,
            from_=from_,
            to=to,
            full_width_accent=True,
        )
        self.reset_value = float(reset_value)
        self.decimal_places = int(decimal_places)
        self.bind("<Double-Button-1>", self._reset_pitch)

    def _draw(self):
        self.delete("all")
        width = max(16, self.winfo_width())
        height = max(40, self.winfo_height())
        left, top = 2.0, 2.0
        right, bottom = width - 2.0, height - 2.0
        try:
            raw_value = float(self.variable.get())
        except (TypeError, ValueError):
            raw_value = self.minimum
        span = max(1e-9, self.maximum - self.minimum)
        value = max(0.0, min(1.0, (raw_value - self.minimum) / span))
        self.create_polygon(
            [
                left + 7, top, right - 7, top, right, top + 7,
                right, bottom - 7, right - 7, bottom,
                left + 7, bottom, left, bottom - 7,
                left, top + 7,
            ],
            smooth=True,
            splinesteps=18,
            fill=THEME["entry"],
            outline="",
        )
        bars = 16
        gap = 1.5
        bar_height = max(1.0, (bottom - top - gap * (bars - 1) - 8.0) / bars)
        active_y = bottom - 4.0 - value * max(0.0, bottom - top - 8.0)
        y = bottom - 4.0
        for index in range(bars):
            fill = "#7FA9D8" if self.enabled and y >= active_y else "#48586C"
            x0 = 5.0
            x1 = max(x0 + 2.0, width - 5.0)
            self.create_line(x0, y, x1, y, fill=fill, width=1, capstyle=tk.ROUND)
            y -= bar_height + gap
        knob_y = max(top + 2.0, min(bottom - 2.0, active_y))
        knob_color = "#D9E3EE" if self.enabled else "#697582"
        self.create_line(3.0, knob_y - 1.5, right - 1.0, knob_y - 1.5, fill=knob_color, width=1)
        self.create_line(3.0, knob_y + 1.5, right - 1.0, knob_y + 1.5, fill=knob_color, width=1)

    def _set_from_y(self, y):
        if not self.enabled:
            return
        height = max(1.0, float(self.winfo_height()))
        normalized = max(
            0.0,
            min(1.0, (height - 5.0 - float(y)) / max(1.0, height - 10.0)),
        )
        value = self.minimum + normalized * (self.maximum - self.minimum)
        self.variable.set(round(value, self.decimal_places))
        if callable(self.command):
            self.command(self.variable.get())

    def _press(self, event):
        self._dragging = True
        self._set_from_y(event.y)

    def _drag(self, event):
        self._set_from_y(event.y)

    def _reset_pitch(self, _event=None):
        self.variable.set(self.reset_value)
        if callable(self.command):
            self.command(self.reset_value)
        return "break"


class RotaryKnob(tk.Canvas):
    def __init__(self, master, variable, command=None, size=32):
        super().__init__(
            master,
            width=size,
            height=size,
            bg=_widget_background(master),
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        )
        self.variable = variable
        self.command = command
        self.enabled = True
        self._drag_y = None
        self._drag_value = 0.0
        self._trace_id = variable.trace_add("write", lambda *_args: self._draw())
        self.bind("<Configure>", lambda _event: self._draw())
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._drag)
        self.bind("<ButtonRelease-1>", self._release)
        self.bind("<Double-Button-1>", self._reset)

    def destroy(self):
        try:
            self.variable.trace_remove("write", self._trace_id)
        except tk.TclError:
            pass
        return super().destroy()

    def _value(self):
        try:
            return max(0.0, min(1.0, float(self.variable.get())))
        except (TypeError, ValueError):
            return 0.0

    def _draw(self):
        self.delete("all")
        size = min(self.winfo_width(), self.winfo_height())
        if size <= 4:
            return
        pad = 3
        box = (pad, pad, size - pad, size - pad)
        self.create_oval(
            *box,
            fill="#1B2430" if self.enabled else "#151B22",
            outline="#6F8299" if self.enabled else "#303A46",
            width=2,
        )
        inner = (pad + 4, pad + 4, size - pad - 4, size - pad - 4)
        self.create_oval(
            *inner,
            fill="#111923",
            outline="#344457",
            width=1,
        )
        angle = math.radians(135.0 + self._value() * 270.0)
        center = size / 2.0
        radius = (size - pad * 2) / 2.0 - 2.0
        x = center + math.cos(angle) * radius * 0.72
        y = center + math.sin(angle) * radius * 0.72
        self.create_line(
            center,
            center,
            x,
            y,
            fill="#58A6FF" if self.enabled else "#697582",
            width=3,
            capstyle=tk.ROUND,
        )
        self.create_arc(
            pad,
            pad,
            size - pad,
            size - pad,
            start=225,
            extent=270,
            style="arc",
            outline="#303B49",
            width=1,
        )
        for tick in range(0, 11):
            tick_angle = math.radians(135.0 + tick * 27.0)
            x0 = center + math.cos(tick_angle) * (radius + 2.0)
            y0 = center + math.sin(tick_angle) * (radius + 2.0)
            x1 = center + math.cos(tick_angle) * (radius + 3.8)
            y1 = center + math.sin(tick_angle) * (radius + 3.8)
            self.create_line(
                x0,
                y0,
                x1,
                y1,
                fill="#697A8E",
                width=1,
            )

    def set_enabled(self, enabled):
        self.enabled = bool(enabled)
        self.configure(cursor="hand2" if self.enabled else "arrow")
        self._draw()

    def _press(self, event):
        if not self.enabled:
            return
        self._drag_y = float(event.y)
        self._drag_value = self._value()

    def _drag(self, event):
        if self._drag_y is None or not self.enabled:
            return
        delta = (self._drag_y - float(event.y)) / 55.0
        value = max(0.0, min(1.0, self._drag_value + delta))
        self.variable.set(value)
        if callable(self.command):
            self.command(value)

    def _release(self, _event):
        self._drag_y = None

    def _reset(self, _event=None):
        if not self.enabled:
            return "break"
        self.variable.set(1.0)
        if callable(self.command):
            self.command(1.0)
        return "break"


class PillReadout(tk.Canvas):
    def __init__(
        self,
        master,
        text=None,
        textvariable=None,
        width=180,
        height=27,
        fill=None,
        border="#40516A",
        text_color=None,
        font=("Segoe UI", 10, "bold"),
    ):
        super().__init__(
            master,
            width=width,
            height=height,
            bg=_widget_background(master),
            bd=0,
            highlightthickness=0,
        )
        self.text = str(text or "")
        self.variable = textvariable
        self.fill = fill or THEME["card"]
        self.border = border
        self.text_color = text_color or THEME["text"]
        self.font = font
        self._trace_id = None
        if self.variable is not None:
            self._trace_id = self.variable.trace_add("write", lambda *_args: self._draw())
        self.bind("<Configure>", lambda _event: self._draw())

    def destroy(self):
        if self.variable is not None and self._trace_id is not None:
            try:
                self.variable.trace_remove("write", self._trace_id)
            except tk.TclError:
                pass
        return super().destroy()

    def _draw(self):
        self.delete("all")
        width = max(20, self.winfo_width())
        height = max(16, self.winfo_height())
        left, top = 1.5, 1.5
        right, bottom = width - 1.5, height - 1.5
        radius = min(height / 2.0 - 1.0, 12.0)
        self.create_polygon(
            [
                left + radius, top,
                right - radius, top,
                right, top,
                right, top + radius,
                right, bottom - radius,
                right, bottom,
                right - radius, bottom,
                left + radius, bottom,
                left, bottom,
                left, bottom - radius,
                left, top + radius,
                left, top,
                left + radius, top,
            ],
            smooth=True,
            splinesteps=18,
            fill=self.fill,
            outline="",
        )
        self.create_line(left + radius, top, right - radius, top, fill=self.border, width=1)
        self.create_line(left + radius, bottom, right - radius, bottom, fill=self.border, width=1)
        self.create_line(left, top + radius, left, bottom - radius, fill=self.border, width=1)
        self.create_line(right, top + radius, right, bottom - radius, fill=self.border, width=1)
        for box, start, extent in (
            ((left, top, left + radius * 2, top + radius * 2), 90, 90),
            ((right - radius * 2, top, right, top + radius * 2), 0, 90),
            ((right - radius * 2, bottom - radius * 2, right, bottom), 270, 90),
            ((left, bottom - radius * 2, left + radius * 2, bottom), 180, 90),
        ):
            self.create_arc(*box, start=start, extent=extent, style="arc", outline=self.border, width=1)
        value = str(self.variable.get()) if self.variable is not None else self.text
        self.create_text(
            width / 2,
            height / 2,
            text=value,
            fill=self.text_color,
            font=self.font,
        )


def create_pill_label(master, text=None, textvariable=None, padx=8, **kwargs):
    initial = str(text if text is not None else (textvariable.get() if textvariable is not None else ""))
    width = int(kwargs.pop("width", max(72, len(initial) * 7 + padx * 2)))
    readout = PillReadout(
        master,
        text=text,
        textvariable=textvariable,
        width=width,
        height=27,
        fill=kwargs.pop("fill", THEME["card"]),
        border=kwargs.pop("border", "#40516A"),
        text_color=kwargs.pop("text_color", THEME["text"]),
        font=kwargs.pop("font", ("Segoe UI", 10, "bold")),
    )
    return readout, readout


def create_icon_pill(master, kind, size=28):
    frame = ctk.CTkFrame(
        master,
        width=size,
        height=size,
        corner_radius=min(13, size // 2),
        fg_color=THEME["card"],
        border_width=1,
        border_color="#40516A",
    )
    frame.pack_propagate(False)
    ctk.CTkLabel(
        frame,
        text="",
        image=_ui_control_icon(kind),
        fg_color="transparent",
    ).pack(fill="both", expand=True)
    return frame


def _embedded_artwork_data(filepath):
    audio = MutagenFile(filepath)
    if audio is None:
        return None

    tags = getattr(audio, "tags", None)
    if tags is not None and hasattr(tags, "getall"):
        pictures = tags.getall("APIC")
        if pictures:
            return bytes(pictures[0].data)

    pictures = getattr(audio, "pictures", None)
    if pictures:
        picture = pictures[0]
        data = getattr(picture, "data", None)
        if data:
            return bytes(data)

    if tags is not None:
        for key in ("covr", "metadata_block_picture", "coverart", "picture", "artwork"):
            values = tags.get(key, []) if hasattr(tags, "get") else []
            if isinstance(values, (str, bytes, bytearray)):
                values = [values]
            for value in values or []:
                data = getattr(value, "data", None)
                if data:
                    return bytes(data)
                if isinstance(value, (bytes, bytearray, memoryview)):
                    raw = bytes(value)
                    if raw:
                        return raw

        if hasattr(tags, "keys"):
            for key in tags.keys():
                normalized_key = str(key).lower()
                if not any(token in normalized_key for token in ("picture", "cover", "art", "image")):
                    continue
                values = tags.get(key, [])
                if isinstance(values, (str, bytes, bytearray)):
                    values = [values]
                for value in values or []:
                    data = getattr(value, "data", None)
                    if data:
                        return bytes(data)
                    if isinstance(value, (bytes, bytearray, memoryview)):
                        raw = bytes(value)
                        if raw:
                            return raw
                    if isinstance(value, str):
                        try:
                            raw = base64.b64decode(value)
                            if raw:
                                return raw
                        except (ValueError, binascii.Error):
                            pass
    return None


def _find_local_artwork_data(filepath):
    directory = os.path.dirname(os.path.abspath(filepath))
    stem = os.path.splitext(os.path.basename(filepath))[0]
    priority_names = (
        "cover", "folder", "front", "album", "albumart", "artwork", "scan",
        stem,
    )
    extensions = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

    directories = [directory]
    parent = os.path.dirname(directory)
    if parent and parent != directory:
        directories.append(parent)

    for search_directory in directories:
        try:
            candidates = os.listdir(search_directory)
        except OSError:
            continue
        lowered = {name.casefold(): name for name in candidates}
        for priority_name in priority_names:
            for extension in extensions:
                filename = lowered.get((priority_name + extension).casefold())
                if not filename:
                    continue
                candidate = os.path.join(search_directory, filename)
                try:
                    with open(candidate, "rb") as image_file:
                        artwork = image_file.read()
                    if artwork:
                        return artwork
                except OSError:
                    continue
    return None


def _render_track_artwork_image(artwork, size):
    canvas = Image.new("RGB", (size, size), (30, 39, 54))
    draw = ImageDraw.Draw(canvas)
    try:
        if artwork:
            cover = Image.open(io.BytesIO(artwork)).convert("RGB")
            cover.thumbnail((size - 20, size - 20), Image.Resampling.LANCZOS)
            x = (size - cover.width) // 2
            y = (size - cover.height) // 2
            canvas.paste(cover, (x, y))
        else:
            raise ValueError("No embedded artwork")
    except (OSError, ValueError, TypeError, AttributeError):
        draw.rectangle(
            (8, 8, size - 8, size - 8),
            fill=(20, 29, 43),
            outline=(61, 113, 178),
            width=2,
        )
        bar_heights = [28, 54, 72, 42, 96, 64, 110, 48, 82, 36, 68, 100]
        gap = max(2, size // 52)
        bar_width = max(4, (size - 20 - gap * (len(bar_heights) - 1)) // len(bar_heights))
        total_width = bar_width * len(bar_heights) + gap * (len(bar_heights) - 1)
        start_x = (size - total_width) // 2
        for index, base_height in enumerate(bar_heights):
            px = start_x + index * (bar_width + gap)
            height = min(size - 20, max(8, round(base_height * size / 130)))
            mid = size // 2
            draw.rounded_rectangle(
                (px, mid - height // 2, px + bar_width, mid + height // 2),
                radius=3,
                fill=(47, 129, 247),
            )
    draw.rectangle(
        (1, 1, size - 2, size - 2),
        outline=(62, 94, 138),
        width=2,
    )
    return canvas


def load_track_artwork(filepath, size=130):
    try:
        artwork = _embedded_artwork_data(filepath)
    except (OSError, ValueError, TypeError, AttributeError):
        artwork = None
    if not artwork:
        try:
            artwork = _find_local_artwork_data(filepath)
        except (OSError, ValueError, TypeError, AttributeError):
            artwork = None
    return ImageTk.PhotoImage(_render_track_artwork_image(artwork, size))


_ONLINE_ART_CACHE = {}


def fetch_online_track_artwork(
    filepath,
    size=130,
    title_hint="",
    artist_hint="",
):
    key = (
        track_identity(filepath),
        int(size),
        str(artist_hint).strip().casefold(),
        str(title_hint).strip().casefold(),
    )
    if key in _ONLINE_ART_CACHE:
        return _ONLINE_ART_CACHE[key]
    artwork = None
    try:
        audio = MutagenFile(filepath, easy=True)
        tags = getattr(audio, "tags", None) or {}
        titles = tags.get("title", [])
        artists = tags.get("artist", [])
        title = str(title_hint or (titles[0] if titles else os.path.splitext(os.path.basename(filepath))[0]))
        artist = str(artist_hint or (artists[0] if artists else ""))
        filename_stem = os.path.splitext(os.path.basename(filepath))[0]
        if not artist and " - " in filename_stem:
            artist, filename_title = filename_stem.split(" - ", 1)
            if not titles:
                title = filename_title
        cleaned_title = re.sub(
            r"\s*[\(\[]?(?:original\s+)?(?:radio\s+edit|club\s+mix|extended\s+mix|remix|edit|mix)[\)\]]?\s*$",
            "",
            title,
            flags=re.IGNORECASE,
        ).strip()
        title_candidates = list(dict.fromkeys(filter(None, [title, cleaned_title])))

        if not artwork:
            try:
                artwork = _find_local_artwork_data(filepath)
            except (OSError, ValueError, TypeError, AttributeError):
                artwork = None

        for candidate_title in title_candidates:
            broad_query = f'"{candidate_title}"'
            if artist:
                broad_query += f' AND artist:"{artist}"'
            queries = [
                f'recording:"{candidate_title}"' + (
                    f' AND artist:"{artist}"' if artist else ""
                ),
                broad_query,
            ]
            recordings = []
            for query in queries:
                params = urllib.parse.urlencode(
                    {"query": query, "fmt": "json", "limit": 3}
                )
                request = urllib.request.Request(
                    f"https://musicbrainz.org/ws/2/recording/?{params}",
                    headers={"User-Agent": "AI-DJ-AutoCue/2.0"},
                )
                try:
                    with urllib.request.urlopen(request, timeout=5.0) as response:
                        payload = json.loads(response.read().decode("utf-8"))
                    recordings = payload.get("recordings", [])
                    if recordings:
                        break
                except (OSError, urllib.error.URLError, urllib.error.HTTPError):
                    continue
            for recording in recordings:
                for release in recording.get("releases", []):
                    release_id = release.get("id")
                    if not release_id:
                        continue
                    cover_request = urllib.request.Request(
                        f"https://coverartarchive.org/release/{release_id}/front-250",
                        headers={"User-Agent": "AI-DJ-AutoCue/2.0"},
                    )
                    try:
                        with urllib.request.urlopen(cover_request, timeout=5.0) as response:
                            artwork = response.read()
                        if artwork:
                            break
                    except (OSError, urllib.error.URLError, urllib.error.HTTPError):
                        continue
                if artwork:
                    break
            if artwork:
                break

        if not artwork:
            search_term = " ".join(filter(None, [artist, title])).strip()
            if search_term:
                try:
                    params = urllib.parse.urlencode({
                        "term": search_term,
                        "media": "music",
                        "entity": "album",
                        "limit": 12,
                    })
                    request = urllib.request.Request(
                        f"https://itunes.apple.com/search?{params}",
                        headers={"User-Agent": "AI-DJ-AutoCue/2.0"},
                    )
                    with urllib.request.urlopen(request, timeout=5.0) as response:
                        payload = json.loads(response.read().decode("utf-8"))
                    wanted_artist = artist.casefold()
                    for album in payload.get("results", []):
                        returned_artist = str(album.get("artistName", "")).casefold()
                        if wanted_artist and wanted_artist not in returned_artist:
                            continue
                        cover_url = str(album.get("artworkUrl100", "") or "")
                        if not cover_url:
                            continue
                        cover_url = re.sub(r"/\d+x\d+bb\.jpg", "/600x600bb.jpg", cover_url)
                        cover_request = urllib.request.Request(
                            cover_url,
                            headers={"User-Agent": "AI-DJ-AutoCue/2.0"},
                        )
                        try:
                            with urllib.request.urlopen(cover_request, timeout=5.0) as response:
                                candidate_artwork = response.read()
                            if candidate_artwork:
                                artwork = candidate_artwork
                                break
                        except (OSError, urllib.error.URLError, urllib.error.HTTPError):
                            continue
                except (OSError, ValueError, TypeError, AttributeError, json.JSONDecodeError, urllib.error.URLError, urllib.error.HTTPError):
                    pass
    except (OSError, ValueError, TypeError, AttributeError, urllib.error.URLError, urllib.error.HTTPError):
        artwork = None
    image = _render_track_artwork_image(artwork, size) if artwork else None
    if image is not None:
        _ONLINE_ART_CACHE[key] = image
    return image


ttk.Button = RoundedButton
ttk.Entry = RoundedEntry
ttk.Combobox = RoundedCombobox
ttk.Checkbutton = RoundedCheckbutton
ttk.Radiobutton = RoundedRadiobutton


if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")
def _resolve_torch_device(device):
    if isinstance(device, torch.device):
        return device
    if device == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if device == "mps" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    if device not in ("cpu", "cuda", "mps") and device is not None:
        return device
    return torch.device("cpu")

def _windows_directml_gpu_name():
    if os.name != "nt":
        return ""
    try:
        nvidia_smi = shutil.which("nvidia-smi")
        if nvidia_smi:
            completed = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=5,
                text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            row = completed.stdout.strip().splitlines()[0] if completed.stdout.strip() else ""
            fields = [field.strip() for field in row.split(",", 1)]
            if fields and fields[0]:
                if len(fields) > 1:
                    try:
                        vram_gb = float(fields[1]) / 1024.0
                        return f"{fields[0]} ({vram_gb:.1f} GB VRAM)"
                    except ValueError:
                        pass
                return fields[0]
        completed = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join '|'",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=5,
            text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        names = [name.strip() for name in completed.stdout.split("|") if name.strip()]
        priority = ("NVIDIA", "Radeon", "AMD", "Intel Arc", "Intel")
        for marker in priority:
            match = next((name for name in names if marker.casefold() in name.casefold()), None)
            if match:
                return match
        return names[0] if names else ""
    except (OSError, subprocess.SubprocessError, TimeoutError):
        return ""


def get_compute_device():
    threads = os.cpu_count() or 4
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        name = props.name
        vram_gb = props.total_memory / (1024 ** 3)
        vendor = "AMD ROCm GPU" if getattr(torch.version, "hip", None) else "NVIDIA CUDA GPU"
        if vram_gb >= 15.0:
            rec_batch = 4
        elif vram_gb >= 9.5:
            rec_batch = 2
        else:
            rec_batch = 1
        return "cuda", f"{vendor} ({name}, {vram_gb:.1f} GB VRAM)", rec_batch, 1
    if _torch_dml is not None:
        try:
            dml_dev = _torch_dml.device()
            dml_name = _torch_dml.device_name(0) if hasattr(_torch_dml, "device_name") else "AMD / Intel DirectML GPU"
            return dml_dev, f"DirectML GPU ({dml_name})", 1, 1
        except Exception:
            pass
    if _ort is not None and "DmlExecutionProvider" in _ort.get_available_providers():
        adapter_name = _windows_directml_gpu_name()
        return "onnx-dml", adapter_name or "DirectML-compatible GPU", 1, 1
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps", "Apple Silicon GPU (MPS)", 1, 1
    try:
        torch.set_num_threads(threads)
    except Exception:
        pass
    rec_workers = 2 if threads >= 12 else 1
    return "cpu", f"CPU ({threads} threads)", 1, rec_workers

COMPUTE_DEVICE, COMPUTE_LABEL, RECOMMENDED_BATCH, RECOMMENDED_WORKERS = get_compute_device()
IS_DIRECTML = not isinstance(COMPUTE_DEVICE, str) or str(COMPUTE_DEVICE).casefold() == "onnx-dml"
ACCELERATED_BACKEND = IS_DIRECTML or str(COMPUTE_DEVICE).casefold() in ("cuda", "mps")


def _resolve_turbo_device(device):
    return _resolve_torch_device(device)


def effective_worker_count(value):
    if ACCELERATED_BACKEND:
        return 1
    try:
        return max(1, min(8, int(value)))
    except (TypeError, ValueError):
        return RECOMMENDED_WORKERS


def _usable_media_binary(path):
    try:
        if not path:
            return False
        resolved = shutil.which(path) if os.path.dirname(str(path)) == "" else path
        return bool(resolved) and os.path.isfile(resolved) and os.path.getsize(resolved) > 1024 * 1024
    except (OSError, TypeError):
        return False


def find_ffmpeg():
    executable_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    search_roots = []
    if getattr(sys, "frozen", False):
        search_roots.append(getattr(sys, "_MEIPASS", ""))
        search_roots.append(os.path.dirname(os.path.abspath(sys.argv[0])))
    search_roots.append(os.path.dirname(os.path.abspath(__file__)))

    for root in filter(None, dict.fromkeys(search_roots)):
        direct = os.path.join(root, executable_name)
        if _usable_media_binary(direct):
            return direct
        matches = glob.glob(os.path.join(root, "**", executable_name), recursive=True)
        matches = [path for path in matches if _usable_media_binary(path)]
        if matches:
            return matches[0]

    if os.name == "nt":
        ff = glob.glob(
            os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\*FFmpeg*\**\bin\ffmpeg.exe"),
            recursive=True,
        )
        ff = [path for path in ff if _usable_media_binary(path)]
        if ff:
            return ff[0]
    else:
        for mac_path in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
            if os.path.exists(mac_path):
                return mac_path
    return "ffmpeg"

def find_mpv():
    if getattr(sys, "frozen", False):
        bundled = os.path.join(sys._MEIPASS, "mpv.exe" if os.name == "nt" else "mpv")
        if os.path.exists(bundled):
            return bundled
    if os.name == "nt":
        direct_paths = (
            os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "MPV Player", "mpv.exe"),
            os.path.join(os.environ.get("ProgramW6432", r"C:\Program Files"), "mpv", "mpv.exe"),
        )
        for path in direct_paths:
            if os.path.exists(path):
                return path
        for root in (
            os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages"),
            os.path.expandvars(r"%LOCALAPPDATA%\Programs\mpv"),
            os.environ.get("ProgramFiles", r"C:\Program Files"),
        ):
            found = glob.glob(os.path.join(root, "**", "mpv.exe"), recursive=True)
            if found:
                return found[0]
    else:
        for path in ("/opt/homebrew/bin/mpv", "/usr/local/bin/mpv"):
            if os.path.exists(path):
                return path
    return shutil.which("mpv") or "mpv"

FFMPEG_BIN = find_ffmpeg()
MPV_BIN = find_mpv()


def is_virtualdj_running():
    try:
        si = subprocess.STARTUPINFO() if os.name == "nt" else None
        if si:
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        if os.name == "nt":
            result = subprocess.run(
                ["tasklist", "/FI", "IMAGENAME eq VirtualDJ.exe", "/FO", "CSV", "/NH"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                startupinfo=si, timeout=3, check=False,
            )
            return "virtualdj.exe" in result.stdout.casefold()
        if sys.platform == "darwin":
            result = subprocess.run(
                ["pgrep", "-x", "VirtualDJ"], stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, timeout=3, check=False,
            )
            return result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False
    return False


_DECODE_CACHE = OrderedDict()
_DECODE_CACHE_BYTES = {}
_DECODE_LOCK = threading.RLock()
_DECODE_CACHE_MAX_ITEMS = 6
_DECODE_CACHE_MAX_BYTES = 512 * 1024 * 1024
_PREFETCH_POOL = ThreadPoolExecutor(max_workers=2)
_WAVEFORM_CACHE = OrderedDict()
_WAVEFORM_CACHE_BYTES = {}
_WAVEFORM_LOCK = threading.RLock()
_WAVEFORM_CACHE_MAX_ITEMS = 64
_WAVEFORM_CACHE_MAX_BYTES = 4 * 1024 * 1024
_WAVEFORM_POOL = ThreadPoolExecutor(max_workers=1)
_METER_CACHE = OrderedDict()
_METER_POOL = ThreadPoolExecutor(max_workers=1)
_STEM_WAVEFORM_CACHE = OrderedDict()
_STEM_WAVEFORM_POOL = ThreadPoolExecutor(max_workers=1)
_MASHUP_STEM_SEPARATION_LOCK = threading.Lock()


def _trim_lru_cache(cache, usage, max_items, max_bytes):
    def over_limit():
        return len(cache) > max_items or sum(usage.values()) > max_bytes
    while over_limit() and cache:
        evicted = False
        for key, future in list(cache.items()):
            if not future.done() and not future.cancel():
                continue
            cache.pop(key, None)
            usage.pop(key, None)
            evicted = True
            break
        if not evicted:
            break


def _touch_lru(cache, key):
    if key in cache:
        cache.move_to_end(key)

def _insert_cue_region_right(cues, click_position, new_name, new_color):
    ordered = sorted(
        [(float(position), str(name), str(color)) for position, name, color in cues],
        key=lambda cue: cue[0],
    )
    click_position = max(0.0, float(click_position))
    insert_at = next(
        (index for index, cue in enumerate(ordered) if cue[0] > click_position),
        len(ordered),
    )
    ordered.insert(insert_at, (click_position, str(new_name), str(new_color)))
    return ordered, insert_at


def _insert_cue_region_left(cues, click_position, new_name, new_color):
    ordered = sorted(
        [(float(position), str(name), str(color)) for position, name, color in cues],
        key=lambda cue: cue[0],
    )
    click_position = max(0.0, float(click_position))
    if not ordered:
        return [(0.0, str(new_name), str(new_color))], 0, -1
    insert_at = next(
        (index for index, cue in enumerate(ordered) if cue[0] > click_position),
        len(ordered),
    )
    if insert_at == 0:
        first_position, first_name, first_color = ordered[0]
        updated = [
            (0.0, str(new_name), str(new_color)),
            (click_position, first_name, first_color),
            *ordered[1:],
        ]
        return updated, 0, 0
    left_index = insert_at - 1
    left_position, left_name, left_color = ordered[left_index]
    updated = [
        *ordered[:left_index],
        (left_position, str(new_name), str(new_color)),
        (click_position, left_name, left_color),
        *ordered[insert_at:],
    ]
    return updated, left_index, left_index


def _shift_cues_after_trim(cues, trim_seconds):
    offset = max(0.0, float(trim_seconds))
    return [
        (max(0.0, float(position) - offset), name, color)
        for position, name, color in sorted(cues, key=lambda cue: float(cue[0]))
        if float(position) + 0.000001 >= offset
    ]


def _shift_grid_anchor_after_trim(grid_anchor, trim_seconds, bpm):
    if grid_anchor is None:
        return None
    shifted = float(grid_anchor) - max(0.0, float(trim_seconds))
    try:
        bpm = float(bpm)
    except (TypeError, ValueError):
        return shifted
    if 30.0 <= bpm <= 300.0 and shifted < 0.0:
        beat = 60.0 / bpm
        shifted += math.ceil((-shifted) / beat) * beat
    return shifted


def _normalize_feature_range(values):
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return values
    floor = float(np.percentile(values, 5))
    ceiling = float(np.percentile(values, 95))
    maximum = float(np.max(values))
    if ceiling - floor <= 1e-8 and maximum > floor + 1e-8:
        ceiling = maximum
    if ceiling - floor <= 1e-8:
        return np.zeros_like(values)
    return np.clip((values - floor) / (ceiling - floor), 0.0, 1.0)


def _score_phrase_hypotheses(
    beat_features,
    beat_novelty,
    bpm,
    grid_anchor,
    duration,
    cue_times=None,
    phrase_lengths=(4, 8, 16, 32),
):
    beat_features = np.asarray(beat_features, dtype=np.float32)
    beat_novelty = _normalize_feature_range(beat_novelty)
    cue_times = sorted(float(value) for value in (cue_times or []))
    beat_seconds = 60.0 / float(bpm)
    bar_seconds = beat_seconds * 4.0
    total_bars = max(1, int(math.ceil(len(beat_features) / 4.0)))
    bar_features = []
    bar_novelty = []
    for start in range(0, total_bars * 4, 4):
        end = min(len(beat_features), start + 4)
        if start >= len(beat_features):
            break
        bar_features.append(np.mean(beat_features[start:end], axis=0))
        bar_novelty.append(float(np.max(beat_novelty[start:end])))
    bar_features = np.asarray(bar_features, dtype=np.float32)
    bar_novelty = _normalize_feature_range(bar_novelty)
    candidates = []
    phrase_prior = {4: 0.72, 8: 1.0, 16: 0.95, 32: 0.65}
    for phrase_bars in phrase_lengths:
        phrase_bars = int(phrase_bars)
        if phrase_bars <= 0 or total_bars < phrase_bars:
            continue
        for offset_bars in range(phrase_bars):
            boundary_bars = list(range(offset_bars, total_bars, phrase_bars))
            if not boundary_bars:
                continue
            scored_boundaries = [
                float(bar_novelty[index])
                for index in boundary_bars
                if 0 <= index < len(bar_novelty)
            ]
            boundary_score = float(np.mean(scored_boundaries)) if scored_boundaries else 0.0
            boundary_indexes = {
                index for index in boundary_bars
                if 0 <= index < len(bar_novelty)
            }
            off_boundary_values = [
                float(value)
                for index, value in enumerate(bar_novelty)
                if index not in boundary_indexes
            ]
            off_boundary_score = (
                float(np.mean(off_boundary_values))
                if off_boundary_values
                else 0.5
            )
            boundary_contrast = max(0.0, boundary_score - off_boundary_score)
            boundary_support = min(1.0, len(scored_boundaries) / 4.0)

            complete_starts = [
                index for index in boundary_bars
                if index + phrase_bars <= total_bars
            ]
            phrase_vectors = [
                np.mean(bar_features[index:index + phrase_bars], axis=0)
                for index in complete_starts
            ]
            similarities = []
            for previous, current in zip(phrase_vectors, phrase_vectors[1:]):
                denominator = float(np.linalg.norm(previous) * np.linalg.norm(current))
                if denominator > 1e-8:
                    similarities.append(
                        (float(np.dot(previous, current)) / denominator + 1.0) / 2.0
                    )
            repetition_score = float(np.mean(similarities)) if similarities else 0.5

            boundary_times = [
                float(grid_anchor) + index * bar_seconds
                for index in boundary_bars
                if 0.0 <= float(grid_anchor) + index * bar_seconds <= float(duration)
            ]
            cue_score = 0.5
            if cue_times and boundary_times:
                nearest = []
                for cue_time in cue_times:
                    distances = [abs(cue_time - value) for value in boundary_times]
                    if distances:
                        nearest.append(math.exp(-min(distances) / max(0.25, beat_seconds)))
                cue_score = float(np.mean(nearest)) if nearest else 0.5

            score = min(
                1.0,
                boundary_score * 0.38
                + boundary_contrast * 0.16
                + repetition_score * 0.16
                + cue_score * 0.12
                + phrase_prior.get(phrase_bars, 0.5) * 0.12
                + boundary_support * 0.06
                - (0.08 if phrase_bars == 32 else 0.0),
            )
            score = max(0.0, score)
            confidence = min(0.98, max(0.25, score))
            candidates.append({
                "phrase_bars": phrase_bars,
                "offset_bars": offset_bars,
                "score": score,
                "confidence": confidence,
                "boundaries": boundary_times,
                "boundary_score": boundary_score,
                "repetition_score": repetition_score,
                "cue_alignment_score": cue_score,
            })
    candidates.sort(key=lambda value: value["score"], reverse=True)
    if not candidates:
        return {
            "phrase_bars": min(phrase_lengths),
            "offset_bars": 0,
            "score": 0.0,
            "confidence": 0.0,
            "boundaries": [0.0],
            "alternates": [],
        }
    best = dict(candidates[0])
    selected_boundaries = {
        max(0, round((value - float(grid_anchor)) / bar_seconds))
        for value in best["boundaries"]
    }
    drop_candidates = []
    for boundary_bar in sorted(selected_boundaries):
        start_beat = boundary_bar * 4
        if start_beat <= 0 or start_beat >= len(beat_features):
            continue
        energy_index = min(3, beat_features.shape[1] - 1)
        previous = np.mean(beat_features[max(0, start_beat - 4):start_beat, energy_index])
        following = np.mean(beat_features[start_beat:min(len(beat_features), start_beat + 8), energy_index])
        energy_delta = float(following - previous)
        rise = max(0.0, energy_delta)
        drop_candidates.append({
            "position": float(grid_anchor) + boundary_bar * bar_seconds,
            "confidence": float(bar_novelty[min(boundary_bar, len(bar_novelty) - 1)]),
            "label": "Drop" if energy_delta >= 0.0 else "Transition",
            "rise": rise,
        })
    normalized_rises = _normalize_feature_range(
        np.asarray([candidate["rise"] for candidate in drop_candidates], dtype=np.float32)
    ) if drop_candidates else np.asarray([], dtype=np.float32)
    for index, candidate in enumerate(drop_candidates):
        candidate["confidence"] = min(
            1.0,
            candidate["confidence"] * 0.72
            + float(normalized_rises[index]) * 0.28,
        )
        candidate.pop("rise", None)
    drop_candidates.sort(key=lambda value: value["confidence"], reverse=True)
    best["drops"] = [
        candidate
        for candidate in drop_candidates
        if candidate["confidence"] >= 0.28
    ][:8]
    best["alternates"] = candidates[1:4]
    return best


def analyze_track_phrasing(
    filepath,
    bpm=0.0,
    grid_anchor=None,
    cues=None,
    audio_cache=None,
):
    if audio_cache is None:
        waveform, sample_rate = _raw_ffmpeg_decode(filepath)
    else:
        waveform, sample_rate = audio_cache
    if not isinstance(waveform, torch.Tensor) or waveform.numel() == 0:
        raise RuntimeError("No audio samples were available for phrase analysis")
    mono = waveform.to(dtype=torch.float32, device="cpu")
    if mono.ndim > 1:
        mono = mono.mean(dim=0)
    duration = float(mono.numel()) / float(sample_rate)
    if duration <= 0.0:
        raise RuntimeError("Track duration is unavailable for phrase analysis")
    hop = 1024
    n_fft = 2048
    frame_window = torch.hann_window(n_fft)
    spectrum = torch.stft(
        mono,
        n_fft=n_fft,
        hop_length=hop,
        window=frame_window,
        center=True,
        return_complex=True,
    )
    magnitude = torch.log1p(torch.abs(spectrum)).cpu().numpy().astype(np.float32)
    frequencies = np.fft.rfftfreq(n_fft, 1.0 / float(sample_rate))
    band_ranges = ((30.0, 120.0), (120.0, 500.0), (500.0, 2400.0), (2400.0, 16000.0))
    frame_bands = np.vstack([
        magnitude[(frequencies >= low) & (frequencies <= high)].mean(axis=0)
        if np.any((frequencies >= low) & (frequencies <= high))
        else np.zeros(magnitude.shape[1], dtype=np.float32)
        for low, high in band_ranges
    ])
    frame_energy = frame_bands.mean(axis=0)
    frame_flux = np.pad(
        np.maximum(frame_bands[:, 1:] - frame_bands[:, :-1], 0.0).mean(axis=0),
        (1, 0),
    )
    frames_per_second = float(sample_rate) / hop

    try:
        bpm = float(bpm)
    except (TypeError, ValueError):
        bpm = 0.0
    if not 30.0 <= bpm <= 300.0:
        onset = np.maximum(frame_flux - np.percentile(frame_flux, 30), 0.0)
        onset = onset - float(onset.mean())
        minimum_lag = max(1, int(round(frames_per_second * 60.0 / 190.0)))
        maximum_lag = max(minimum_lag + 1, int(round(frames_per_second * 60.0 / 70.0)))
        maximum_lag = min(maximum_lag, max(1, len(onset) // 3))
        tempo_scores = []
        for lag in range(minimum_lag, maximum_lag + 1):
            if lag >= len(onset):
                continue
            correlation = float(np.dot(onset[:-lag], onset[lag:])) / max(1, len(onset) - lag)
            candidate_bpm = 60.0 * frames_per_second / lag
            tempo_prior = math.exp(-abs(math.log(candidate_bpm / 120.0)) * 0.22)
            tempo_scores.append((correlation * tempo_prior, candidate_bpm))
        bpm = max(tempo_scores, key=lambda value: value[0])[1] if tempo_scores else 120.0

    beat_seconds = 60.0 / bpm
    try:
        grid_anchor = float(grid_anchor) if grid_anchor is not None else None
    except (TypeError, ValueError):
        grid_anchor = None
    if grid_anchor is None:
        phase_scores = []
        for phase in np.linspace(0.0, beat_seconds, 40, endpoint=False):
            positions = np.arange(phase, min(duration, phase + beat_seconds * 512), beat_seconds)
            frame_indices = np.minimum(
                len(frame_flux) - 1,
                np.maximum(0, np.rint(positions * frames_per_second).astype(int)),
            )
            phase_scores.append((float(np.mean(frame_flux[frame_indices])), phase))
        grid_anchor = max(phase_scores, key=lambda value: value[0])[1] if phase_scores else 0.0

    total_beats = max(1, int(math.floor((duration - grid_anchor) / beat_seconds)) + 1)
    beat_features = []
    beat_novelty = []
    for beat_index in range(total_beats):
        beat_time = grid_anchor + beat_index * beat_seconds
        frame_start = max(0, min(len(frame_energy) - 1, int(round(beat_time * frames_per_second))))
        frame_end = max(
            frame_start + 1,
            min(len(frame_energy), int(round((beat_time + beat_seconds) * frames_per_second))),
        )
        values = [
            float(frame_energy[frame_start:frame_end].mean()),
            *(float(frame_bands[band, frame_start:frame_end].mean()) for band in range(4)),
            float(frame_flux[frame_start:frame_end].mean()),
        ]
        beat_features.append(values)
        transition_end = min(len(frame_flux), frame_start + max(1, int(frames_per_second * 0.08)))
        beat_novelty.append(float(frame_flux[frame_start:transition_end].max()))
    beat_features = np.asarray(beat_features, dtype=np.float32)
    if len(beat_features):
        mean = beat_features.mean(axis=0, keepdims=True)
        std = beat_features.std(axis=0, keepdims=True) + 1e-6
        normalized_features = (beat_features - mean) / std
    else:
        normalized_features = beat_features
    cue_times = [float(cue[0]) for cue in (cues or [])]
    result = _score_phrase_hypotheses(
        normalized_features,
        np.asarray(beat_novelty, dtype=np.float32),
        bpm,
        grid_anchor,
        duration,
        cue_times=cue_times,
    )
    result.update({
        "bpm": float(bpm),
        "grid_anchor": float(grid_anchor),
        "duration": duration,
        "total_beats": total_beats,
        "total_bars": max(1, int(math.ceil(total_beats / 4.0))),
    })
    return result


def _trim_audio_file(source, destination, trim_seconds, cues=None):
    source = os.path.abspath(os.fspath(source))
    destination = os.path.abspath(os.fspath(destination))
    trim_seconds = max(0.0, float(trim_seconds))
    if not os.path.isfile(source):
        raise RuntimeError(f"Source audio file does not exist: {source}")
    if not _usable_media_binary(FFMPEG_BIN):
        raise RuntimeError(
            f"FFmpeg binary is missing or invalid: {FFMPEG_BIN}. "
            "Use the crash log or reinstall the application package."
        )
    if os.path.normcase(source) == os.path.normcase(destination):
        raise ValueError("The trimmed file must be saved to a different path than the source")
    extension = os.path.splitext(destination)[1].lower()
    audio_args = {
        ".mp3": ["-c:a", "libmp3lame", "-q:a", "1", "-id3v2_version", "3"],
        ".flac": ["-c:a", "flac", "-compression_level", "8"],
        ".wav": ["-c:a", "pcm_s16le"],
        ".aif": ["-c:a", "pcm_s16be"],
        ".aiff": ["-c:a", "pcm_s16be"],
        ".m4a": ["-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart"],
        ".aac": ["-c:a", "aac", "-b:a", "256k"],
        ".ogg": ["-c:a", "libvorbis", "-q:a", "6"],
    }.get(extension)
    if audio_args is None:
        raise ValueError(f"Unsupported trimmed output format: {extension or '(none)'}")
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix="ai_autocue_trim_",
        suffix=extension,
        dir=os.path.dirname(destination),
    )
    os.close(descriptor)
    command = [
        FFMPEG_BIN,
        "-y",
        "-nostdin",
        "-v",
        "error",
        "-ss",
        f"{trim_seconds:.9f}",
        "-i",
        source,
        "-map",
        "0:a:0",
        "-map",
        "0:v?",
        "-map_metadata",
        "0",
        *audio_args,
        "-c:v",
        "copy",
        temporary,
    ]
    si = subprocess.STARTUPINFO() if os.name == "nt" else None
    if si:
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    replaced = False
    try:
        completed = subprocess.run(
            command,
            startupinfo=si,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=False,
        )
        if completed.returncode != 0:
            stderr = completed.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"FFmpeg could not trim {os.path.basename(source)}"
                f"{': ' + stderr if stderr else ''}"
            )
        if cues and extension in (".mp3", ".flac", ".aif", ".aiff"):
            write_serato_cues(temporary, list(cues))
        os.replace(temporary, destination)
        replaced = True
    finally:
        if not replaced and os.path.exists(temporary):
            try:
                os.remove(temporary)
            except OSError:
                pass
    return destination


def _raw_ffmpeg_decode(uri):
    sr = 44100
    if not _usable_media_binary(FFMPEG_BIN):
        raise RuntimeError(
            f"FFmpeg binary is missing or invalid: {FFMPEG_BIN}. "
            f"Use the crash log or reinstall the Windows package."
        )
    si = subprocess.STARTUPINFO() if os.name == "nt" else None
    if si:
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    cmd = [
        FFMPEG_BIN, "-nostdin", "-v", "error", "-threads", "1", "-i", str(uri),
        "-vn", "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2", "-ar", str(sr), "-"
    ]
    try:
        completed = subprocess.run(
            cmd,
            startupinfo=si,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"FFmpeg decode process could not start: {exc}") from exc
    if completed.returncode != 0:
        stderr = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"FFmpeg decode failed for {os.path.basename(str(uri))} "
            f"(exit {completed.returncode}){': ' + stderr if stderr else ''}"
        )
    raw = completed.stdout
    audio = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).T.copy()
    return torch.from_numpy(audio), sr

def prefetch_audio(uri):
    key = os.path.abspath(str(uri))
    with _DECODE_LOCK:
        if key not in _DECODE_CACHE:
            future = _PREFETCH_POOL.submit(_raw_ffmpeg_decode, key)
            _DECODE_CACHE[key] = future
            future.add_done_callback(lambda done, cache_key=key: _record_decode_cache_result(cache_key, done))
            _trim_lru_cache(_DECODE_CACHE, _DECODE_CACHE_BYTES, _DECODE_CACHE_MAX_ITEMS, _DECODE_CACHE_MAX_BYTES)
        else:
            _touch_lru(_DECODE_CACHE, key)


def _record_decode_cache_result(key, future):
    try:
        wav, _sample_rate = future.result()
        byte_count = int(wav.numel() * wav.element_size())
    except Exception:
        byte_count = 0
    with _DECODE_LOCK:
        if key not in _DECODE_CACHE:
            return
        _DECODE_CACHE_BYTES[key] = byte_count
        _trim_lru_cache(_DECODE_CACHE, _DECODE_CACHE_BYTES, _DECODE_CACHE_MAX_ITEMS, _DECODE_CACHE_MAX_BYTES)


def _raw_waveform_peaks(uri, bins=1400):
    si = subprocess.STARTUPINFO() if os.name == "nt" else None
    if si:
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    cmd = [
        FFMPEG_BIN, "-v", "error", "-i", str(uri), "-vn", "-ac", "1",
        "-ar", "8000", "-f", "f32le", "-acodec", "pcm_f32le", "-",
    ]
    raw = subprocess.check_output(cmd, startupinfo=si)
    samples = np.frombuffer(raw, dtype=np.float32)
    if not samples.size:
        return [(0.0, 0.0, 0.0, 0.0)] * bins
    edges = np.linspace(0, samples.size, bins + 1, dtype=np.int64)
    peaks = np.empty(bins, dtype=np.float32)
    bands = np.zeros((bins, 3), dtype=np.float32)
    sample_rate = 8000.0
    for index in range(bins):
        lo, hi = int(edges[index]), int(edges[index + 1])
        segment = samples[lo:hi]
        if segment.size == 0:
            continue
        peaks[index] = float(np.abs(segment).max())
        if segment.size < 8:
            bands[index] = [peaks[index], peaks[index], peaks[index]]
            continue
        windowed = segment.astype(np.float32, copy=False) * np.hanning(segment.size).astype(np.float32, copy=False)
        spectrum = np.abs(np.fft.rfft(windowed)).astype(np.float32)
        frequencies = np.fft.rfftfreq(segment.size, d=1.0 / sample_rate)
        low = spectrum[(frequencies <= 180.0)]
        mid = spectrum[(frequencies > 180.0) & (frequencies <= 1600.0)]
        high = spectrum[frequencies > 1600.0]
        bands[index, 0] = float(np.sqrt(np.mean(np.square(low)))) if low.size else 0.0
        bands[index, 1] = float(np.sqrt(np.mean(np.square(mid)))) if mid.size else 0.0
        bands[index, 2] = float(np.sqrt(np.mean(np.square(high)))) if high.size else 0.0
    ceiling = float(np.percentile(peaks, 99.5)) if peaks.size else 0.0
    if ceiling > 0:
        peaks = np.sqrt(np.clip(peaks / ceiling, 0.0, 1.0))
    band_ceiling = float(np.percentile(bands, 99.0)) if bands.size else 0.0
    if band_ceiling > 0:
        bands = np.sqrt(np.clip(bands / band_ceiling, 0.0, 1.0))
    return [
        (float(peaks[index]), float(bands[index, 0]), float(bands[index, 1]), float(bands[index, 2]))
        for index in range(bins)
    ]


def _raw_meter_levels(uri, bins=12000):
    si = subprocess.STARTUPINFO() if os.name == "nt" else None
    if si:
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    cmd = [
        FFMPEG_BIN, "-v", "error", "-i", str(uri), "-vn", "-ac", "2",
        "-ar", "8000", "-f", "f32le", "-acodec", "pcm_f32le", "-",
    ]
    raw = subprocess.check_output(cmd, startupinfo=si)
    samples = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2)
    if not samples.size:
        return [(0.0, 0.0)] * bins
    edges = np.linspace(0, samples.shape[0], bins + 1, dtype=np.int64)
    levels = np.zeros((bins, 2), dtype=np.float32)
    for index in range(bins):
        lo, hi = int(edges[index]), int(edges[index + 1])
        segment = samples[lo:hi]
        if segment.size == 0:
            continue
        peak = np.max(np.abs(segment), axis=0)
        rms = np.sqrt(np.mean(np.square(segment), axis=0))
        levels[index] = peak * 0.72 + rms * 1.25
    for channel in range(2):
        ceiling = float(np.percentile(levels[:, channel], 99.3))
        if ceiling > 0:
            levels[:, channel] = np.sqrt(
                np.clip(levels[:, channel] / ceiling, 0.0, 1.0)
            )
    return [
        (float(levels[index, 0]), float(levels[index, 1]))
        for index in range(bins)
    ]


class _StemWaveform(list):
    def __init__(self, values, rms_level=0.0):
        super().__init__(values)
        self.rms_level = float(rms_level)


def _raw_audio_stream_waveform(uri, audio_index=0, bins=900):
    si = subprocess.STARTUPINFO() if os.name == "nt" else None
    if si:
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    cmd = [
        FFMPEG_BIN,
        "-v",
        "error",
        "-i",
        str(uri),
        "-map",
        f"0:a:{int(audio_index)}",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "8000",
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-",
    ]
    raw = subprocess.check_output(cmd, startupinfo=si)
    samples = np.frombuffer(raw, dtype=np.float32)
    if not samples.size:
        return _StemWaveform([(0.0, 0.0, 0.0, 0.0)] * bins)
    rms_level = float(np.sqrt(np.mean(np.square(samples))))
    edges = np.linspace(0, samples.size, bins + 1, dtype=np.int64)
    peaks = np.zeros(bins, dtype=np.float32)
    for index in range(bins):
        segment = samples[int(edges[index]):int(edges[index + 1])]
        if segment.size:
            rms = float(np.sqrt(np.mean(np.square(segment))))
            peak = float(np.max(np.abs(segment)))
            peaks[index] = peak * 0.72 + rms * 1.35
    ceiling = float(np.percentile(peaks, 99.2)) if peaks.size else 0.0
    if ceiling > 0:
        peaks = np.sqrt(np.clip(peaks / ceiling, 0.0, 1.0))
    return _StemWaveform(
        [
            (float(value), float(value), float(value), float(value))
            for value in peaks
        ],
        rms_level=rms_level,
    )


def prefetch_audio_stream_waveform(uri, audio_index=0):
    key = (os.path.abspath(str(uri)), int(audio_index))
    with _WAVEFORM_LOCK:
        if key not in _STEM_WAVEFORM_CACHE:
            _STEM_WAVEFORM_CACHE[key] = _STEM_WAVEFORM_POOL.submit(
                _raw_audio_stream_waveform,
                key[0],
                key[1],
            )
        else:
            _touch_lru(_STEM_WAVEFORM_CACHE, key)
        return _STEM_WAVEFORM_CACHE[key]


def prefetch_waveform(uri):
    key = os.path.abspath(str(uri))
    with _WAVEFORM_LOCK:
        if key not in _WAVEFORM_CACHE:
            future = _WAVEFORM_POOL.submit(_raw_waveform_peaks, key)
            _WAVEFORM_CACHE[key] = future
            future.add_done_callback(lambda done, cache_key=key: _record_waveform_cache_result(cache_key, done))
            _trim_lru_cache(_WAVEFORM_CACHE, _WAVEFORM_CACHE_BYTES, _WAVEFORM_CACHE_MAX_ITEMS, _WAVEFORM_CACHE_MAX_BYTES)
        else:
            _touch_lru(_WAVEFORM_CACHE, key)
        return _WAVEFORM_CACHE[key]


def prefetch_meter_levels(uri):
    key = os.path.abspath(str(uri))
    with _WAVEFORM_LOCK:
        if key not in _METER_CACHE:
            _METER_CACHE[key] = _METER_POOL.submit(_raw_meter_levels, key)
            _trim_lru_cache(
                _METER_CACHE,
                {meter_key: 12000 * 16 for meter_key in _METER_CACHE},
                32,
                8 * 1024 * 1024,
            )
        else:
            _touch_lru(_METER_CACHE, key)
        return _METER_CACHE[key]


def _record_waveform_cache_result(key, future):
    try:
        byte_count = len(future.result()) * 8
    except Exception:
        byte_count = 0
    with _WAVEFORM_LOCK:
        if key not in _WAVEFORM_CACHE:
            return
        _WAVEFORM_CACHE_BYTES[key] = byte_count
        _trim_lru_cache(_WAVEFORM_CACHE, _WAVEFORM_CACHE_BYTES, _WAVEFORM_CACHE_MAX_ITEMS, _WAVEFORM_CACHE_MAX_BYTES)


def packaged_self_test_results():
    results = []
    si = subprocess.STARTUPINFO() if os.name == "nt" else None
    if si:
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW

    def command_check(label, command, required=True):
        try:
            result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, startupinfo=si, timeout=10, check=False)
            line = next((item.strip() for item in result.stdout.splitlines() if item.strip()), "No output")
            status = "PASS" if result.returncode == 0 else ("FAIL" if required else "WARN")
            return {"check": label, "status": status, "details": line if result.returncode == 0 else f"exit {result.returncode}: {line}"}
        except (OSError, subprocess.SubprocessError) as exc:
            return {"check": label, "status": "FAIL" if required else "WARN", "details": str(exc)}

    results.append(command_check("FFmpeg", [FFMPEG_BIN, "-version"], True))
    results.append(command_check("ffprobe", [_find_ffprobe(), "-version"], True))
    results.append(command_check("mpv", [MPV_BIN, "--version"], False))
    model_paths = [
        os.path.join(getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__))), "turbo_cuenet.pt"),
        os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), "turbo_cuenet.pt"),
    ]
    model_path = next((path for path in model_paths if os.path.isfile(path)), None)
    results.append({
        "check": "TurboCueNet model", "status": "PASS" if model_path else "WARN",
        "details": model_path or "Model missing; spectral fallback will be used",
    })
    try:
        with tempfile.NamedTemporaryFile(prefix="ai_dj_selftest_", delete=True) as probe:
            probe.write(b"ok")
            probe.flush()
        results.append({"check": "Writable temp", "status": "PASS", "details": tempfile.gettempdir()})
    except OSError as exc:
        results.append({"check": "Writable temp", "status": "FAIL", "details": str(exc)})
    for label, module in (("PyTorch", torch), ("NumPy", np), ("torchaudio", torchaudio), ("all-in-one-infer", allin1_infer)):
        results.append({"check": f"Import: {label}", "status": "PASS", "details": getattr(module, "__version__", "loaded")})
    return results


def run_packaged_self_test():
    results = packaged_self_test_results()
    for result in results:
        print(f"[{result['status']}] {result['check']}: {result['details']}")
    failed = any(result["status"] == "FAIL" for result in results)
    return 1 if failed else 0


def runtime_cache_stats():
    with _DECODE_LOCK:
        audio_items = len(_DECODE_CACHE)
        audio_bytes = sum(_DECODE_CACHE_BYTES.values())
    with _WAVEFORM_LOCK:
        waveform_items = len(_WAVEFORM_CACHE)
        waveform_bytes = sum(_WAVEFORM_CACHE_BYTES.values())
    return {
        "audio_items": audio_items, "audio_bytes": audio_bytes,
        "waveform_items": waveform_items, "waveform_bytes": waveform_bytes,
    }


def clear_runtime_caches():
    with _DECODE_LOCK:
        for future in list(_DECODE_CACHE.values()):
            future.cancel()
        _DECODE_CACHE.clear()
        _DECODE_CACHE_BYTES.clear()
    with _WAVEFORM_LOCK:
        for future in list(_WAVEFORM_CACHE.values()):
            future.cancel()
        _WAVEFORM_CACHE.clear()
        _WAVEFORM_CACHE_BYTES.clear()
        for future in list(_METER_CACHE.values()):
            future.cancel()
        _METER_CACHE.clear()
        for future in list(_STEM_WAVEFORM_CACHE.values()):
            future.cancel()
        _STEM_WAVEFORM_CACHE.clear()


def _ffmpeg_load(uri, *args, **kwargs):
    key = os.path.abspath(str(uri))
    with _DECODE_LOCK:
        fut = _DECODE_CACHE.pop(key, None)
        _DECODE_CACHE_BYTES.pop(key, None)
    if fut is not None:
        return fut.result()
    return _raw_ffmpeg_decode(key)

torchaudio.load = _ffmpeg_load
import allin1_infer.postprocessing as _ai_pp
import allin1_infer.postprocessing.metrical as _ai_pp_met
import allin1_infer.postprocessing.tempo as _ai_pp_tmp
import allin1_infer.models.allinone as _ai_m_all
import allin1_infer.models as _ai_models
import allin1_infer.models.loaders as _ai_loaders
import allin1_infer.analyze as _ai_analyze_mod

def _fast_skip_metrical(logits, cfg):
    return {"beats": [], "downbeats": [], "beat_positions": []}

def _fast_skip_tempo(beats):
    return None

_ai_pp.postprocess_metrical_structure = _fast_skip_metrical
_ai_pp_met.postprocess_metrical_structure = _fast_skip_metrical
_ai_m_all.postprocess_metrical_structure = _fast_skip_metrical
_ai_pp.estimate_tempo_from_beats = _fast_skip_tempo
_ai_pp_tmp.estimate_tempo_from_beats = _fast_skip_tempo
if hasattr(_ai_m_all, "estimate_tempo_from_beats"):
    _ai_m_all.estimate_tempo_from_beats = _fast_skip_tempo

_MODEL_CACHE = {}
_MODEL_CACHE_LOCK = threading.Lock()
_ORIG_LOAD_PRETRAINED = _ai_models.load_pretrained_model

def _cached_load_pretrained_model(model_name=None, cache_dir=None, device=None):
    key = (model_name, str(cache_dir), str(device))
    with _MODEL_CACHE_LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        try:
            os.environ["HF_HUB_OFFLINE"] = "1"
            mdl = _ORIG_LOAD_PRETRAINED(model_name=model_name, cache_dir=cache_dir, device=device)
        except Exception:
            os.environ.pop("HF_HUB_OFFLINE", None)
            mdl = _ORIG_LOAD_PRETRAINED(model_name=model_name, cache_dir=cache_dir, device=device)
            os.environ["HF_HUB_OFFLINE"] = "1"
        _MODEL_CACHE[key] = mdl
        return mdl

_ai_models.load_pretrained_model = _cached_load_pretrained_model
_ai_loaders.load_pretrained_model = _cached_load_pretrained_model
if hasattr(_ai_analyze_mod, "load_pretrained_model"):
    _ai_analyze_mod.load_pretrained_model = _cached_load_pretrained_model
DEFAULT_CUE_STYLES = {
    "trim":    ["Trim",    "#FFFFFF"],
    "intro":   ["Intro",   "#00FF66"],
    "verse":   ["Verse",   "#3399FF"],
    "groove":  ["Groove",  "#00C896"],
    "buildup": ["Buildup", "#FFAA00"],
    "drop":    ["Drop",    "#FF3300"],
    "break":   ["Break",   "#AA55FF"],
    "breakdown": ["Breakdown", "#FF00AA"],
    "chorus":  ["Chorus",  "#FF3366"],
    "post":    ["Post",    "#FF88CC"],
    "outro":   ["Outro",   "#00FFFF"],
}

APP_DIRECTORY = os.path.dirname(os.path.abspath(sys.argv[0]))
if os.name == "nt":
    USER_DATA_DIRECTORY = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "AI-DJ-AutoCue")
elif sys.platform == "darwin":
    USER_DATA_DIRECTORY = os.path.join(os.path.expanduser("~"), "Library", "Application Support", "AI-DJ-AutoCue")
else:
    USER_DATA_DIRECTORY = os.path.join(os.environ.get("XDG_CONFIG_HOME", os.path.join(os.path.expanduser("~"), ".config")), "AI-DJ-AutoCue")

LEGACY_CONFIG_PATH = os.path.join(APP_DIRECTORY, "config.json")
FALLBACK_CONFIG_PATH = os.path.join(USER_DATA_DIRECTORY, "config.json")
LEGACY_JOB_STATE_PATH = os.path.join(APP_DIRECTORY, "job_state.json")
FALLBACK_JOB_STATE_PATH = os.path.join(USER_DATA_DIRECTORY, "job_state.json")
LEGACY_BACKUP_DIR_PATH = os.path.join(APP_DIRECTORY, "ai_autocue_backups")
FALLBACK_BACKUP_DIR_PATH = os.path.join(USER_DATA_DIRECTORY, "ai_autocue_backups")


def _safe_mtime(path):
    try:
        return os.path.getmtime(path) if os.path.isfile(path) else 0
    except OSError:
        return 0


def _newest_existing_path(paths):
    existing = [path for path in paths if os.path.isfile(path)]
    if not existing:
        return None
    return max(existing, key=_safe_mtime)


CONFIG_PATH = _newest_existing_path((LEGACY_CONFIG_PATH, FALLBACK_CONFIG_PATH)) or FALLBACK_CONFIG_PATH
JOB_STATE_PATH = _newest_existing_path((LEGACY_JOB_STATE_PATH, FALLBACK_JOB_STATE_PATH)) or FALLBACK_JOB_STATE_PATH
BACKUP_DIR_PATH = LEGACY_BACKUP_DIR_PATH if os.path.isdir(LEGACY_BACKUP_DIR_PATH) else FALLBACK_BACKUP_DIR_PATH

_CRASH_LOG_PATH = os.path.join(USER_DATA_DIRECTORY, "crash.log")
try:
    os.makedirs(USER_DATA_DIRECTORY, exist_ok=True)
    _CRASH_LOG_FILE = open(_CRASH_LOG_PATH, "a", encoding="utf-8")
    faulthandler.enable(_CRASH_LOG_FILE)
except (OSError, ValueError):
    _CRASH_LOG_FILE = None


def _write_crash_log(message):
    if _CRASH_LOG_FILE is None:
        return
    try:
        _CRASH_LOG_FILE.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n")
        _CRASH_LOG_FILE.flush()
    except (OSError, ValueError):
        pass


def _python_unhandled_exception_hook(exc_type, exc_value, exc_traceback):
    import traceback
    trace = "".join(traceback.format_exception(exc_type, exc_value, exc_traceback))
    _write_crash_log(trace)
    traceback.print_exception(exc_type, exc_value, exc_traceback)


sys.excepthook = _python_unhandled_exception_hook
_DATA_ISSUES = []
_DATA_ISSUE_CALLBACK = None


def _report_data_issue(level, message):
    issue = (str(level), str(message))
    if _DATA_ISSUE_CALLBACK is not None:
        _DATA_ISSUE_CALLBACK(*issue)
    else:
        _DATA_ISSUES.append(issue)


def set_data_issue_callback(callback):
    global _DATA_ISSUE_CALLBACK
    _DATA_ISSUE_CALLBACK = callback
    pending = list(_DATA_ISSUES)
    _DATA_ISSUES.clear()
    for level, message in pending:
        callback(level, message)


def _atomic_write_json(path, data):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temp_path = path + f".tmp-{os.getpid()}-{threading.get_ident()}"
    try:
        with open(temp_path, "w", encoding="utf-8") as target:
            json.dump(data, target, indent=2)
        os.replace(temp_path, path)
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


def _atomic_write_text(path, text, encoding="utf-8", newline=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temp_path = path + f".tmp-{os.getpid()}-{threading.get_ident()}"
    try:
        with open(temp_path, "w", encoding=encoding, newline=newline) as target:
            target.write(text)
        os.replace(temp_path, path)
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


def _save_json_with_fallback(data, current_path, legacy_path, fallback_path, label):
    candidates = []
    for path in (current_path, fallback_path, legacy_path):
        if path and path not in candidates:
            candidates.append(path)
    errors = []
    for index, path in enumerate(candidates):
        try:
            _atomic_write_json(path, data)
            if index > 0:
                _report_data_issue("warning", f"{label} could not be saved at the preferred location; using fallback: {path}")
            return path
        except (OSError, TypeError, ValueError) as exc:
            errors.append(f"{path}: {exc}")
    _report_data_issue("error", f"{label} could not be saved. " + " | ".join(errors))
    return None


class DebouncedJsonWriter:
    def __init__(self, delay=1.2):
        self.delay = delay
        self.lock = threading.RLock()
        self.pending = {}
        self.timers = {}

    def schedule(self, key, data, write_func):
        with self.lock:
            self.pending[key] = (copy.deepcopy(data), write_func)
            if key not in self.timers:
                timer = threading.Timer(self.delay, self.flush, args=(key,))
                timer.daemon = True
                self.timers[key] = timer
                timer.start()
        return True

    def discard(self, key):
        with self.lock:
            self.pending.pop(key, None)
            timer = self.timers.pop(key, None)
            if timer is not None:
                timer.cancel()

    def flush(self, key=None):
        keys = []
        with self.lock:
            keys = [key] if key is not None else list(self.pending)
        for current in keys:
            with self.lock:
                pending = self.pending.pop(current, None)
                timer = self.timers.pop(current, None)
                if timer is not None:
                    timer.cancel()
            if pending is None:
                continue
            data, write_func = pending
            try:
                write_func(data)
            except Exception as exc:
                _report_data_issue("error", f"Debounced {current} save failed: {exc}")


JSON_WRITER = DebouncedJsonWriter()


def flush_pending_json_writes():
    JSON_WRITER.flush()


def detect_ui_scale(widget):
    try:
        scaling = float(widget.tk.call("tk", "scaling"))
        return max(1.0, min(1.35, scaling / (96.0 / 72.0)))
    except (tk.TclError, TypeError, ValueError):
        return 1.0


def set_window_geometry_safely(widget, geometry, fallback=None):
    match = re.match(r"^(\d+)x(\d+)(?:([+-])(\d+)([+-])(\d+))?$", str(geometry or ""))
    if not match:
        if fallback:
            widget.geometry(fallback)
        return False
    width, height = int(match.group(1)), int(match.group(2))
    screen_w, screen_h = max(320, widget.winfo_screenwidth()), max(240, widget.winfo_screenheight())
    width, height = min(width, screen_w - 20), min(height, screen_h - 40)
    if match.group(3):
        x = int(match.group(4)) * (-1 if match.group(3) == "-" else 1)
        y = int(match.group(6)) * (-1 if match.group(5) == "-" else 1)
        x = max(0, min(x, max(0, screen_w - width)))
        y = max(0, min(y, max(0, screen_h - height)))
        widget.geometry(f"{width}x{height}+{x}+{y}")
    else:
        widget.geometry(f"{width}x{height}")
    return True


def track_identity(value):
    text = str(value or "")
    if not text:
        return ""
    if os.path.isfile(text) or os.path.isabs(text):
        return os.path.normcase(os.path.abspath(text))
    return text.strip().casefold()


def load_config():
    global CONFIG_PATH
    cfg = {"hf_token": os.environ.get("HF_TOKEN", ""), "cues": {}}
    data = None
    candidates = [path for path in (CONFIG_PATH, FALLBACK_CONFIG_PATH, LEGACY_CONFIG_PATH) if path]
    candidates = sorted(set(candidates), key=_safe_mtime, reverse=True)
    for path in candidates:
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as source:
                loaded = json.load(source)
            if not isinstance(loaded, dict):
                raise ValueError("root value is not an object")
            data = loaded
            CONFIG_PATH = path
            break
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            _report_data_issue("warning", f"Ignored unreadable config {path}: {exc}")
    if data is not None:
        cfg["hf_token"] = str(data.get("hf_token", cfg["hf_token"])).strip()
        cfg["cues"] = data.get("cues", {}) if isinstance(data.get("cues", {}), dict) else {}
        for opt_key in (
            "confidence", "color_mode", "max_minutes", "batch_size", "num_workers",
            "export_stems", "export_mp3_stems", "stem_output_dir", "review_before_write",
            "workflow_presets", "selected_workflow_preset", "cue_template", "ui_main_geometry", "ui_last_tab", "watched_libraries", "watch_enabled",
            "watch_auto_process", "watch_interval", "watch_file_state", "vdj_sync_overlay",
            "vdj_deck_count", "vdj_layout", "vdj_opacity", "vdj_opacity_levels", "vdj_zoom_levels",
            "vdj_scale_levels", "vdj_waveform_style", "vdj_readability_mode", "vdj_fps", "vdj_poll_hz", "vdj_beat_marks", "vdj_beat_line_weight", "vdj_snap_cue_edits", "vdj_split_ratio",
            "vdj_window_geometries", "vdj_topmost", "vdj_port", "vdj_bearer", "vdj_cue_overrides", "vdj_cue_slots", "vdj_grid_anchor_overrides", "vdj_auto_turbo", "vdj_auto_generated", "vdj_link_deck_scales", "vdj_player_mode", "vdj_player_volume", "vdj_player_muted", "vdj_audio_device",
        ):
            if opt_key in data:
                cfg[opt_key] = data[opt_key]
    merged_cues = {}
    for key, (def_name, def_col) in DEFAULT_CUE_STYLES.items():
        saved = cfg["cues"].get(key)
        if isinstance(saved, list) and len(saved) == 2:
            merged_cues[key] = [str(saved[0]).strip() or def_name, str(saved[1]).strip() or def_col]
        else:
            merged_cues[key] = [def_name, def_col]
    cfg["cues"] = merged_cues
    cfg["show_overlay"] = False
    if cfg["hf_token"]:
        os.environ["HF_TOKEN"] = cfg["hf_token"]
    return cfg

def _write_config_snapshot(cfg):
    global CONFIG_PATH
    saved_path = _save_json_with_fallback(cfg, CONFIG_PATH, LEGACY_CONFIG_PATH, FALLBACK_CONFIG_PATH, "Configuration")
    if saved_path:
        CONFIG_PATH = saved_path
    return saved_path is not None


def save_config(cfg, immediate=False):
    tok = str(cfg.get("hf_token", "")).strip()
    os.environ["HF_TOKEN"] = tok
    if immediate:
        JSON_WRITER.discard("config")
        saved = _write_config_snapshot(cfg)
        if saved and os.name == "nt" and tok:
            try:
                si = subprocess.STARTUPINFO()
                si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                subprocess.Popen(["setx", "HF_TOKEN", tok], startupinfo=si)
            except OSError as exc:
                _report_data_issue("warning", f"Configuration saved, but Windows environment update failed: {exc}")
        return saved
    return JSON_WRITER.schedule("config", cfg, _write_config_snapshot)


def load_job_state():
    global JOB_STATE_PATH
    candidates = [path for path in (JOB_STATE_PATH, FALLBACK_JOB_STATE_PATH, LEGACY_JOB_STATE_PATH) if path]
    candidates = sorted(set(candidates), key=_safe_mtime, reverse=True)
    for path in candidates:
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as source:
                data = json.load(source)
            if isinstance(data, dict) and isinstance(data.get("items"), dict):
                JOB_STATE_PATH = path
                return data
            raise ValueError("items value is not an object")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            _report_data_issue("warning", f"Ignored unreadable job history {path}: {exc}")
    return {"version": 1, "items": {}}


def _write_job_state_snapshot(state):
    global JOB_STATE_PATH
    saved_path = _save_json_with_fallback(state, JOB_STATE_PATH, LEGACY_JOB_STATE_PATH, FALLBACK_JOB_STATE_PATH, "Job history")
    if saved_path:
        JOB_STATE_PATH = saved_path
    return saved_path is not None


def save_job_state(state, immediate=False):
    if immediate:
        JSON_WRITER.discard("job-state")
        return _write_job_state_snapshot(state)
    return JSON_WRITER.schedule("job-state", state, _write_job_state_snapshot)


def refine_labels(segments, cue_styles, profile="strict", include_confidence=False):
    min_dur = {"strict": 8.0, "balanced": 4.0, "fast": 0.0, "turbo": 0.0}.get(profile, 4.0)
    raw_to_key = {
        "start": "trim", "intro": "intro", "verse": "verse",
        "bridge": "break", "break": "break", "chorus": "chorus",
        "inst": "drop", "outro": "outro",
    }
    trim_name = cue_styles["trim"][0]
    energies = [float(getattr(seg, "energy", 0.0)) for seg in segments if float(getattr(seg, "energy", 0.0)) > 0]
    median_energy = float(np.median(energies)) if energies else 0.0
    cues = []
    for i, seg in enumerate(segments):
        raw = seg.label
        seg_len = seg.end - seg.start
        prev_raw = segments[i - 1].label if i > 0 else None
        next_raw = segments[i + 1].label if i + 1 < len(segments) else None

        if raw == "end":
            continue
        if raw != "start" and seg_len < min_dur:
            continue

        semantic_hint = getattr(seg, "semantic_hint", None)
        if semantic_hint in cue_styles:
            key = semantic_hint
            label, color = cue_styles[key]
        segment_energy = float(getattr(seg, "energy", 0.0))
        if raw in ("bridge", "break") and not semantic_hint:
            key = "buildup" if next_raw in ("chorus", "inst") and getattr(seg, "rise", 0.0) > 0 else "breakdown"
        elif raw == "inst" and prev_raw == "chorus" and seg_len <= 16.0 and not semantic_hint:
            key = "post"
        elif raw == "inst" and prev_raw == "chorus" and not semantic_hint:
            key = "groove"
        elif raw == "inst" and median_energy > 0 and 0 < segment_energy < median_energy * 0.94 and not semantic_hint:
            key = "groove"
        elif not semantic_hint:
            key = raw_to_key.get(raw)

        if key and key in cue_styles:
            label, color = cue_styles[key]
        else:
            label, color = raw.capitalize(), "#CCCCCC"

        if cues and cues[-1][1] == trim_name and (seg.start - cues[-1][0]) < 0.35:
            cues.pop()
        if cues and cues[-1][1] == label:
            continue
        confidence = getattr(seg, "confidence", None)
        confidence_source = getattr(seg, "confidence_source", "unknown")
        cues.append((seg.start, label, color, confidence, confidence_source) if include_confidence else (seg.start, label, color))
    return cues
def build_serato_markers2(cues):
    entries = bytearray(b"\x01\x01")
    for idx, (pos_sec, name, hc) in enumerate(cues[:8]):
        ms = max(0, int(round(pos_sec * 1000)))
        r, g, b = int(hc[1:3], 16), int(hc[3:5], 16), int(hc[5:7], 16)
        nb = name.encode("utf-8") + b"\x00"
        payload = struct.pack(">BBIBBBBH", 0x00, idx, ms, 0x00, r, g, b, 0x0000) + nb
        entries += b"CUE\x00" + struct.pack(">I", len(payload)) + payload

    entries += b"COLOR\x00" + struct.pack(">I", 4) + b"\x00\xFF\xFF\xFF"
    b64 = base64.b64encode(bytes(entries))
    wrapped = b"\n".join(b64[i:i + 72] for i in range(0, len(b64), 72)) + b"\n"
    return b"\x01\x01" + wrapped

def write_serato_cues(filepath, cues):
    ext = os.path.splitext(filepath)[1].lower()
    v2 = build_serato_markers2(cues)
    orig_stat = os.stat(filepath)
    if ext == ".mp3":
        try:
            tags = ID3(filepath)
        except ID3NoHeaderError:
            tags = ID3()
        tags.delall("GEOB:Serato Markers_")
        tags.delall("GEOB:Serato Markers2")
        tags.add(GEOB(encoding=0, mime="application/octet-stream", desc="Serato Markers2", data=v2))
        tags.save(filepath, v2_version=3)
    elif ext == ".flac":
        a = FLAC(filepath)
        a["SERATO_MARKERS_V2"] = v2[2:].decode("ascii")
        a.save()
    elif ext in (".aif", ".aiff"):
        a = AIFF(filepath)
        if a.tags is None:
            a.add_tags()
        a.tags.delall("GEOB:Serato Markers_")
        a.tags.delall("GEOB:Serato Markers2")
        a.tags.add(GEOB(encoding=0, mime="application/octet-stream", desc="Serato Markers2", data=v2))
        a.save()
    os.utime(filepath, (orig_stat.st_atime, orig_stat.st_mtime))

def write_rekordbox_xml(xml_out_path, tracks_data):
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<DJ_PLAYLISTS Version="1.0.0">',
        '  <PRODUCT Name="AI-DJ-AutoCue" Version="1.6.1" Company="peter2k7" />',
        f'  <COLLECTION Entries="{len(tracks_data)}">',
    ]
    for tid, item in enumerate(tracks_data, start=1):
        fp = item["filepath"]
        title = xml_escape(item.get("title") or os.path.splitext(os.path.basename(fp))[0])
        artist = xml_escape(item.get("artist") or "")
        total_sec = int(round(item.get("duration", 0)))
        bpm = item.get("bpm", 0.0)
        uri_path = urllib.parse.quote(os.path.abspath(fp).replace("\\", "/"), safe="/:")
        location = f"file://localhost/{uri_path.lstrip('/')}"
        bpm_attr = f' AverageBpm="{bpm:.2f}"' if bpm > 0 else ""

        lines.append(
            f'    <TRACK TrackID="{tid}" Name="{title}" Artist="{artist}" '
            f'TotalTime="{total_sec}"{bpm_attr} Location="{xml_escape(location)}">'
        )
        if bpm > 0 and item.get("grid_anchor") is not None:
            lines.append(
                f'      <TEMPO Inizio="{item["grid_anchor"]:.3f}" Bpm="{bpm:.2f}" Metro="4/4" Battito="1" />'
            )
        for slot_idx, (pos_sec, name, hc) in enumerate(item["cues"][:8]):
            r, g, b = int(hc[1:3], 16), int(hc[3:5], 16), int(hc[5:7], 16)
            lines.append(
                f'      <POSITION_MARK Name="{xml_escape(name)}" Type="0" '
                f'Start="{pos_sec:.3f}" Num="{slot_idx}" Red="{r}" Green="{g}" Blue="{b}" />'
            )
        lines.append("    </TRACK>")

    lines.extend([
        "  </COLLECTION>",
        "  <PLAYLISTS>",
        '    <NODE Type="0" Name="ROOT" Count="1">',
        f'      <NODE Name="AI Auto-Cue Import" Type="1" KeyType="0" Entries="{len(tracks_data)}">',
    ])
    for tid in range(1, len(tracks_data) + 1):
        lines.append(f'        <TRACK Key="{tid}" />')
    lines.extend([
        "      </NODE>",
        "    </NODE>",
        "  </PLAYLISTS>",
        "</DJ_PLAYLISTS>",
    ])
    _atomic_write_text(xml_out_path, "\n".join(lines), encoding="utf-8", newline="\r\n")
class _HTDemucsCoreModule(torch.nn.Module):
    def __init__(self, htd):
        super().__init__()
        self.htd = htd

    def forward(self, mag, mix):
        htd = self.htd
        x = mag
        B, C, Fq, T = x.shape
        xt = mix

        saved, saved_t, lengths, lengths_t = [], [], [], []
        for idx, encode in enumerate(htd.encoder):
            lengths.append(x.shape[-1])
            inject = None
            if idx < len(htd.tencoder):
                lengths_t.append(xt.shape[-1])
                tenc = htd.tencoder[idx]
                xt = tenc(xt)
                if not tenc.empty:
                    saved_t.append(xt)
                else:
                    inject = xt
            x = encode(x, inject)
            if idx == 0 and htd.freq_emb is not None:
                frs = torch.arange(x.shape[-2], device=x.device)
                emb = htd.freq_emb(frs).t()[None, :, :, None].expand_as(x)
                x = x + htd.freq_emb_scale * emb
            saved.append(x)
        if htd.crosstransformer:
            if htd.bottom_channels:
                b, c, f, t = x.shape
                x = x.reshape(b, c, f * t)
                x = htd.channel_upsampler(x)
                x = x.reshape(b, -1, f, t)
                xt = htd.channel_upsampler_t(xt)
            x, xt = htd.crosstransformer(x, xt)
            if htd.bottom_channels:
                x = x.reshape(b, -1, f * t)
                x = htd.channel_downsampler(x)
                x = x.reshape(b, -1, f, t)
                xt = htd.channel_downsampler_t(xt)

        for idx, decode in enumerate(htd.decoder):
            skip = saved.pop(-1)
            x, pre = decode(x, skip, lengths.pop(-1))
            offset = htd.depth - len(htd.tdecoder)
            if idx >= offset:
                tdec = htd.tdecoder[idx - offset]
                length_t = lengths_t.pop(-1)
                if tdec.empty:
                    pre = pre[:, :, 0]
                    xt, _ = tdec(pre, None, length_t)
                else:
                    skip = saved_t.pop(-1)
                    xt, _ = tdec(xt, skip, length_t)

        S = len(htd.sources)
        x = x.view(B, S, -1, Fq, T)
        xt = xt.view(B, S, -1, mix.shape[-1])
        return x, xt
def _numpy_safe_spectro(x, n_fft=4096, hop_length=1024):
    samples = x.detach().cpu().float().numpy()
    leading = samples.shape[:-1]
    flattened = samples.reshape(-1, samples.shape[-1])
    window = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    padded = np.pad(flattened, ((0, 0), (n_fft // 2, n_fft // 2)), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft, axis=-1)[..., ::hop_length, :]
    spectrum = np.fft.rfft(frames * window, n=n_fft, axis=-1)
    spectrum = (spectrum / np.sqrt(n_fft)).astype(np.complex64)
    spectrum = np.swapaxes(spectrum, -1, -2)
    return torch.from_numpy(spectrum.reshape(*leading, n_fft // 2 + 1, spectrum.shape[-1]))


def _numpy_safe_ispectro(z, hop_length=1024, length=None):
    values = z.detach().cpu().numpy().astype(np.complex64, copy=False)
    leading = values.shape[:-2]
    frequency_count, frame_count = values.shape[-2:]
    n_fft = 2 * frequency_count - 2
    flat = values.reshape(-1, frequency_count, frame_count)
    window = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    output_length = (frame_count - 1) * hop_length + n_fft
    output = np.zeros((flat.shape[0], output_length), dtype=np.float32)
    norm = np.zeros(output_length, dtype=np.float32)
    for frame_index in range(frame_count):
        start = frame_index * hop_length
        inverse = np.fft.irfft(
            flat[:, :, frame_index] * np.sqrt(n_fft),
            n=n_fft,
            axis=-1,
        ).astype(np.float32)
        output[:, start:start + n_fft] += inverse * window
        norm[start:start + n_fft] += window * window
    output /= np.maximum(norm[None, :], 1e-12)
    crop = n_fft // 2
    target_length = max(0, output_length - 2 * crop) if length is None else int(length)
    output = output[:, crop:crop + target_length]
    return torch.from_numpy(output.reshape(*leading, target_length))


def _safe_htdemucs_spec(model, mix):
    hop = model.hop_length
    n_fft = model.nfft
    target_frames = int(math.ceil(mix.shape[-1] / hop))
    padding = hop // 2 * 3
    padded = torch.nn.functional.pad(
        mix,
        (padding, padding + target_frames * hop - mix.shape[-1]),
        mode="reflect",
    )
    spectrum = _numpy_safe_spectro(padded, n_fft, hop)[..., :-1, :]
    return spectrum[..., 2:2 + target_frames]


def _safe_htdemucs_ispec(model, spectrum, length=None, scale=0):
    hop = model.hop_length // (4 ** scale)
    padded = torch.nn.functional.pad(spectrum, (0, 0, 0, 1))
    padded = torch.nn.functional.pad(padded, (2, 2))
    padding = hop // 2 * 3
    target_length = hop * int(math.ceil(length / hop)) + 2 * padding
    restored = _numpy_safe_ispectro(padded, hop_length=hop, length=target_length)
    return restored[..., padding:padding + length]


def _safe_htdemucs_mask(model, spectrum, mask):
    if model.cac:
        values = mask.detach().cpu().float().numpy()
        batch, sources, packed_channels, frequency, frames = values.shape
        channels = packed_channels // 2
        paired = values.reshape(batch, sources, channels, 2, frequency, frames).transpose(0, 1, 2, 4, 5, 3)
        complex_values = paired[..., 0].astype(np.float32) + 1j * paired[..., 1].astype(np.float32)
        return torch.from_numpy(complex_values)
    if model.training:
        return model._wiener(mask, spectrum, model.end_iters)
    if model.wiener_iters < 0:
        spectrum_expanded = spectrum[:, None]
        return spectrum_expanded / (1e-8 + spectrum_expanded.abs()) * mask
    return model._wiener(mask, spectrum, model.wiener_iters)


def _install_safe_stem_fft(model):
    children = list(getattr(model, "models", []) or [])
    if children:
        for child in children:
            _install_safe_stem_fft(child)
        return
    if hasattr(model, "_spec") and hasattr(model, "_ispec"):
        model._spec = types.MethodType(_safe_htdemucs_spec, model)
        model._ispec = types.MethodType(_safe_htdemucs_ispec, model)
        model._mask = types.MethodType(_safe_htdemucs_mask, model)


class _DmlTorchHTDemucsWrapper(torch.nn.Module):
    def __init__(self, htd, device):
        super().__init__()
        self.htd = htd
        self.core = _HTDemucsCoreModule(htd).to(device).eval()
        self.sources = htd.sources
        self.samplerate = htd.samplerate
        self.segment = htd.segment
        self.audio_channels = htd.audio_channels
        self.device = device

    def to(self, *_args, **_kwargs):
        return self

    def forward(self, mix):
        with torch.inference_mode(False), torch.no_grad():
            mix_cpu = mix.detach().cpu().float().clone()
            training_length = int(self.segment * self.samplerate)
            length_pre_pad = None
            if mix_cpu.shape[-1] < training_length:
                length_pre_pad = mix_cpu.shape[-1]
                mix_cpu = torch.nn.functional.pad(mix_cpu, (0, training_length - length_pre_pad))
            spectrum = _safe_htdemucs_spec(self.htd, mix_cpu)
            magnitude = self.htd._magnitude(spectrum).contiguous()
            magnitude_mean = magnitude.mean(dim=(1, 2, 3), keepdim=True)
            magnitude_std = magnitude.std(dim=(1, 2, 3), keepdim=True)
            mix_mean = mix_cpu.mean(dim=(1, 2), keepdim=True)
            mix_std = mix_cpu.std(dim=(1, 2), keepdim=True)
            frequency_output, time_output = self.core(
                ((magnitude - magnitude_mean) / (1e-5 + magnitude_std)).to(self.device),
                ((mix_cpu - mix_mean) / (1e-5 + mix_std)).to(self.device),
            )
            frequency_output = frequency_output.cpu() * magnitude_std[:, None] + magnitude_mean[:, None]
            time_output = time_output.cpu() * mix_std[:, None] + mix_mean[:, None]
            masked = self.htd._mask(spectrum, frequency_output)
            output = _safe_htdemucs_ispec(self.htd, masked, training_length) + time_output
            if length_pre_pad:
                output = output[..., :length_pre_pad]
            return output


class _DmlOnnxHTDemucsWrapper(torch.nn.Module):
    def __init__(self, htd, ort_sess):
        super().__init__()
        self.htd = htd
        self.ort_sess = ort_sess
        self.sources = htd.sources
        self.samplerate = htd.samplerate
        self.segment = htd.segment
        self.audio_channels = htd.audio_channels

    def forward(self, mix):
        htd = self.htd
        mix_cpu = mix.cpu().float()
        training_length = int(htd.segment * htd.samplerate)
        length_pre_pad = None
        if mix_cpu.shape[-1] < training_length:
            length_pre_pad = mix_cpu.shape[-1]
            mix_cpu = torch.nn.functional.pad(mix_cpu, (0, training_length - length_pre_pad))
        z = _safe_htdemucs_spec(htd, mix_cpu)
        mag = htd._magnitude(z).contiguous()
        mag_mean = mag.mean(dim=(1, 2, 3), keepdim=True)
        mag_std = mag.std(dim=(1, 2, 3), keepdim=True)
        mix_mean = mix_cpu.mean(dim=(1, 2), keepdim=True)
        mix_std = mix_cpu.std(dim=(1, 2), keepdim=True)
        x_freq_np, xt_time_np = self.ort_sess.run(None, {
            "mag": ((mag - mag_mean) / (1e-5 + mag_std)).numpy(),
            "mix": ((mix_cpu - mix_mean) / (1e-5 + mix_std)).contiguous().numpy(),
        })
        frequency_output = torch.from_numpy(x_freq_np) * mag_std[:, None] + mag_mean[:, None]
        time_output = torch.from_numpy(xt_time_np) * mix_std[:, None] + mix_mean[:, None]
        zout = htd._mask(z, frequency_output)
        out = _safe_htdemucs_ispec(htd, zout, training_length) + time_output
        if length_pre_pad:
            out = out[..., :length_pre_pad]
        return out

_DEMUCS_STEM_MODEL = {"model": None, "device": None, "dml_onnx_active": False}

def _build_dml_onnx_wrapper(htd_cpu):
    if _ort is None or "DmlExecutionProvider" not in _ort.get_available_providers():
        return None
    cache_dir = os.path.join(os.environ.get("LOCALAPPDATA", tempfile.gettempdir()), "AI-DJ-AutoCue")
    os.makedirs(cache_dir, exist_ok=True)
    onnx_path = os.path.join(cache_dir, "htdemucs_core_v2.onnx")
    if not os.path.exists(onnx_path):
        training_length = int(htd_cpu.segment * htd_cpu.samplerate)
        dummy_mix = torch.zeros(1, htd_cpu.audio_channels, training_length, dtype=torch.float32)
        dummy_mag = htd_cpu._magnitude(_safe_htdemucs_spec(htd_cpu, dummy_mix))
        dummy_mag = (dummy_mag - dummy_mag.mean(dim=(1, 2, 3), keepdim=True)) / (1e-5 + dummy_mag.std(dim=(1, 2, 3), keepdim=True))
        dummy_mix = (dummy_mix - dummy_mix.mean(dim=(1, 2), keepdim=True)) / (1e-5 + dummy_mix.std(dim=(1, 2), keepdim=True))
        core = _HTDemucsCoreModule(htd_cpu).eval()
        tmp_onnx = onnx_path + ".tmp"
        torch.onnx.export(
            core,
            (dummy_mag, dummy_mix),
            tmp_onnx,
            input_names=["mag", "mix"],
            output_names=["x_freq", "xt_time"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        os.replace(tmp_onnx, onnx_path)
    so = _ort.SessionOptions()
    so.enable_mem_pattern = False
    so.execution_mode = _ort.ExecutionMode.ORT_SEQUENTIAL
    sess = _ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
    return _DmlOnnxHTDemucsWrapper(htd_cpu, sess)
def _get_demucs_stem_model(device="cuda"):
    dev = _resolve_torch_device(device)
    if _DEMUCS_STEM_MODEL["model"] is not None and str(_DEMUCS_STEM_MODEL["device"]) == str(dev):
        return _DEMUCS_STEM_MODEL["model"], dev
    from demucs_infer.pretrained import get_model
    mdl = get_model("htdemucs")
    mdl.eval()
    if IS_DIRECTML or str(dev).casefold() == "cpu":
        _install_safe_stem_fft(mdl)
        try:
            bag_models = list(getattr(mdl, "models", []) or [])
            core_model = bag_models[0] if len(bag_models) == 1 else mdl
            if IS_DIRECTML:
                dml_wrap = _DmlTorchHTDemucsWrapper(core_model, dev)
                _DEMUCS_STEM_MODEL["model"] = dml_wrap
                _DEMUCS_STEM_MODEL["device"] = dev
                _DEMUCS_STEM_MODEL["dml_onnx_active"] = True
                return dml_wrap, torch.device("cpu")
            dml_wrap = _build_dml_onnx_wrapper(core_model.cpu())
            if dml_wrap is not None:
                _DEMUCS_STEM_MODEL["model"] = dml_wrap
                _DEMUCS_STEM_MODEL["device"] = dev
                return dml_wrap, torch.device("cpu")
        except Exception:
            pass
        mdl.to("cpu")
        _DEMUCS_STEM_MODEL["model"] = mdl
        _DEMUCS_STEM_MODEL["device"] = dev
        return mdl, torch.device("cpu")
    mdl.to(dev)
    _DEMUCS_STEM_MODEL["model"] = mdl
    _DEMUCS_STEM_MODEL["device"] = dev
    return mdl, dev

def _run_htdemucs_with_fallback(wav, device):
    from demucs_infer.apply import apply_model
    mdl, dev = _get_demucs_stem_model(device)
    try:
        mix = wav.unsqueeze(0).to(dev)
        ref = mix.mean(0)
        mix_norm = (mix - ref.mean()) / (ref.std() + 1e-8)
        sources = apply_model(mdl, mix_norm, shifts=1, split=True, overlap=0.1, progress=False)[0]
        sources = sources * (ref.std() + 1e-8) + ref.mean()
        return {name: sources[i].cpu() for i, name in enumerate(list(mdl.sources))}
    except Exception:
        _DEMUCS_STEM_MODEL["model"] = None
        mdl_cpu, cpu_dev = _get_demucs_stem_model("cpu")
        mix = wav.unsqueeze(0).to(cpu_dev)
        ref = mix.mean(0)
        mix_norm = (mix - ref.mean()) / (ref.std() + 1e-8)
        sources = apply_model(mdl_cpu, mix_norm, shifts=1, split=True, overlap=0.1, progress=False)[0]
        sources = sources * (ref.std() + 1e-8) + ref.mean()
        return {name: sources[i].cpu() for i, name in enumerate(list(mdl_cpu.sources))}
def _source_sample_rate(filepath, fallback=44100):
    try:
        media = MutagenFile(filepath)
        rate = int(getattr(getattr(media, "info", None), "sample_rate", 0) or 0)
        if rate > 0:
            return 44100 if rate > 96000 else rate
    except Exception:
        pass
    return fallback


def _read_ebml_vint(data, offset, element_id=False):
    if offset >= len(data):
        raise ValueError("Truncated EBML element")
    first = data[offset]
    mask = 0x80
    width = 1
    while width <= 8 and not (first & mask):
        mask >>= 1
        width += 1
    if width > 8 or offset + width > len(data):
        raise ValueError("Invalid EBML VINT")
    raw = data[offset:offset + width]
    if element_id:
        return int.from_bytes(raw, "big"), width, False
    value = first & (mask - 1)
    for byte in raw[1:]:
        value = (value << 8) | byte
    unknown = all(byte == 0xFF for byte in raw[1:]) and first == mask | (mask - 1)
    return value, width, unknown


def _encode_ebml_size(value, width):
    limit = (1 << (7 * width)) - 1
    if value < 0 or value >= limit:
        raise ValueError("EBML element size no longer fits")
    raw = value.to_bytes(width, "big")
    marker = 1 << (8 - width)
    if raw[0] & marker:
        raise ValueError("EBML size marker collision")
    return bytes([raw[0] | marker]) + raw[1:]


def _stamp_vdj_matroska_signature(filepath):
    signature = b"VirtualDJ 2026.9746.stems2" if os.name == "nt" else b"VirtualDJ i.stems2"
    with open(filepath, "rb") as source:
        header = source.read(min(os.path.getsize(filepath), 2 * 1024 * 1024))

    offset = 0
    segment_data = segment_end = None
    while offset + 4 <= len(header):
        element_id, id_width, _ = _read_ebml_vint(header, offset, element_id=True)
        size, size_width, unknown = _read_ebml_vint(header, offset + id_width)
        payload = offset + id_width + size_width
        if element_id == 0x18538067:
            segment_data = payload
            segment_end = None if unknown else payload + size
            break
        if unknown:
            break
        offset = payload + size
    if segment_data is None:
        raise ValueError("Matroska Segment element not found")

    offset = segment_data
    info_data = info_end = None
    search_end = segment_end if segment_end is not None else len(header)
    while offset + 2 <= search_end:
        element_id, id_width, _ = _read_ebml_vint(header, offset, element_id=True)
        size, size_width, unknown = _read_ebml_vint(header, offset + id_width)
        payload = offset + id_width + size_width
        if element_id == 0x1549A966:
            if unknown:
                raise ValueError("Matroska Info size is unknown")
            info_data, info_end = payload, payload + size
            break
        if unknown:
            break
        offset = payload + size
    if info_data is None or info_end is None or info_end > len(header):
        raise ValueError("Matroska Info element not found")

    children = []
    offset = info_data
    while offset < info_end:
        element_id, id_width, _ = _read_ebml_vint(header, offset, element_id=True)
        size, size_width, unknown = _read_ebml_vint(header, offset + id_width)
        payload = offset + id_width + size_width
        if unknown or payload + size > info_end:
            raise ValueError("Invalid Matroska Info child")
        children.append((element_id, header[offset:payload + size]))
        offset = payload + size
    if not any(element_id == 0x4D80 for element_id, _ in children) or not any(element_id == 0x5741 for element_id, _ in children):
        raise ValueError("Matroska MuxingApp/WritingApp elements not found")

    preserved = b"".join(
        raw for element_id, raw in children
        if element_id not in (0x4D80, 0x5741, 0x4489)
    )
    available = (info_end - info_data) - len(preserved)
    new_writing = b"\x57\x41" + _encode_ebml_size(len(signature), 1) + signature
    replacement_tail = None
    for mux_payload_length in range(1, min(64, available)):
        mux_payload = (b"Lavf" + (b"x" * mux_payload_length))[:mux_payload_length]
        new_muxing = b"\x4d\x80" + _encode_ebml_size(len(mux_payload), 1) + mux_payload
        padding = available - len(new_writing) - len(new_muxing)
        if padding < 0:
            continue
        if padding == 0:
            replacement_tail = new_muxing + new_writing
            break
        if padding >= 2:
            void_payload = padding - 2
            if void_payload < 127:
                replacement_tail = new_muxing + new_writing + b"\xec" + _encode_ebml_size(void_payload, 1) + (b"\x00" * void_payload)
                break
    if replacement_tail is None or len(preserved) + len(replacement_tail) != info_end - info_data:
        raise ValueError("Matroska Info has insufficient removable space for VirtualDJ signature")

    with open(filepath, "r+b") as target:
        target.seek(info_data)
        target.write(preserved + replacement_tail)


def _find_ffprobe():
    executable_name = "ffprobe.exe" if os.name == "nt" else "ffprobe"
    search_roots = []
    if getattr(sys, "frozen", False):
        search_roots.append(getattr(sys, "_MEIPASS", ""))
        search_roots.append(os.path.dirname(os.path.abspath(sys.argv[0])))
    if FFMPEG_BIN and os.path.isabs(FFMPEG_BIN):
        search_roots.append(os.path.dirname(os.path.abspath(FFMPEG_BIN)))

    for root in filter(None, dict.fromkeys(search_roots)):
        direct = os.path.join(root, executable_name)
        if _usable_media_binary(direct):
            return direct
        matches = glob.glob(os.path.join(root, "**", executable_name), recursive=True)
        matches = [path for path in matches if _usable_media_binary(path)]
        if matches:
            return matches[0]
    return shutil.which("ffprobe") or executable_name


def _vdj_stems_are_valid(sidecar_path, source_path=None):
    if not os.path.isfile(sidecar_path):
        return False
    try:
        with open(sidecar_path, "rb") as sidecar:
            header = sidecar.read(2 * 1024 * 1024)
            if b".stems2" not in header:
                return False
            if os.name == "nt" and b"VirtualDJ 2026.9746.stems2" not in header:
                return False
        probe = _find_ffprobe()
        si = subprocess.STARTUPINFO() if os.name == "nt" else None
        if si:
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        result = subprocess.run(
            [
                probe, "-v", "error", "-select_streams", "a",
                "-show_entries", "stream=index,codec_name,sample_rate,channels:stream_tags=title:stream_disposition=default",
                "-of", "json", sidecar_path,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            startupinfo=si,
            timeout=30,
        )
        if result.returncode != 0:
            return False
        streams = json.loads(result.stdout).get("streams", [])
        expected_titles = ["vocal", "hihat", "bass", "instruments", "kick"]
        if len(streams) != 5:
            return False
        if [str(stream.get("tags", {}).get("title", "")).strip() for stream in streams] != expected_titles:
            return False
        if any(int(stream.get("channels", 0)) != 2 for stream in streams):
            return False
        if any(int(stream.get("disposition", {}).get("default", 0)) != 0 for stream in streams):
            return False
        source_path = source_path or (sidecar_path[:-len(".vdjstems")] if sidecar_path.endswith(".vdjstems") else "")
        if source_path and os.path.isfile(source_path):
            expected_rate = _source_sample_rate(source_path)
            if any(int(stream.get("sample_rate", 0)) != expected_rate for stream in streams):
                return False
        return True
    except (OSError, ValueError, json.JSONDecodeError, subprocess.SubprocessError):
        return False


def export_all_stems(filepath, stem_provider=None, make_vdj=True, make_mp3=False, device="cuda", overwrite=False, output_dir=None):
    destination = os.path.abspath(output_dir) if output_dir else os.path.dirname(os.path.abspath(filepath))
    os.makedirs(destination, exist_ok=True)
    track_stem_name = os.path.splitext(os.path.basename(filepath))[0].rstrip(" .") or "Track"
    vdj_out = os.path.join(destination, os.path.basename(filepath) + ".vdjstems")
    mp3_dir = os.path.join(destination, "Stems", track_stem_name)

    need_vdj = make_vdj and (overwrite or not _vdj_stems_are_valid(vdj_out, filepath))
    need_mp3 = make_mp3 and (overwrite or not os.path.exists(os.path.join(mp3_dir, "vocals.mp3")))
    if not need_vdj and not need_mp3:
        return "skipped"

    wav, sr = torchaudio.load(filepath)
    source_rate = _source_sample_rate(filepath, sr)
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)

    with torch.inference_mode():
        sep = _run_htdemucs_with_fallback(wav, device)
        vocals = sep["vocals"]
        other = sep["other"]
        bass = sep["bass"]
        drums = sep["drums"]

        hihat, kick = None, None
        if need_vdj:
            n_fft = 2048
            hop = 512
            stft = _numpy_safe_spectro(drums, n_fft=n_fft, hop_length=hop)
            frequencies = torch.fft.rfftfreq(n_fft, d=1.0 / sr).view(1, -1, 1)
            hihat_mask = (frequencies >= 2400.0).float()
            hihat = _numpy_safe_ispectro(stft * hihat_mask, hop_length=hop, length=drums.shape[1])
            kick = drums - hihat

    si = subprocess.STARTUPINFO() if os.name == "nt" else None
    if si:
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW

    tmp_dir = tempfile.mkdtemp(prefix="djstems_")
    done_tags = []
    encode_jobs = []
    try:
        if need_vdj:
            streams = [
                ("vocal", vocals),
                ("hihat", hihat),
                ("bass", bass),
                ("instruments", other),
                ("kick", kick),
            ]
            cmd = [FFMPEG_BIN, "-y", "-v", "error"]
            for idx, (title, tensor) in enumerate(streams):
                raw_p = os.path.join(tmp_dir, f"{idx}_{title}.f32")
                tensor.clamp(-1.0, 1.0).cpu().numpy().T.astype(np.float32).tofile(raw_p)
                cmd.extend(["-f", "f32le", "-ar", str(sr), "-ac", "2", "-i", raw_p])
            for idx in range(len(streams)):
                cmd.extend(["-map", f"{idx}:a"])
            for idx, (title, _) in enumerate(streams):
                cmd.extend([f"-metadata:s:a:{idx}", f"title={title}", f"-disposition:a:{idx}", "0"])
            tmp_vdj_out = f"{vdj_out}.tmp-{os.getpid()}-{threading.get_ident()}"
            cmd.extend(["-c:a", "aac", "-b:a", "320k", "-ar", str(source_rate), "-f", "matroska", tmp_vdj_out])

            def encode_vdj(command=cmd, temporary_output=tmp_vdj_out):
                try:
                    subprocess.check_call(command, startupinfo=si)
                    _stamp_vdj_matroska_signature(temporary_output)
                    if not _vdj_stems_are_valid(temporary_output, filepath):
                        raise RuntimeError("Generated VirtualDJ stem sidecar failed compatibility validation")
                    os.replace(temporary_output, vdj_out)
                    return ".vdjstems"
                finally:
                    if os.path.exists(temporary_output):
                        os.remove(temporary_output)

            encode_jobs.append((".vdjstems", encode_vdj))

        if need_mp3:
            os.makedirs(mp3_dir, exist_ok=True)
            for name, tensor in (("vocals", vocals), ("drums", drums), ("bass", bass), ("melody", other)):
                raw_p = os.path.join(tmp_dir, f"mp3_{name}.f32")
                tensor.clamp(-1.0, 1.0).cpu().numpy().T.astype(np.float32).tofile(raw_p)
                mp3_out = os.path.join(mp3_dir, f"{name}.mp3")
                cmd = [
                    FFMPEG_BIN, "-y", "-v", "error",
                    "-f", "f32le", "-ar", str(sr), "-ac", "2", "-i", raw_p,
                    "-c:a", "libmp3lame", "-b:a", "320k", mp3_out
                ]
                temp_mp3_out = f"{mp3_out}.tmp-{os.getpid()}-{threading.get_ident()}.mp3"
                cmd[-1] = temp_mp3_out

                def encode_mp3(command=cmd, temporary_output=temp_mp3_out, final_output=mp3_out):
                    try:
                        subprocess.check_call(command, startupinfo=si)
                        os.replace(temporary_output, final_output)
                        return "4xMP3"
                    finally:
                        if os.path.exists(temporary_output):
                            os.remove(temporary_output)

                encode_jobs.append(("4xMP3", encode_mp3))

        if encode_jobs:
            worker_count = min(4, len(encode_jobs))
            with ThreadPoolExecutor(max_workers=worker_count) as encoder_pool:
                futures = [encoder_pool.submit(worker) for _label, worker in encode_jobs]
                for future in futures:
                    tag = future.result()
                    if tag not in done_tags:
                        done_tags.append(tag)

        return "+".join(done_tags)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
def get_audio_meta(filepath, vdj_entry=None):
    meta = {"duration": 0.0, "bpm": 0.0, "grid_anchor": None, "title": "", "artist": "", "genre": "", "key": ""}
    if vdj_entry is not None:
        song = vdj_entry[1]
        infos = song.find("Infos")
        if infos is not None and infos.get("SongLength"):
            try:
                meta["duration"] = float(infos.get("SongLength"))
            except ValueError:
                pass
        tags = song.find("Tags")
        if tags is not None:
            meta["title"] = tags.get("Title", "")
            meta["artist"] = tags.get("Author", "")
            meta["genre"] = tags.get("Genre", "")
            meta["key"] = tags.get("Key", "") or tags.get("InitialKey", "")
        scan = song.find("Scan")
        if scan is not None and scan.get("Bpm"):
            try:
                spb = float(scan.get("Bpm"))
                if spb > 0:
                    meta["bpm"] = 60.0 / spb
            except ValueError:
                pass
        for p in song.findall("Poi"):
            if (p.get("Type") == "beatgrid" or (p.get("Type") == "automix" and p.get("Point") == "cutStart")) and p.get("Pos"):
                try:
                    meta["grid_anchor"] = float(p.get("Pos"))
                    break
                except ValueError:
                    pass
        if meta["grid_anchor"] is None and scan is not None and scan.get("Phase"):
            try:
                meta["grid_anchor"] = float(scan.get("Phase"))
            except ValueError:
                pass
    try:
        audio = MutagenFile(filepath)
        if audio is not None and getattr(audio, "info", None) is not None and meta["duration"] <= 0:
            meta["duration"] = float(audio.info.length)
        tags = getattr(audio, "tags", None) if audio is not None else None
        if tags is not None:
            if not meta["genre"]:
                genre_value = tags.get("genre") or tags.get("TCON")
                if isinstance(genre_value, (list, tuple)):
                    genre_value = genre_value[0] if genre_value else ""
                if hasattr(genre_value, "text"):
                    genre_value = genre_value.text[0] if genre_value.text else ""
                meta["genre"] = str(genre_value or "")
            if not meta["key"]:
                key_value = tags.get("initialkey") or tags.get("INITIALKEY") or tags.get("TKEY") or tags.get("key")
                if isinstance(key_value, (list, tuple)):
                    key_value = key_value[0] if key_value else ""
                if hasattr(key_value, "text"):
                    key_value = key_value.text[0] if key_value.text else ""
                meta["key"] = str(key_value or "")
            if meta["bpm"] <= 0:
                bpm_value = tags.get("bpm") or tags.get("TBPM") or tags.get("BPM")
                if isinstance(bpm_value, (list, tuple)):
                    bpm_value = bpm_value[0] if bpm_value else ""
                if hasattr(bpm_value, "text"):
                    bpm_value = bpm_value.text[0] if bpm_value.text else ""
                try:
                    meta["bpm"] = float(str(bpm_value).strip().split(" ", 1)[0]) if bpm_value else 0.0
                except ValueError:
                    pass
    except Exception:
        pass
    return meta

def get_db_path(target=""):
    if not target:
        candidates = []
        if os.name == "nt":
            try:
                import string
                for letter in string.ascii_uppercase:
                    root_db = os.path.join(letter + ":\\", "VirtualDJ", "database.xml")
                    if os.path.exists(root_db):
                        candidates.append(root_db)
            except Exception:
                pass
        candidates.append(os.path.expanduser(r"~\Documents\VirtualDJ\database.xml" if os.name == "nt" else "~/Library/Application Support/VirtualDJ/database.xml"))
        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
        return candidates[-1]
    abs_target = os.path.abspath(target)
    if os.name == "nt":
        drv = os.path.splitdrive(abs_target)[0]
        ddb = os.path.join(drv + "\\", "VirtualDJ", "database.xml")
        if drv and os.path.exists(ddb):
            return ddb
        return get_db_path("")
    else:
        parts = abs_target.split(os.sep)
        if len(parts) > 2 and parts[1] == "Volumes":
            vol_db = os.path.join(os.sep, "Volumes", parts[2], "VirtualDJ", "database.xml")
            if os.path.exists(vol_db):
                return vol_db
        return os.path.expanduser("~/Library/Application Support/VirtualDJ/database.xml")
def snap_grid(pos, song_elem, label="", trim_label="Trim", audio_cache=None):
    scan = song_elem.find("Scan")
    if scan is None or not scan.get("Bpm"):
        return pos
    try:
        spb = float(scan.get("Bpm"))
    except ValueError:
        return pos
    if spb <= 0:
        return pos

    anc = None
    for p in song_elem.findall("Poi"):
        if (p.get("Type") == "beatgrid" or (p.get("Type") == "automix" and p.get("Point") == "cutStart")) and p.get("Pos"):
            try:
                anc = float(p.get("Pos"))
                break
            except ValueError:
                pass
    if anc is None and scan.get("Phase"):
        try:
            anc = float(scan.get("Phase"))
        except ValueError:
            pass
    if anc is None:
        return pos

    bar = spb * 4.0
    phrase = bar * 4.0

    nearest_phrase = anc + round((pos - anc) / phrase) * phrase
    if abs(nearest_phrase - pos) <= bar * 1.5:
        snapped = max(0.0, nearest_phrase)
    else:
        snapped = max(0.0, anc + round((pos - anc) / bar) * bar)

    if audio_cache is not None and label.lower() in ("drop", "chorus") and label != trim_label:
        wav, sr = audio_cache
        mono = wav.mean(dim=0)
        best_pos = snapped
        best_jump = -1e9
        for bar_offset in (-3, -2, -1, 0, 1, 2, 3):
            cand = snapped + (bar_offset * bar)
            if cand < bar or (cand + bar) * sr >= mono.numel():
                continue
            s0 = int((cand - bar) * sr)
            s1 = int(cand * sr)
            s2 = int((cand + bar) * sr)
            e_before = float((mono[s0:s1] ** 2).mean().item())
            e_after = float((mono[s1:s2] ** 2).mean().item())
            jump = e_after - (e_before * 1.20)
            if jump > best_jump:
                best_jump = jump
                best_pos = cand
        snapped = max(0.0, best_pos)

    return max(0.0, anc + round((snapped - anc) / bar) * bar)


def _refine_audio_beat_grid(wav, sr, bpm_hint=0.0, max_seconds=120.0):
    try:
        import librosa
    except ImportError:
        return None
    mono = wav.mean(dim=0).detach().cpu().float().numpy()
    analysis_rate = 11025
    if int(sr) != analysis_rate:
        mono = librosa.resample(mono, orig_sr=int(sr), target_sr=analysis_rate)
    max_samples = int(min(max_seconds, mono.size / analysis_rate) * analysis_rate)
    mono = mono[:max_samples]
    if mono.size < analysis_rate * 8:
        return None
    hop_length = 512
    onset = librosa.onset.onset_strength(y=mono, sr=analysis_rate, hop_length=hop_length)
    start_bpm = float(bpm_hint) if 60.0 <= float(bpm_hint or 0.0) <= 200.0 else 120.0
    tempo, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset,
        sr=analysis_rate,
        hop_length=hop_length,
        start_bpm=start_bpm,
        units="frames",
    )
    tempo_value = float(np.asarray(tempo).reshape(-1)[0]) if np.asarray(tempo).size else 0.0
    beat_frames = np.asarray(beat_frames, dtype=np.int64).reshape(-1)
    if not 60.0 <= tempo_value <= 200.0 or beat_frames.size < 4:
        return None
    beat_frames = beat_frames[beat_frames < onset.size]
    intervals = np.diff(beat_frames).astype(np.float64)
    regularity = 1.0
    if intervals.size:
        mean_interval = float(np.mean(intervals))
        if mean_interval > 0:
            regularity = max(0.0, 1.0 - float(np.std(intervals) / mean_interval))
    downbeat_scores = []
    for phase in range(4):
        values = onset[beat_frames[phase::4]] if beat_frames[phase::4].size else np.asarray([], dtype=float)
        downbeat_scores.append(float(np.mean(values)) if values.size else 0.0)
    downbeat_phase = int(np.argmax(downbeat_scores))
    anchor = float(beat_frames[downbeat_phase] * hop_length / analysis_rate)
    phase_strength = (max(downbeat_scores) + 1e-9) / (float(np.mean(downbeat_scores)) + 1e-9)
    confidence = max(0.0, min(1.0, 0.48 + regularity * 0.30 + min(0.20, (phase_strength - 1.0) * 0.12)))
    return {
        "bpm": tempo_value,
        "anchor": anchor,
        "confidence": confidence,
        "source": "audio-librosa-downbeat",
        "beat_seconds": 60.0 / tempo_value,
    }


def infer_audio_beat_grid(wav, sr, bpm_hint=0.0, max_seconds=180.0):
    if wav is None or int(sr) <= 0:
        return {"bpm": 0.0, "anchor": None, "confidence": 0.0, "source": "audio-unavailable"}
    mono = wav.mean(dim=0).detach().cpu().float().numpy()
    if mono.size < 2:
        return {"bpm": 0.0, "anchor": None, "confidence": 0.0, "source": "audio-unavailable"}

    sample_step = max(1, int(round(float(sr) / 4000.0)))
    samples = mono[::sample_step]
    sample_rate = float(sr) / sample_step
    max_samples = int(min(max_seconds, samples.size / sample_rate) * sample_rate)
    samples = samples[:max_samples]
    hop = max(16, int(round(sample_rate * 0.005)))
    usable = (samples.size // hop) * hop
    if usable < hop * 120:
        return {"bpm": 0.0, "anchor": None, "confidence": 0.0, "source": "audio-short"}
    framed = samples[:usable].reshape(-1, hop)
    energy = np.sqrt(np.mean(framed.astype(np.float64) ** 2, axis=1) + 1e-12)
    energy -= np.median(energy)
    energy = np.maximum(energy, 0.0)
    onset = np.maximum(np.diff(energy, prepend=energy[0]), 0.0)
    onset += energy * 0.18
    onset -= onset.mean()
    onset = np.maximum(onset, 0.0)
    peak = float(np.percentile(onset, 99.5)) if onset.size else 0.0
    if peak <= 1e-8:
        return {"bpm": 0.0, "anchor": None, "confidence": 0.0, "source": "audio-flat"}
    onset = np.clip(onset / peak, 0.0, 1.0)
    frame_rate = sample_rate / hop

    hint = float(bpm_hint or 0.0)
    if 60.0 <= hint <= 200.0:
        bpm_candidates = np.arange(max(60.0, hint - 4.0), min(200.0, hint + 4.0) + 0.25, 0.25)
    else:
        bpm_candidates = np.concatenate((np.arange(60.0, 120.0, 0.5), np.arange(120.0, 200.5, 0.5)))

    best_bpm = 0.0
    best_period = 0
    best_score = -1.0
    lag_scores = {}
    envelope = onset - onset.mean()
    norm = float(np.sqrt(np.dot(envelope, envelope)))
    if norm <= 1e-8:
        return {"bpm": 0.0, "anchor": None, "confidence": 0.0, "source": "audio-flat"}
    for candidate_bpm in bpm_candidates:
        lag = max(1, int(round(frame_rate * 60.0 / float(candidate_bpm))))
        if lag >= envelope.size // 2:
            continue
        left = envelope[:-lag]
        right = envelope[lag:]
        score = float(np.dot(left, right)) / max(1e-8, norm * float(np.sqrt(np.dot(right, right))))
        octave_boost = 0.0
        double_lag = lag * 2
        if double_lag < envelope.size // 2:
            double_score = float(np.dot(envelope[:-double_lag], envelope[double_lag:])) / max(1e-8, norm * float(np.sqrt(np.dot(envelope[double_lag:], envelope[double_lag:]))))
            octave_boost = max(0.0, double_score) * 0.08
        score += octave_boost
        lag_scores[lag] = max(score, lag_scores.get(lag, score))
        if score > best_score:
            best_score = score
            best_bpm = float(candidate_bpm)
            best_period = lag

    if best_period <= 0 or best_bpm <= 0:
        return {"bpm": 0.0, "anchor": None, "confidence": 0.0, "source": "audio-no-tempo"}

    refined_period = float(best_period)
    left_score = lag_scores.get(best_period - 1)
    center_score = lag_scores.get(best_period, best_score)
    right_score = lag_scores.get(best_period + 1)
    if left_score is not None and right_score is not None:
        denominator = left_score - 2.0 * center_score + right_score
        if abs(denominator) > 1e-9:
            refined_period += 0.5 * (left_score - right_score) / denominator
    refined_period = max(1.0, refined_period)
    best_bpm = frame_rate * 60.0 / refined_period
    if best_bpm > 150.0:
        half_period_lag = int(round(refined_period * 2.0))
        half_score = max(
            lag_scores.get(half_period_lag - 1, -1.0),
            lag_scores.get(half_period_lag, -1.0),
            lag_scores.get(half_period_lag + 1, -1.0),
        )
        if half_score >= best_score * 0.40:
            best_period = half_period_lag
            refined_period = float(half_period_lag)
            best_bpm = frame_rate * 60.0 / refined_period

    phase_count = min(best_period, max(4, int(round(best_period))))
    phase_scores = []
    for phase in range(phase_count):
        values = onset[phase::best_period]
        if values.size:
            phase_scores.append(float(np.mean(values) + np.max(values) * 0.12))
        else:
            phase_scores.append(0.0)
    beat_phase = int(np.argmax(phase_scores))
    beat_strength = max(phase_scores) + 1e-12
    downbeat_scores = []
    for beat_offset in range(4):
        phase = (beat_phase + beat_offset * best_period) % (best_period * 4)
        values = onset[phase::best_period * 4]
        downbeat_scores.append(float(np.mean(values)) if values.size else 0.0)
    downbeat_offset = int(np.argmax(downbeat_scores))
    downbeat_phase = (beat_phase + downbeat_offset * best_period) % (best_period * 4)
    anchor = downbeat_phase / frame_rate
    phase_ratio = beat_strength / (float(np.mean(phase_scores)) + 1e-12)
    downbeat_ratio = (max(downbeat_scores) + 1e-12) / (float(np.mean(downbeat_scores)) + 1e-12)
    confidence = max(0.0, min(1.0, max(0.0, best_score) * 0.48 + min(0.30, (phase_ratio - 1.0) * 0.12) + min(0.22, (downbeat_ratio - 1.0) * 0.10)))
    result = {
        "bpm": best_bpm,
        "anchor": max(0.0, float(anchor)),
        "confidence": confidence,
        "source": "audio-autocorrelation-downbeat",
        "beat_seconds": 60.0 / best_bpm,
    }
    if confidence < 0.35:
        refined = _refine_audio_beat_grid(wav, sr, bpm_hint=bpm_hint, max_seconds=min(120.0, max_seconds))
        if refined is not None and refined["confidence"] > confidence:
            return refined
    return result


def snap_audio_grid(pos, bpm, grid_anchor, label="", trim_label="Trim", audio_cache=None):
    if not bpm or grid_anchor is None or bpm <= 0:
        return pos
    beat = 60.0 / float(bpm)
    bar = beat * 4.0
    phrase = bar * 4.0
    anchor = float(grid_anchor)
    nearest_phrase = anchor + round((pos - anchor) / phrase) * phrase
    snapped = nearest_phrase if abs(nearest_phrase - pos) <= bar * 1.5 else anchor + round((pos - anchor) / bar) * bar
    if audio_cache is not None and label.lower() in ("drop", "chorus") and label != trim_label:
        wav, sr = audio_cache
        mono = wav.mean(dim=0)
        candidates = [snapped + offset * bar for offset in range(-3, 4)]
        best = snapped
        best_jump = -1e30
        for candidate in candidates:
            if candidate < bar or (candidate + bar) * sr >= mono.numel():
                continue
            left = mono[int((candidate - bar) * sr):int(candidate * sr)]
            right = mono[int(candidate * sr):int((candidate + bar) * sr)]
            if left.numel() == 0 or right.numel() == 0:
                continue
            jump = float((right.square().mean() - left.square().mean() * 1.20).item())
            if jump > best_jump:
                best_jump = jump
                best = candidate
        snapped = best
    return max(0.0, float(anchor + round((snapped - anchor) / bar) * bar))


def attach_audio_grid(result, wav, sr, bpm=0.0, grid_anchor=None):
    if grid_anchor is not None and 60.0 <= float(bpm or 0.0) <= 200.0:
        grid = {
            "bpm": float(bpm),
            "anchor": float(grid_anchor),
            "confidence": 1.0,
            "source": "metadata-grid",
            "beat_seconds": 60.0 / float(bpm),
        }
    else:
        grid = infer_audio_beat_grid(wav, sr, bpm_hint=bpm)
    if grid.get("bpm") <= 0 and 60.0 <= float(bpm or 0.0) <= 200.0:
        grid["bpm"] = float(bpm)
    result.grid_bpm = float(grid.get("bpm", 0.0) or 0.0)
    result.grid_anchor = grid.get("anchor")
    result.grid_confidence = float(grid.get("confidence", 0.0) or 0.0)
    result.grid_source = str(grid.get("source", "audio-unavailable"))
    return grid


class _SimpleSeg:
    def __init__(self, start, end, label, energy=0.0, rise=0.0, semantic_hint=None, confidence=None, confidence_source="unknown"):
        self.start = float(start)
        self.end = float(end)
        self.label = label
        self.energy = float(energy)
        self.rise = float(rise)
        self.semantic_hint = semantic_hint
        self.confidence = None if confidence is None else max(0.0, min(1.0, float(confidence)))
        self.confidence_source = confidence_source

class _SimpleResult:
    def __init__(self, segments):
        self.segments = segments

class _ResBlock1D(torch.nn.Module):
    def __init__(self, channels, dilation=1):
        super().__init__()
        self.conv1 = torch.nn.Conv1d(channels, channels, kernel_size=5, padding=2 * dilation, dilation=dilation)
        self.bn1 = torch.nn.BatchNorm1d(channels)
        self.conv2 = torch.nn.Conv1d(channels, channels, kernel_size=5, padding=2 * dilation, dilation=dilation)
        self.bn2 = torch.nn.BatchNorm1d(channels)

    def forward(self, x):
        h = torch.nn.functional.gelu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return torch.nn.functional.gelu(x + h)

class _TurboCueNet(torch.nn.Module):
    def __init__(self, in_features=70, hidden_dim=160, num_classes=9, num_genres=12):
        super().__init__()
        self.stem = torch.nn.Sequential(
            torch.nn.Conv1d(in_features, hidden_dim, kernel_size=7, padding=3),
            torch.nn.BatchNorm1d(hidden_dim),
            torch.nn.GELU(),
        )
        self.blocks = torch.nn.Sequential(
            _ResBlock1D(hidden_dim, dilation=1),
            _ResBlock1D(hidden_dim, dilation=2),
            _ResBlock1D(hidden_dim, dilation=4),
            _ResBlock1D(hidden_dim, dilation=8),
        )
        self.gru = torch.nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
        )
        self.genre_embedding = torch.nn.Embedding(num_genres, hidden_dim)
        torch.nn.init.zeros_(self.genre_embedding.weight)
        self.sec_head = torch.nn.Linear(hidden_dim, num_classes)
        self.bnd_head = torch.nn.Linear(hidden_dim, 1)

    def forward(self, x, genre_id=None):
        h = self.blocks(self.stem(x))
        if genre_id is not None:
            genre_vec = self.genre_embedding(genre_id).view(-1, h.shape[1], 1)
            h = h + genre_vec
        h_seq, _ = self.gru(h.transpose(1, 2))
        return self.sec_head(h_seq).transpose(1, 2), self.bnd_head(h_seq).squeeze(-1)

_TURBO_NET_CACHE = {"loaded": False, "model": None, "classes": None}
_TURBO_ONNX_CACHE = {"session": None, "failed": False, "classes": None, "features": None}


def _turbo_model_path(filename):
    candidates = [
        os.path.join(getattr(sys, "_MEIPASS", ""), filename),
        os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), filename),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), filename),
    ]
    return next((path for path in candidates if path and os.path.isfile(path)), None)


def _get_turbo_onnx_session():
    if _TURBO_ONNX_CACHE["session"] is not None or _TURBO_ONNX_CACHE["failed"]:
        return _TURBO_ONNX_CACHE["session"]
    model_path = _turbo_model_path("turbo_cuenet.onnx")
    if model_path is None or _ort is None:
        _TURBO_ONNX_CACHE["failed"] = True
        return None
    try:
        options = _ort.SessionOptions()
        options.enable_mem_pattern = False
        options.execution_mode = _ort.ExecutionMode.ORT_SEQUENTIAL
        session = _ort.InferenceSession(
            model_path,
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        checkpoint_path = _turbo_model_path("turbo_cuenet.pt")
        classes = ["trim", "intro", "verse", "buildup", "drop", "break", "chorus", "post", "outro"]
        if checkpoint_path:
            try:
                checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                classes = list(checkpoint.get("classes", classes))
            except (OSError, RuntimeError, ValueError):
                pass
        feature_count = int(session.get_inputs()[0].shape[1])
        session.run(
            None,
            {
                "features": np.zeros((1, feature_count, 8), dtype=np.float32),
                "genre": np.zeros((1,), dtype=np.int64),
            },
        )
        _TURBO_ONNX_CACHE["session"] = session
        _TURBO_ONNX_CACHE["classes"] = classes
        _TURBO_ONNX_CACHE["features"] = feature_count
        return session
    except Exception as exc:
        _write_crash_log(f"Turbo ONNX CPU initialization failed; using PyTorch CPU: {exc}")
        _TURBO_ONNX_CACHE["failed"] = True
        return None


def _get_turbo_cuenet(device="cpu"):
    if _TURBO_NET_CACHE["loaded"]:
        return _TURBO_NET_CACHE["model"], _TURBO_NET_CACHE["classes"]
    _TURBO_NET_CACHE["loaded"] = True
    base_dir = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(sys.argv[0])))
    weights_path = os.path.join(base_dir, "turbo_cuenet.pt")
    if not os.path.exists(weights_path):
        weights_path = os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), "turbo_cuenet.pt")
    if not os.path.exists(weights_path):
        return None, None
    try:
        dev = _resolve_turbo_device(device)
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
        classes = ckpt.get("classes", ["trim", "intro", "verse", "buildup", "drop", "break", "chorus", "post", "outro"])
        genre_labels = ckpt.get("genre_families", GENRE_FAMILIES)
        mdl = _TurboCueNet(
            in_features=int(ckpt.get("in_features", 70)),
            hidden_dim=int(ckpt.get("hidden_dim", 160)),
            num_classes=len(classes),
            num_genres=len(genre_labels),
        ).to(dev)
        mdl.load_state_dict(ckpt["state_dict"], strict=False)
        mdl.genre_families = list(genre_labels)
        mdl.eval()
        _TURBO_NET_CACHE["model"] = mdl
        _TURBO_NET_CACHE["classes"] = classes
        return mdl, classes
    except Exception:
        return None, None
def _predict_with_turbo_cuenet(wav, sr, device, genre=""):
    onnx_session = (
        _get_turbo_onnx_session()
        if not IS_DIRECTML and str(device).casefold() not in ("cuda", "mps")
        else None
    )
    dev = torch.device("cpu") if onnx_session is not None else _resolve_turbo_device(device)
    mdl = None
    if onnx_session is not None:
        classes = list(_TURBO_ONNX_CACHE["classes"] or [
            "trim", "intro", "verse", "buildup", "drop", "break", "chorus", "post", "outro",
        ])
    else:
        mdl, classes = _get_turbo_cuenet(dev)
        if mdl is None:
            return None
    with torch.inference_mode():
        spec_dev = dev if str(dev) in ("cuda", "cpu") or str(dev).startswith("cuda") else torch.device("cpu")
        x = wav.mean(dim=0).to(spec_dev)
        duration = x.numel() / float(sr)
        if duration < 15.0:
            return _SimpleResult([_SimpleSeg(0.0, duration, "intro", confidence=0.50, confidence_source="model-low-duration")])

        hop = 1024
        expected_features = int(
            _TURBO_ONNX_CACHE["features"]
            if onnx_session is not None
            else getattr(mdl.stem[0], "in_channels", 70)
        )
        auxiliary_features = 6
        n_mels = max(
            32,
            expected_features - auxiliary_features,
        )
        mel_tf = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr,
            n_fft=4096,
            hop_length=hop,
            n_mels=n_mels,
            f_min=30.0,
            f_max=16000.0,
        ).to(spec_dev)
        raw_mel = torch.log1p(mel_tf(x))
        T = raw_mel.shape[1]
        fps = sr / float(hop)

        raw_rms = torch.sqrt(
            torch.nn.functional.avg_pool1d(x.view(1, 1, -1) ** 2, kernel_size=2048, stride=hop, padding=1024).squeeze()[:T] + 1e-12
        )
        peak_rms = float(raw_rms.max().item())
        active_frames = torch.nonzero(raw_rms > (peak_rms * 0.025), as_tuple=False)
        trim_sec = float(active_frames[0].item() / fps) if active_frames.numel() > 0 else 0.0
        has_trim = trim_sec >= 0.35

        bass = raw_mel[:7, :].mean(dim=0, keepdim=True)
        mid = raw_mel[12:38, :].mean(dim=0, keepdim=True)
        high = raw_mel[44:, :].mean(dim=0, keepdim=True)
        perc = torch.nn.functional.pad(torch.clamp(raw_mel[:, 1:] - raw_mel[:, :-1], min=0.0).mean(dim=0, keepdim=True), (1, 0))
        flux = torch.nn.functional.pad(torch.norm(raw_mel[:, 1:] - raw_mel[:, :-1], dim=0, keepdim=True), (1, 0))
        rms_band = raw_rms.unsqueeze(0)

        def _norm(t):
            return (t - t.mean(dim=-1, keepdim=True)) / (t.std(dim=-1, keepdim=True) + 1e-6)

        feats = torch.cat([
            _norm(raw_mel), _norm(flux), _norm(rms_band),
            _norm(bass), _norm(mid), _norm(high), _norm(perc),
        ], dim=0).unsqueeze(0)

        genre_index = int(normalize_genre(genre))
        if onnx_session is not None:
            try:
                sec_values, bnd_values = onnx_session.run(
                    None,
                    {
                        "features": feats.cpu().numpy().astype(np.float32, copy=False),
                        "genre": np.asarray([genre_index], dtype=np.int64),
                    },
                )
                sec_logits = torch.from_numpy(sec_values)
                bnd_logits = torch.from_numpy(bnd_values)
            except Exception as exc:
                _write_crash_log(f"Turbo ONNX inference failed; retrying PyTorch CPU: {exc}")
                fallback_model, fallback_classes = _get_turbo_cuenet("cpu")
                if fallback_model is None:
                    raise RuntimeError(f"Turbo ONNX and PyTorch fallback failed: {exc}") from exc
                classes = list(fallback_classes)
                genre_id = torch.tensor([genre_index], dtype=torch.long)
                sec_logits, bnd_logits = fallback_model(feats.cpu(), genre_id)
        else:
            try:
                if IS_DIRECTML:
                    sec_logits, bnd_logits = mdl(feats.to(dev))
                else:
                    genre_id = torch.tensor([genre_index], dtype=torch.long, device=dev)
                    sec_logits, bnd_logits = mdl(feats.to(dev), genre_id)
            except Exception:
                mdl = mdl.to("cpu")
                genre_id = torch.tensor([genre_index], dtype=torch.long)
                sec_logits, bnd_logits = mdl(feats.cpu(), genre_id)

        sec_probs = torch.softmax(sec_logits.squeeze(0), dim=0).cpu().numpy()
        bnd_probs = torch.sigmoid(bnd_logits.squeeze(0)).cpu().numpy()

        min_gap = int(round(fps * 8.0))
        first_cut_f = int(round((trim_sec if has_trim else 0.0) * fps)) + min_gap
        cand_peaks = []
        soft_peaks = []
        for idx in range(max(min_gap, first_cut_f), len(bnd_probs) - min_gap):
            win = bnd_probs[max(0, idx - min_gap):min(len(bnd_probs), idx + min_gap)]
            if bnd_probs[idx] >= win.max():
                soft_peaks.append(idx)
                if bnd_probs[idx] >= 0.15:
                    cand_peaks.append(idx)

        peaks = []
        for idx in cand_peaks:
            if bnd_probs[idx] >= 0.35 and (not peaks or (idx - peaks[-1]) >= min_gap):
                peaks.append(idx)

        target_min = 11 if duration >= 150.0 else (8 if duration >= 75.0 else 4)
        if len(peaks) < target_min:
            for idx in sorted(soft_peaks or cand_peaks, key=lambda i: bnd_probs[i], reverse=True):
                if bnd_probs[idx] < 0.025:
                    break
                if all(abs(idx - p) >= min_gap for p in peaks):
                    peaks.append(idx)
                    if len(peaks) >= target_min:
                        break
            peaks.sort()

        if len(peaks) > 11:
            top_idx = sorted(np.argsort(bnd_probs[peaks])[-11:])
            peaks = [peaks[i] for i in top_idx]

        net_to_raw = {
            "trim": "start", "intro": "intro", "verse": "verse",
            "buildup": "bridge", "drop": "inst", "break": "break",
            "chorus": "chorus", "post": "inst", "outro": "outro",
        }
        first_music_t = trim_sec if has_trim else 0.0
        cuts = [first_music_t] + [p / fps for p in peaks] + [duration]
        segments = []
        if has_trim:
            segments.append(_SimpleSeg(0.0, trim_sec, "start", confidence=0.92, confidence_source="model"))

        rms_cpu = raw_rms.cpu().numpy()
        mid_cpu = mid.squeeze(0).cpu().numpy()
        bass_cpu = bass.squeeze(0).cpu().numpy()
        body_energy = []
        for i in range(1, max(1, len(cuts) - 2)):
            f0, f1 = int(cuts[i] * fps), max(int(cuts[i] * fps) + 1, int(cuts[i + 1] * fps))
            body_energy.append(float(rms_cpu[f0:f1].mean() * 0.5 + mid_cpu[f0:f1].mean() * 0.3 + bass_cpu[f0:f1].mean() * 0.2))
        med_body = float(np.median(body_energy)) if body_energy else 0.0

        verse_idx = classes.index("verse") if "verse" in classes else 2
        chorus_idx = classes.index("chorus") if "chorus" in classes else 6
        high_cpu = high.squeeze(0).cpu().numpy()
        global_mel = raw_mel.mean(dim=1).to("cpu")
        segment_embeddings = []
        segment_mid_scores = []
        for i in range(len(cuts) - 1):
            s_t, e_t = cuts[i], cuts[i + 1]
            f0, f1 = int(s_t * fps), max(int(s_t * fps) + 1, int(e_t * fps))
            embedding = (raw_mel[:, f0:f1].mean(dim=1).to("cpu") - global_mel)
            embedding = torch.nn.functional.normalize(embedding, dim=0).numpy()
            segment_embeddings.append(embedding)
            bass_energy = float(bass_cpu[f0:f1].mean())
            mid_energy = float(mid_cpu[f0:f1].mean())
            high_energy = float(high_cpu[f0:f1].mean())
            segment_mid_scores.append(mid_energy / (bass_energy + mid_energy + high_energy + 1e-6))
        median_mid_score = float(np.median(segment_mid_scores[1:])) if len(segment_mid_scores) > 1 else (segment_mid_scores[0] if segment_mid_scores else 0.0)

        for i in range(len(cuts) - 1):
            s_t, e_t = cuts[i], cuts[i + 1]
            f0, f1 = int(s_t * fps), max(int(s_t * fps) + 1, int(e_t * fps))
            avg_probs = sec_probs[:, f0:f1].mean(axis=1).copy()
            avg_probs[0] = 0.0
            segment_energy = float(rms_cpu[f0:f1].mean() * 0.5 + mid_cpu[f0:f1].mean() * 0.3 + bass_cpu[f0:f1].mean() * 0.2)
            mid_frame = f0 + max(1, (f1 - f0) // 2)
            early_energy = float(mid_cpu[f0:mid_frame].mean())
            late_energy = float(mid_cpu[mid_frame:f1].mean())
            segment_rise = late_energy - early_energy

            if 0 < i < len(cuts) - 2 and med_body > 0:
                seg_e = segment_energy
                if seg_e >= med_body * 1.03:
                    avg_probs[chorus_idx] *= 1.35
                elif seg_e <= med_body * 0.97:
                    avg_probs[verse_idx] *= 1.35

            cls_name = classes[int(np.argmax(avg_probs))]
            raw_lbl = net_to_raw.get(cls_name, "verse")
            repeat_similarity = 0.0
            if i > 1:
                repeat_similarity = max(
                    float(np.dot(segment_embeddings[i], segment_embeddings[j]))
                    for j in range(1, i)
                )
            semantic_hint = None
            current_mid_score = segment_mid_scores[i]
            if i > 1 and repeat_similarity >= 0.94 and raw_lbl == "inst":
                semantic_hint = "chorus" if current_mid_score >= median_mid_score * 0.98 else "groove"
            elif raw_lbl == "inst" and median_mid_score > 0 and current_mid_score < median_mid_score * 0.82:
                semantic_hint = "groove"
            class_probability = float(avg_probs[int(np.argmax(avg_probs))] / (avg_probs.sum() + 1e-9))
            boundary_frame = min(len(bnd_probs) - 1, max(0, int(round(s_t * fps))))
            boundary_probability = 1.0 if i == 0 else float(bnd_probs[boundary_frame])
            combined_confidence = 0.65 * class_probability + 0.35 * min(1.0, boundary_probability * 2.0)
            if semantic_hint is not None:
                combined_confidence = min(combined_confidence, 0.72)
            if i == 0:
                segments.append(_SimpleSeg(s_t, e_t, "intro", segment_energy, segment_rise, semantic_hint, combined_confidence, "model"))
            else:
                segments.append(_SimpleSeg(s_t, e_t, raw_lbl, segment_energy, segment_rise, semantic_hint, combined_confidence, "model"))
        return _SimpleResult(segments)
def turbo_analyze_track(filepath, device="cpu", bpm=0.0, grid_anchor=None, genre=""):
    wav, sr = torchaudio.load(filepath)
    if grid_anchor is None or not (60.0 <= float(bpm or 0.0) <= 200.0):
        audio_grid = infer_audio_beat_grid(wav, sr, bpm_hint=bpm)
    else:
        audio_grid = {
            "bpm": float(bpm),
            "anchor": float(grid_anchor),
            "confidence": 1.0,
            "source": "metadata-grid",
            "beat_seconds": 60.0 / float(bpm),
        }
    effective_bpm = float(audio_grid.get("bpm") or 0.0)
    effective_anchor = audio_grid.get("anchor")

    net_res = _predict_with_turbo_cuenet(wav, sr, device, genre)
    if net_res is not None:
        net_res.grid_bpm = effective_bpm
        net_res.grid_anchor = effective_anchor
        net_res.grid_confidence = float(audio_grid.get("confidence", 0.0))
        net_res.grid_source = str(audio_grid.get("source", "audio-unavailable"))
        return net_res, (wav, sr)

    dev = torch.device("cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    with torch.inference_mode():
        mono = wav.mean(dim=0).to(dev)
        duration = mono.numel() / float(sr)
        if duration < 15.0:
            result = _SimpleResult([_SimpleSeg(0.0, duration, "intro", confidence=0.50, confidence_source="spectral-low-duration")])
            result.grid_bpm = effective_bpm
            result.grid_anchor = effective_anchor
            result.grid_confidence = float(audio_grid.get("confidence", 0.0))
            result.grid_source = str(audio_grid.get("source", "audio-unavailable"))
            return result, (wav, sr)

        hop = 1024
        mel_tf = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr, n_fft=4096, hop_length=hop, n_mels=64, f_min=30.0, f_max=16000.0
        ).to(dev)
        mel = torch.log1p(mel_tf(mono))
        fps = sr / float(hop)

        bass_env = mel[:7, :].mean(dim=0)
        mid_env = mel[12:38, :].mean(dim=0)
        high_env = mel[44:, :].mean(dim=0)
        full_env = mel.mean(dim=0)
        onset_env = torch.clamp(mel[:, 1:] - mel[:, :-1], min=0.0).mean(dim=0)
        onset_env = torch.nn.functional.pad(onset_env, (1, 0))

        frame_rms = torch.sqrt(
            torch.nn.functional.avg_pool1d(
                (mono ** 2).view(1, 1, -1), kernel_size=4096, stride=hop, padding=2048
            ).squeeze() + 1e-12
        )
        peak_rms = float(frame_rms.max().item())
        active_frames = torch.nonzero(frame_rms > (peak_rms * 0.02), as_tuple=False)
        trim_sec = float(active_frames[0].item() / fps) if active_frames.numel() > 0 else 0.0

        eff_bpm = effective_bpm if 60.0 <= effective_bpm <= 200.0 else 128.0
        bar_sec = (60.0 / eff_bpm) * 4.0
        phrase_sec = bar_sec * 4.0
        anchor = float(effective_anchor) if effective_anchor is not None else (trim_sec if trim_sec >= 1.0 else 0.0)
        while anchor > bar_sec:
            anchor -= bar_sec

        win_frames = max(8, int(round(fps * (bar_sec * 8.0))))
        mel_norm = torch.nn.functional.normalize(mel, dim=0)
        csum = torch.nn.functional.pad(torch.cumsum(mel_norm, dim=1), (1, 0))
        T = mel_norm.shape[1]

        idx_t = torch.arange(win_frames, T - win_frames, device=dev)
        if idx_t.numel() > 0:
            past_mean = torch.nn.functional.normalize(csum[:, idx_t] - csum[:, idx_t - win_frames], dim=0)
            fut_mean = torch.nn.functional.normalize(csum[:, idx_t + win_frames] - csum[:, idx_t], dim=0)
            struct_nov = 1.0 - (past_mean * fut_mean).sum(dim=0)
            nov_full = torch.nn.functional.pad(struct_nov, (win_frames, win_frames))
        else:
            nov_full = torch.zeros(T, device=dev)

        k = max(3, int(round(fps * bar_sec)) | 1)
        pad = k // 2
        bass_smooth = torch.nn.functional.avg_pool1d(bass_env.view(1, 1, -1), k, 1, pad).squeeze()
        mid_smooth = torch.nn.functional.avg_pool1d(mid_env.view(1, 1, -1), k, 1, pad).squeeze()
        high_smooth = torch.nn.functional.avg_pool1d(high_env.view(1, 1, -1), k, 1, pad).squeeze()
        full_smooth = torch.nn.functional.avg_pool1d(full_env.view(1, 1, -1), k, 1, pad).squeeze()
        onset_smooth = torch.nn.functional.avg_pool1d(onset_env.view(1, 1, -1), k, 1, pad).squeeze()

        has_trim = trim_sec >= 1.0
        first_music_t = trim_sec if has_trim else 0.0
        min_gap_sec = max(10.0, phrase_sec * 1.5)

        cand_times = []
        t_cur = anchor + phrase_sec
        while t_cur < duration - (phrase_sec * 1.5):
            if t_cur >= first_music_t + min_gap_sec:
                cand_times.append(t_cur)
            t_cur += phrase_sec

        nov_cpu = nov_full[:T].cpu().numpy()
        bass_cpu = bass_smooth.cpu().numpy()
        mid_cpu = mid_smooth.cpu().numpy()
        high_cpu = high_smooth.cpu().numpy()
        full_cpu = full_smooth.cpu().numpy()
        onset_cpu = onset_smooth.cpu().numpy()

        bar_f = max(2, int(round(fps * bar_sec)))
        scored_cands = []
        for ct in cand_times:
            f_idx = min(T - 1, max(0, int(round(ct * fps))))
            lo = max(0, f_idx - bar_f // 2)
            hi = min(T, f_idx + bar_f // 2 + 1)
            local_nov = float(nov_cpu[lo:hi].max())
            b_pre = float(bass_cpu[max(0, f_idx - bar_f):f_idx].mean()) if f_idx > 0 else 0.0
            b_post = float(bass_cpu[f_idx:min(T, f_idx + bar_f * 2)].mean())
            bass_step = max(0.0, b_post - b_pre) * 2.8 + max(0.0, b_pre - b_post) * 1.6
            scored_cands.append((ct, local_nov + bass_step))

        min_sep = bar_sec * 6.0
        scored_cands.sort(key=lambda x: x[1], reverse=True)
        chosen_cuts = []
        for ct, _ in scored_cands:
            if all(abs(ct - existing) >= min_sep for existing in chosen_cuts):
                chosen_cuts.append(ct)
                if len(chosen_cuts) >= 11:
                    break
        chosen_cuts.sort()

        cuts = [first_music_t] + chosen_cuts
        if duration - cuts[-1] > phrase_sec * 1.5:
            outro_cand = anchor + round((duration - phrase_sec * 2.0 - anchor) / phrase_sec) * phrase_sec
            if outro_cand > cuts[-1] + min_sep:
                cuts.append(outro_cand)
        cuts.append(duration)

        med_bass = float(np.median(bass_cpu))
        med_mid = float(np.median(mid_cpu))
        med_full = float(np.median(full_cpu))
        med_onset = float(np.median(onset_cpu))
        segments = []
        if has_trim:
            segments.append(_SimpleSeg(0.0, trim_sec, "start", confidence=0.60, confidence_source="spectral-strength"))
        candidate_scores = {float(cut): float(score) for cut, score in scored_cands}
        score_min = min(candidate_scores.values(), default=0.0)
        score_max = max(candidate_scores.values(), default=1.0)

        num_sec = len(cuts) - 1
        for i in range(num_sec):
            s_t, e_t = cuts[i], cuts[i + 1]
            f0, f1 = int(s_t * fps), max(int(s_t * fps) + 1, int(e_t * fps))
            seg_bass = float(bass_cpu[f0:f1].mean())
            seg_mid = float(mid_cpu[f0:f1].mean())
            seg_full = float(full_cpu[f0:f1].mean())
            seg_onset = float(onset_cpu[f0:f1].mean())
            mid_pt = f0 + max(1, (f1 - f0) // 2)
            riser = float(
                (high_cpu[mid_pt:f1].mean() + onset_cpu[mid_pt:f1].mean())
                - (high_cpu[f0:mid_pt].mean() + onset_cpu[f0:mid_pt].mean())
            )
            prev_lbl = segments[-1].label if segments else ""

            if i == 0:
                lbl = "intro"
            elif i == num_sec - 1 and e_t >= duration - 1.0:
                lbl = "outro"
            elif seg_bass < med_bass * 0.95 and (riser > 0.05 or seg_onset > med_onset * 1.06):
                lbl = "bridge"
            elif seg_bass < med_bass * 0.88:
                lbl = "break"
            elif prev_lbl in ("bridge", "break", "intro") and seg_bass >= med_bass * 1.00 and seg_onset >= med_onset * 0.98:
                lbl = "inst"
            elif seg_mid >= med_mid * 1.02 and seg_full >= med_full * 1.00:
                lbl = "chorus"
            else:
                lbl = "verse"
            segment_energy = seg_full * 0.5 + seg_mid * 0.3 + seg_bass * 0.2
            cut_score = candidate_scores.get(float(s_t))
            if cut_score is None:
                segment_confidence = 0.55
            elif score_max > score_min:
                segment_confidence = 0.50 + 0.25 * ((cut_score - score_min) / (score_max - score_min))
            else:
                segment_confidence = 0.58
            segments.append(_SimpleSeg(s_t, e_t, lbl, segment_energy, riser, confidence=segment_confidence, confidence_source="spectral-strength"))

        result = _SimpleResult(segments)
        result.grid_bpm = effective_bpm
        result.grid_anchor = effective_anchor
        result.grid_confidence = float(audio_grid.get("confidence", 0.0))
        result.grid_source = str(audio_grid.get("source", "audio-unavailable"))
        return result, (wav, sr)
def _hex_to_vdj_argb(hc):
    hc = hc.lstrip("#")
    r, g, b = int(hc[0:2], 16), int(hc[2:4], 16), int(hc[4:6], 16)
    return 0xFF000000 | (r << 16) | (g << 8) | b

def inject_xml(xml_text, raw_fp, pois, grid_anchor=None):
    esc = raw_fp.replace("&", "&amp;").replace('"', "&quot;").replace("'", "&apos;")
    pat = re.compile(rf'(<Song\b[^>]*\bFilePath="{re.escape(esc)}"[^>]*>)(.*?)(</Song>)', re.DOTALL)
    def repl(m):
        body = re.sub(r'\s*<Poi\b[^>]*\bType="cue"[^>]*/>\s*', "\n  ", m.group(2))
        if grid_anchor is not None:
            body = re.sub(r'\s*<Poi\b[^>]*\bType="beatgrid"[^>]*/>\s*', "\n  ", body)
            phase = f"{float(grid_anchor):.4f}"
            scan_match = re.search(r'<Scan\b[^>]*/?>', body)
            if scan_match:
                scan_tag = scan_match.group(0)
                if re.search(r'\bPhase="[^"]*"', scan_tag):
                    updated_scan = re.sub(r'\bPhase="[^"]*"', f'Phase="{phase}"', scan_tag, count=1)
                else:
                    updated_scan = re.sub(r'(\s*/?>)$', f' Phase="{phase}"\\1', scan_tag, count=1)
                body = body[:scan_match.start()] + updated_scan + body[scan_match.end():]
        poi_lines = [
            f'  <Poi Name="{xml_escape(str(n), {chr(34): "&quot;", chr(39): "&apos;"})}" Pos="{p:.4f}" Num="{i}" Color="{_hex_to_vdj_argb(c)}" Type="cue" />'
            for i, (p, n, c) in enumerate(pois, 1)
        ]
        if grid_anchor is not None:
            poi_lines.append(f'  <Poi Pos="{float(grid_anchor):.4f}" Type="beatgrid" />')
        lines = "\n".join(poi_lines)
        return f"{m.group(1)}{body.rstrip()}\n{lines}\n {m.group(3)}"
    return pat.subn(repl, xml_text, count=1)

def estimate_scan_stats(total_tracks, profile):
    if profile == "turbo":
        sec_per_track = 0.8 if (COMPUTE_DEVICE in ("cuda", "mps") or IS_DIRECTML) else 2.5
    elif COMPUTE_DEVICE == "cuda":
        sec_per_track = 24.0 if profile == "fast" else 28.0
    elif COMPUTE_DEVICE == "mps":
        sec_per_track = 22.0 if profile == "fast" else 26.0
    elif IS_DIRECTML:
        sec_per_track = 18.0 if profile == "fast" else 24.0
    else:
        cores = os.cpu_count() or 4
        sec_per_track = max(25.0, 120.0 / max(1, cores // 2))
    total_sec = int(round(total_tracks * sec_per_track))
    hrs, rem = divmod(total_sec, 3600)
    mins, secs = divmod(rem, 60)
    eta_str = f"{hrs}h {mins}m" if hrs > 0 else (f"{mins}m {secs}s" if mins > 0 else f"{secs}s")
    return sec_per_track, eta_str

PAD_SLOT_COLORS = [
    "#FFFFFF", "#00FF66", "#3399FF", "#FF3366",
    "#00C896", "#FFAA00", "#FF3300", "#AA55FF",
    "#FF00AA", "#FF88CC", "#00FFFF", "#8B5CF6",
]

CUE_PLACEMENT_TEMPLATES = {
    "None": {"allowed": None, "min_spacing": 0.0, "max_cues": 12, "max_per": {}},
    "Open Format": {
        "allowed": None, "min_spacing": 1.5, "max_cues": 12,
        "max_per": {"trim": 1, "intro": 1, "outro": 1},
    },
    "House / Techno": {
        "allowed": {"trim", "intro", "groove", "buildup", "drop", "break", "breakdown", "chorus", "outro"},
        "min_spacing": 4.0, "max_cues": 12,
        "max_per": {"trim": 1, "intro": 1, "groove": 3, "buildup": 2, "break": 2, "breakdown": 2, "outro": 1},
    },
    "Hip-Hop": {
        "allowed": {"trim", "intro", "verse", "break", "chorus", "post", "outro"},
        "min_spacing": 2.0, "max_cues": 12,
        "max_per": {"trim": 1, "intro": 1, "verse": 3, "chorus": 4, "post": 2, "outro": 1},
    },
    "Worship": {
        "allowed": {"trim", "intro", "verse", "buildup", "break", "chorus", "outro"},
        "min_spacing": 3.0, "max_cues": 12,
        "max_per": {"trim": 1, "intro": 1, "verse": 4, "buildup": 2, "chorus": 4, "outro": 1},
    },
    "Radio": {
        "allowed": {"trim", "intro", "verse", "chorus", "post", "outro"},
        "min_spacing": 4.0, "max_cues": 8,
        "max_per": {"trim": 1, "intro": 1, "verse": 2, "chorus": 2, "post": 1, "outro": 1},
    },
    "Wedding": {
        "allowed": {"trim", "intro", "verse", "chorus", "outro"},
        "min_spacing": 6.0, "max_cues": 8,
        "max_per": {"trim": 1, "intro": 1, "verse": 2, "chorus": 3, "outro": 1},
    },
}

WORKFLOW_PRESETS = {
    "Turbo Review": {
        "confidence": "turbo", "max_minutes": 10, "color_mode": "section", "cue_template": "Open Format",
        "vdj": True, "serato": True, "rekordbox": False, "stems": False, "mp3_stems": False,
        "review": True, "overlay": False, "sync": False, "auto_turbo": False, "overwrite": False,
    },
    "High Accuracy Review": {
        "confidence": "strict", "max_minutes": 10, "color_mode": "section", "cue_template": "Open Format",
        "vdj": True, "serato": True, "rekordbox": False, "stems": False, "mp3_stems": False,
        "review": True, "overlay": False, "sync": False, "auto_turbo": False, "overwrite": False,
    },
    "Stems Only": {
        "confidence": "turbo", "max_minutes": 15, "color_mode": "section", "cue_template": "None",
        "vdj": False, "serato": False, "rekordbox": False, "stems": True, "mp3_stems": True,
        "review": False, "overlay": False, "sync": False, "auto_turbo": False, "overwrite": False,
    },
    "VirtualDJ Live": {
        "confidence": "turbo", "max_minutes": 10, "color_mode": "section", "cue_template": "House / Techno",
        "vdj": True, "serato": False, "rekordbox": False, "stems": False, "mp3_stems": False,
        "review": True, "overlay": True, "sync": True, "auto_turbo": True, "overwrite": False,
        "readability_mode": "DJ Booth",
    },
    "Serato Export": {
        "confidence": "turbo", "max_minutes": 10, "color_mode": "slot", "cue_template": "Open Format",
        "vdj": False, "serato": True, "rekordbox": False, "stems": False, "mp3_stems": False,
        "review": True, "overlay": False, "sync": False, "auto_turbo": False, "overwrite": False,
    },
}

GENRE_FAMILIES = [
    "Other", "Electronic / Dance", "Hip-Hop / Rap", "Pop",
    "R&B / Soul / Funk", "Rock / Metal", "Latin",
    "Reggae / Dancehall / Afro", "Country / Folk", "Gospel / Worship",
    "Jazz / Blues", "Classical / Cinematic",
]

GENRE_ALIASES = {
    "house": 1, "techno": 1, "trance": 1, "edm": 1, "dance": 1, "electro": 1,
    "drum and bass": 1, "dnb": 1, "dubstep": 1, "breakbeat": 1, "hardstyle": 1,
    "hip-hop": 2, "hip hop": 2, "rap": 2, "trap": 2, "grime": 2,
    "pop": 3, "dance-pop": 3, "k-pop": 3, "eurodance": 3,
    "r&b": 4, "rnb": 4, "soul": 4, "funk": 4, "disco": 4, "motown": 4,
    "rock": 5, "metal": 5, "alternative": 5, "punk": 5, "indie": 5,
    "latin": 6, "reggaeton": 6, "salsa": 6, "bachata": 6, "merengue": 6,
    "cumbia": 6, "soca": 6,
    "reggae": 7, "dancehall": 7, "afro": 7, "afrobeats": 7, "amapiano": 7,
    "country": 8, "folk": 8, "americana": 8,
    "gospel": 9, "worship": 9, "christian": 9, "praise": 9,
    "jazz": 10, "blues": 10, "swing": 10,
    "classical": 11, "cinematic": 11, "orchestral": 11, "soundtrack": 11,
}


CAMELOT_NUMBERS = {
    "ab minor": "1A", "g# minor": "1A", "eb major": "1B", "d# major": "1B",
    "eb minor": "2A", "d# minor": "2A", "bb major": "2B", "a# major": "2B",
    "bb minor": "3A", "a# minor": "3A", "f major": "3B",
    "f minor": "4A", "c major": "4B",
    "c minor": "5A", "g major": "5B",
    "g minor": "6A", "d major": "6B",
    "d minor": "7A", "a major": "7B",
    "a minor": "8A", "e major": "8B",
    "e minor": "9A", "b major": "9B",
    "b minor": "10A", "f# major": "10B", "gb major": "10B",
    "f# minor": "11A", "gb minor": "11A", "db major": "11B", "c# major": "11B",
    "c# minor": "12A", "db minor": "12A", "ab major": "12B", "g# major": "12B",
}


def normalize_camelot_key(value):
    text = str(value or "").strip().casefold().replace("♯", "#").replace("♭", "b")
    text = re.sub(r"\s+(major|maj)$", " major", text)
    text = re.sub(r"\s+(minor|min|m)$", " minor", text)
    aliases = {
        "am": "a minor", "amin": "a minor", "cmin": "c minor", "cm": "c minor",
        "dm": "d minor", "em": "e minor", "fm": "f minor", "gm": "g minor",
        "bm": "b minor", "f#m": "f# minor", "gbm": "gb minor", "g#m": "g# minor",
        "abm": "ab minor", "bbm": "bb minor", "dbm": "db minor", "ebm": "eb minor",
    }
    text = aliases.get(text, text)
    match = re.fullmatch(r"(\d{1,2})\s*([ab])", text)
    if match:
        number = int(match.group(1))
        if 1 <= number <= 12:
            return f"{number}{match.group(2).upper()}"
    return CAMELOT_NUMBERS.get(text, "")


def key_compatibility(key_a, key_b):
    a, b = normalize_camelot_key(key_a), normalize_camelot_key(key_b)
    if not a or not b:
        return 0.5, "Key unavailable"
    na, la = int(a[:-1]), a[-1]
    nb, lb = int(b[:-1]), b[-1]
    distance = min((na - nb) % 12, (nb - na) % 12)
    if (na, la) == (nb, lb):
        return 1.0, "Perfect match"
    if la != lb and na == nb:
        return 0.92, "Relative major/minor"
    if distance == 1 and la == lb:
        return 0.86, "Adjacent energy match"
    if distance == 2 and la == lb:
        return 0.68, "Energy lift option"
    if distance == 1 and la != lb:
        return 0.60, "Diagonal transition"
    return 0.35, "Pitch adjustment advised"


def transition_cue_candidates(track, outgoing):
    cues = sorted(track.get("cues", []), key=lambda cue: float(cue[0]))
    if outgoing:
        labels = ("outro", "breakdown", "break", "chorus", "post", "verse")
    else:
        labels = ("intro", "drop", "verse", "chorus", "buildup", "groove")
    matches = [cue for label in labels for cue in cues if str(cue[1]).strip().casefold() == label]
    seen = set()
    result = []
    for cue in matches:
        marker = (round(float(cue[0]), 3), str(cue[1]))
        if marker not in seen:
            result.append(cue)
            seen.add(marker)
        if len(result) >= 3:
            break
    return result or cues[:3]


def assess_cue_health(cues, cue_slots=None, confidences=None, bpm=0.0, grid_anchor=None, cue_styles=None):
    ordered = sorted([tuple(cue) for cue in cues], key=lambda cue: float(cue[0]))
    slots = list(cue_slots or [])
    confidence_values = list(confidences or [])
    styles = cue_styles or DEFAULT_CUE_STYLES
    labels = {str(values[0]).strip().casefold() for values in styles.values()}
    trim_labels = {str(styles.get("trim", ["Trim"])[0]).strip().casefold()}
    outro_labels = {str(styles.get("outro", ["Outro"])[0]).strip().casefold()}
    findings = []
    present_labels = [str(cue[1]).strip().casefold() for cue in ordered]
    if ordered and not trim_labels.intersection(present_labels):
        findings.append({"severity": "WARN", "code": "missing_trim", "message": "Trim cue is missing"})
    if ordered and not outro_labels.intersection(present_labels):
        findings.append({"severity": "WARN", "code": "missing_outro", "message": "Outro cue is missing"})
    for index in range(1, len(ordered)):
        gap = float(ordered[index][0]) - float(ordered[index - 1][0])
        if gap < 0.025:
            findings.append({"severity": "ERROR", "code": "cue_overlap", "message": f"Cues {index} and {index + 1} overlap by {gap * 1000:.0f} ms"})
        elif gap < 1.0:
            findings.append({"severity": "WARN", "code": "cue_too_close", "message": f"Cues {index} and {index + 1} are only {gap:.2f}s apart"})
    invalid_slots = [slot for slot in slots if not isinstance(slot, int) or not 1 <= slot <= 12]
    if invalid_slots:
        findings.append({"severity": "ERROR", "code": "bad_slot", "message": f"Out-of-range or invalid cue slot(s): {invalid_slots}"})
    numeric_slots = [int(slot) for slot in slots if isinstance(slot, int) or (isinstance(slot, str) and slot.isdigit())]
    duplicate_slots = sorted({slot for slot in numeric_slots if numeric_slots.count(slot) > 1})
    if duplicate_slots:
        findings.append({"severity": "ERROR", "code": "duplicate_slot", "message": f"Duplicate cue slot(s): {duplicate_slots}"})
    from collections import Counter
    label_counts = Counter(present_labels)
    repeated = sorted({str(name) for name, count in label_counts.items() if count > 1 and name in labels and name not in trim_labels})
    if repeated:
        findings.append({"severity": "WARN", "code": "duplicate_label", "message": "Repeated section labels: " + ", ".join(repeated)})
    if float(bpm or 0.0) > 0 and grid_anchor is not None:
        beat = 60.0 / float(bpm)
        off_grid = []
        for cue in ordered:
            if str(cue[1]).strip().casefold() in trim_labels:
                continue
            beats_from_anchor = (float(cue[0]) - float(grid_anchor)) / beat
            distance = abs(beats_from_anchor - round(beats_from_anchor)) * beat
            if distance > 0.08:
                off_grid.append((str(cue[1]), distance))
        if off_grid:
            worst_name, worst_distance = max(off_grid, key=lambda item: item[1])
            findings.append({"severity": "WARN", "code": "off_grid", "message": f"{len(off_grid)} cue(s) off-beat; worst is {worst_name} by {worst_distance:.2f}s"})
    valid_confidence = [float(value) for value in confidence_values if value is not None]
    low_count = sum(value < 0.65 for value in valid_confidence)
    if low_count:
        findings.append({"severity": "WARN", "code": "low_confidence", "message": f"{low_count} cue(s) below 65% confidence"})
    status = "ERROR" if any(item["severity"] == "ERROR" for item in findings) else ("WARN" if findings else "PASS")
    return {"status": status, "findings": findings}


def analyze_transition(track_a, track_b):
    bpm_a = float(track_a.get("bpm", 0.0) or 0.0)
    bpm_b = float(track_b.get("bpm", 0.0) or 0.0)
    if bpm_a > 0 and bpm_b > 0:
        bpm_ratio = bpm_b / bpm_a
        doubled = 2.0 if abs(bpm_ratio - 2.0) < abs(bpm_ratio - 1.0) else 1.0
        normalized_b = bpm_b / doubled
        difference = abs(normalized_b - bpm_a) / bpm_a
        bpm_score = max(0.0, min(1.0, 1.0 - difference * 12.0))
        tempo_note = f"{bpm_a:.1f} → {bpm_b:.1f} BPM ({difference * 100:.1f}% pitch)"
        if doubled == 2.0:
            tempo_note += " · 2× relation"
    else:
        bpm_score, tempo_note = 0.4, "BPM unavailable"
    key_score, key_note = key_compatibility(track_a.get("key", ""), track_b.get("key", ""))
    outgoing = transition_cue_candidates(track_a, True)
    incoming = transition_cue_candidates(track_b, False)
    cue_score = 0.85 if outgoing and incoming else 0.45
    phrase_alignment = 0.5
    if bpm_a > 0 and track_a.get("grid_anchor") is not None and track_b.get("grid_anchor") is not None and outgoing and incoming:
        beat = 60.0 / bpm_a
        anchor_a = float(track_a["grid_anchor"])
        anchor_b = float(track_b["grid_anchor"])
        phase_a = (float(outgoing[0][0]) - anchor_a) / beat
        phase_b = (float(incoming[0][0]) - anchor_b) / beat
        beat_distance = min(abs((phase_a - phase_b) % 4.0), abs((phase_b - phase_a) % 4.0))
        phrase_alignment = max(0.0, 1.0 - beat_distance / 2.0)
    score = 100.0 * (0.42 * bpm_score + 0.28 * key_score + 0.20 * cue_score + 0.10 * phrase_alignment)
    recommendations = []
    for out_cue in outgoing[:2]:
        for in_cue in incoming[:2]:
            recommendations.append({
                "out_time": float(out_cue[0]), "out_label": str(out_cue[1]),
                "in_time": float(in_cue[0]), "in_label": str(in_cue[1]),
                "score": min(100.0, score + (3.0 if in_cue[1].casefold() == "intro" else 0.0)),
            })
    recommendations.sort(key=lambda item: item["score"], reverse=True)
    return {
        "score": score, "tempo_note": tempo_note, "key_note": key_note,
        "bpm_score": bpm_score, "key_score": key_score, "phrase_score": phrase_alignment,
        "recommendations": recommendations[:4],
    }


def normalize_genre(genre):
    text = str(genre or "").strip().casefold()
    for family_index, family in enumerate(GENRE_FAMILIES):
        if text == family.casefold():
            return family_index
    for alias in sorted(GENRE_ALIASES, key=len, reverse=True):
        if alias in text:
            return GENRE_ALIASES[alias]
    return 0


def cue_semantic_key(name, cue_styles):
    normalized = str(name).strip().casefold()
    for key, values in cue_styles.items():
        if isinstance(values, (list, tuple)) and values and str(values[0]).strip().casefold() == normalized:
            return str(key)
    return normalized


def apply_cue_placement_template(cues, template_name, cue_styles):
    template = CUE_PLACEMENT_TEMPLATES.get(template_name, CUE_PLACEMENT_TEMPLATES["None"])
    allowed = template.get("allowed")
    min_spacing = float(template.get("min_spacing", 0.0) or 0.0)
    max_cues = max(1, int(template.get("max_cues", 12) or 12))
    max_per = dict(template.get("max_per", {}))
    ordered = sorted([tuple(cue) for cue in cues], key=lambda cue: float(cue[0]))
    filtered = []
    counts = {}
    for cue in ordered:
        key = cue_semantic_key(cue[1], cue_styles)
        if allowed is not None and key not in allowed:
            continue
        if counts.get(key, 0) >= max_per.get(key, 99):
            continue
        if filtered and key not in ("trim", "outro"):
            if float(cue[0]) - float(filtered[-1][0]) < min_spacing:
                continue
        filtered.append(cue)
        counts[key] = counts.get(key, 0) + 1
    if len(filtered) <= max_cues:
        return filtered
    mandatory = [cue for cue in filtered if cue_semantic_key(cue[1], cue_styles) in ("trim", "intro", "outro")]
    selected = []
    selected_keys = set()
    for cue in mandatory:
        marker = (float(cue[0]), str(cue[1]), len(selected))
        if marker not in selected_keys:
            selected.append(cue)
            selected_keys.add(marker)
    remaining = [cue for cue in filtered if not any(float(cue[0]) == float(item[0]) and str(cue[1]) == str(item[1]) for item in selected)]
    selected.extend(remaining[:max(0, max_cues - len(selected))])
    return sorted(selected, key=lambda cue: float(cue[0]))[:max_cues]


def resolve_cue_colors(cues, cue_styles, color_mode="section"):
    normalized_styles = {
        str(style[0]).strip().casefold(): (str(style[0]).strip(), str(style[1]).upper())
        for style in cue_styles.values()
        if isinstance(style, (list, tuple)) and len(style) == 2
    }
    resolved = []
    for index, cue in enumerate(sorted(cues, key=lambda item: float(item[0]))):
        position, raw_name, raw_color = cue
        name = str(raw_name).strip() or f"Cue {index + 1}"
        if color_mode == "slot":
            color = PAD_SLOT_COLORS[index % len(PAD_SLOT_COLORS)]
        else:
            configured = normalized_styles.get(name.casefold())
            name, color = configured if configured else (name, str(raw_color).upper())
        resolved.append((float(position), name, color))
    return resolved


class RGBColorPicker(tk.Toplevel):
    _SPECTRUM_WIDTH = 300
    _SPECTRUM_HEIGHT = 150

    def __init__(self, parent, initial="#FFFFFF", title="Choose Color"):
        super().__init__(parent)
        self.result = None
        self.title(title)
        self.geometry("420x500")
        self.resizable(False, False)
        self.configure(bg=THEME["body"])
        self.transient(parent)
        self.grab_set()
        _enable_windows_dark_title_bar(self)
        self.after(100, lambda: _enable_windows_dark_title_bar(self))
        _set_app_icon(self)
        self.protocol("WM_DELETE_WINDOW", self._cancel)

        red, green, blue = _hex_to_rgb(initial)
        self.red_var = tk.IntVar(value=red)
        self.green_var = tk.IntVar(value=green)
        self.blue_var = tk.IntVar(value=blue)
        self.hex_var = tk.StringVar(value=f"#{red:02X}{green:02X}{blue:02X}")

        content = ttk.Frame(self, padding=14)
        content.pack(fill="both", expand=True)
        heading = ttk.Frame(content, style="TFrame")
        heading.pack(fill="x", pady=(0, 8))
        ttk.Label(heading, text="RGB Color", style="Page.TLabel").pack(side="left")
        selected_label = str(title).removeprefix("Choose Color for ").strip()
        if selected_label != str(title).strip():
            ttk.Label(heading, text=f"· {selected_label}", style="Section.TLabel").pack(side="left", padx=(8, 0))

        spectrum_card = RoundedCard(content, title="Spectrum", padding=(10, 8))
        spectrum_card.pack(fill="x")
        spectrum_image = Image.new("RGB", (self._SPECTRUM_WIDTH, self._SPECTRUM_HEIGHT))
        pixels = spectrum_image.load()
        for y in range(self._SPECTRUM_HEIGHT):
            saturation = 0.18 + 0.82 * (1.0 - y / max(1, self._SPECTRUM_HEIGHT - 1))
            value = 1.0 - 0.36 * (y / max(1, self._SPECTRUM_HEIGHT - 1))
            for x in range(self._SPECTRUM_WIDTH):
                hue = x / max(1, self._SPECTRUM_WIDTH - 1)
                pixels[x, y] = tuple(int(channel * 255) for channel in colorsys.hsv_to_rgb(hue, saturation, value))
        self._spectrum_image = ImageTk.PhotoImage(spectrum_image)
        self.spectrum_canvas = tk.Canvas(
            spectrum_card.content,
            width=self._SPECTRUM_WIDTH,
            height=self._SPECTRUM_HEIGHT,
            bg=THEME["entry"],
            highlightthickness=1,
            highlightbackground=THEME["border"],
            bd=0,
            cursor="crosshair",
        )
        self.spectrum_canvas.pack(pady=(0, 2))
        self.spectrum_canvas.create_image(0, 0, image=self._spectrum_image, anchor="nw")
        self.spectrum_canvas.bind("<Button-1>", self._pick_spectrum)
        self.spectrum_canvas.bind("<B1-Motion>", self._pick_spectrum)

        preview_row = ttk.Frame(content, style="TFrame")
        preview_row.pack(fill="x", pady=(10, 8))
        self.preview_frame = ctk.CTkFrame(
            preview_row,
            width=92,
            height=46,
            corner_radius=12,
            fg_color=self.hex_var.get(),
            border_width=1,
            border_color="#40516A",
        )
        self.preview_frame.pack(side="left")
        self.preview_frame.pack_propagate(False)
        hex_box = ttk.Entry(preview_row, textvariable=self.hex_var, width=10)
        hex_box.pack(side="left", padx=(10, 0))
        hex_box.bind("<Return>", lambda _event: self._accept())
        ttk.Button(preview_row, text="Apply Hex", command=self._set_from_hex).pack(side="left", padx=(6, 0))

        channels = ttk.Frame(content, style="TFrame")
        channels.pack(fill="x")
        for row, (label, variable, color) in enumerate(
            (("R", self.red_var, "#EF4444"), ("G", self.green_var, "#22C55E"), ("B", self.blue_var, "#2F81F7"))
        ):
            ttk.Label(channels, text=f"{label}:", width=3).grid(row=row, column=0, sticky="w", padx=(0, 6), pady=2)
            ctk.CTkSlider(
                channels,
                from_=0,
                to=255,
                number_of_steps=255,
                variable=variable,
                width=250,
                height=16,
                fg_color=THEME["entry"],
                progress_color=color,
                button_color="#D8E3EE",
                button_hover_color="#FFFFFF",
            ).grid(row=row, column=1, sticky="ew", padx=(0, 8), pady=2)
            readout = tk.StringVar(value=str(variable.get()))
            variable.trace_add("write", lambda *_args, target=readout, source=variable: target.set(str(int(source.get()))))
            ttk.Entry(channels, textvariable=readout, width=4, state="readonly").grid(row=row, column=2, pady=2)
        channels.columnconfigure(1, weight=1)

        palette = ("#FF334F", "#FF8A00", "#FFD60A", "#39E66D", "#00D9C0", "#2F81F7", "#7357FF", "#D946EF")
        swatch_row = ttk.Frame(content, style="TFrame")
        swatch_row.pack(fill="x", pady=(8, 4))
        for color in palette:
            ctk.CTkButton(
                swatch_row,
                text="",
                width=32,
                height=24,
                corner_radius=10,
                border_width=1,
                border_color="#40516A",
                fg_color=color,
                hover_color=_shade_hex(color, -0.12),
                bg_color=THEME["body"],
                command=lambda selected=color: self._set_hex(selected),
            ).pack(side="left", padx=(0, 6))

        actions = ttk.Frame(content, style="TFrame")
        actions.pack(fill="x", pady=(10, 0))
        ttk.Button(actions, text="Apply", command=self._accept, style="Accent.TButton").pack(side="right")
        ttk.Button(actions, text="Cancel", command=self._cancel).pack(side="right", padx=(0, 8))

        for variable in (self.red_var, self.green_var, self.blue_var):
            variable.trace_add("write", lambda *_args: self._sync_from_channels())
        self._sync_from_channels()
        self.bind("<Escape>", lambda _event: self._cancel())
        self.after_idle(lambda: attach_control_tooltips(self))

    def _pick_spectrum(self, event):
        x = max(0, min(self._SPECTRUM_WIDTH - 1, int(event.x)))
        y = max(0, min(self._SPECTRUM_HEIGHT - 1, int(event.y)))
        rgb = tuple(
            int(channel * 255)
            for channel in colorsys.hsv_to_rgb(
                x / max(1, self._SPECTRUM_WIDTH - 1),
                0.18 + 0.82 * (1.0 - y / max(1, self._SPECTRUM_HEIGHT - 1)),
                1.0 - 0.36 * (y / max(1, self._SPECTRUM_HEIGHT - 1)),
            )
        )
        self.red_var.set(rgb[0])
        self.green_var.set(rgb[1])
        self.blue_var.set(rgb[2])

    def _sync_from_channels(self):
        rgb = (
            max(0, min(255, int(self.red_var.get()))),
            max(0, min(255, int(self.green_var.get()))),
            max(0, min(255, int(self.blue_var.get()))),
        )
        color = "#{:02X}{:02X}{:02X}".format(*rgb)
        self.hex_var.set(color)
        if hasattr(self, "preview_frame"):
            self.preview_frame.configure(fg_color=color, border_color="#40516A")

    def _set_from_hex(self):
        value = str(self.hex_var.get()).strip()
        if re.fullmatch(r"#?[0-9A-Fa-f]{6}", value):
            self._set_hex("#" + value.lstrip("#").upper())
            return True
        messagebox.showerror("Invalid Color", "Enter a six-digit RGB hex color, for example #2F81F7.", parent=self)
        return False

    def _set_hex(self, value):
        red, green, blue = _hex_to_rgb(value)
        self.red_var.set(red)
        self.green_var.set(green)
        self.blue_var.set(blue)

    def _accept(self):
        if not re.fullmatch(r"#[0-9A-Fa-f]{6}", str(self.hex_var.get())):
            if not self._set_from_hex():
                return
        self.result = self.hex_var.get().upper()
        self.destroy()

    def _cancel(self):
        self.result = None
        self.destroy()


def choose_rgb_color(parent, initial="#FFFFFF", title="Choose Color"):
    picker = RGBColorPicker(parent, initial=initial, title=title)
    parent.wait_window(picker)
    return picker.result


class CueEditorDialog(tk.Toplevel):
    def __init__(self, parent, cfg, on_saved, initial_key=None):
        super().__init__(parent)
        self.title("Customize Cue Labels & Colors")
        self.geometry("420x500")
        self.configure(bg=THEME["body"])
        _enable_windows_dark_title_bar(self)
        self.after(100, lambda: _enable_windows_dark_title_bar(self))
        _set_app_icon(self)
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()
        self.cfg = cfg
        self.on_saved = on_saved
        self.rows = {}
        self.name_entries = {}

        frm = ttk.Frame(self, padding=16)
        frm.pack(fill="both", expand=True)
        ttk.Label(frm, text="Edit Cue Names & Colors", style="H.TLabel").pack(anchor="w", pady=(0, 8))

        for key, (def_name, _) in DEFAULT_CUE_STYLES.items():
            cur_name, cur_col = self.cfg["cues"].get(key, DEFAULT_CUE_STYLES[key])
            row = ttk.Frame(frm)
            row.pack(fill="x", pady=3)
            ttk.Label(row, text=f"{def_name}:", width=10).pack(side="left")
            name_var = tk.StringVar(value=cur_name)
            name_entry = ttk.Entry(row, textvariable=name_var, width=18)
            name_entry.pack(side="left", padx=(0, 8))
            col_var = tk.StringVar(value=cur_col)
            btn = ctk.CTkButton(
                row,
                text=cur_col,
                width=92,
                height=28,
                corner_radius=11,
                border_width=1,
                border_color="#40516A",
                fg_color=cur_col,
                hover_color=_shade_hex(cur_col, -0.12),
                text_color=SectionBarOverlay._beat_mark_color(cur_col),
                bg_color=_widget_background(row),
                font=("Segoe UI", 9, "bold"),
                command=lambda k=key: self.pick_color(k),
            )
            btn.pack(side="left")
            self.rows[key] = (name_var, col_var, btn)
            self.name_entries[key] = name_entry

        btns = ttk.Frame(frm)
        btns.pack(fill="x", pady=(14, 0))
        ttk.Button(btns, text="Save Cues", command=self.save).pack(side="left", padx=(0, 6))
        ttk.Button(btns, text="Reset Defaults", command=self.reset_defaults).pack(side="left")
        if initial_key in self.name_entries:
            initial_entry = self.name_entries[initial_key]
            self.after_idle(lambda: (initial_entry.focus_set(), initial_entry.select_range(0, "end")))
        self.after_idle(lambda: attach_control_tooltips(self))

    def pick_color(self, key):
        _, col_var, btn = self.rows[key]
        chosen = choose_rgb_color(self, initial=col_var.get(), title=f"Choose Color for {key.capitalize()}")
        if chosen:
            hc = chosen.upper()
            col_var.set(hc)
            btn.configure(
                text=hc,
                fg_color=hc,
                hover_color=_shade_hex(hc, -0.12),
                text_color=SectionBarOverlay._beat_mark_color(hc),
                border_color="#40516A",
            )

    def reset_defaults(self):
        for key, (def_name, def_col) in DEFAULT_CUE_STYLES.items():
            name_var, col_var, btn = self.rows[key]
            name_var.set(def_name)
            col_var.set(def_col)
            btn.configure(
                text=def_col,
                fg_color=def_col,
                hover_color=_shade_hex(def_col, -0.12),
                text_color=SectionBarOverlay._beat_mark_color(def_col),
                border_color="#40516A",
            )

    def save(self):
        for key, (name_var, col_var, _) in self.rows.items():
            def_name, def_col = DEFAULT_CUE_STYLES[key]
            self.cfg["cues"][key] = [name_var.get().strip() or def_name, col_var.get() or def_col]
        if not save_config(self.cfg, immediate=True):
            return
        self.on_saved()
        self.destroy()


def read_vdj_section_track(filepath):
    if not filepath or not os.path.exists(get_db_path(filepath)):
        return None
    try:
        db_path = get_db_path(filepath)
        root = ET.parse(db_path).getroot()
        drive = os.path.splitdrive(db_path)[0]
        target = os.path.normcase(os.path.abspath(filepath))
        for song in root.findall("Song"):
            raw_path = song.get("FilePath", "")
            full_path = (drive + raw_path) if (os.name == "nt" and raw_path.startswith("\\")) else raw_path
            if not raw_path or os.path.normcase(os.path.abspath(full_path)) != target:
                continue
            cue_entries = []
            for cue_order, poi in enumerate((item for item in song.findall("Poi") if item.get("Type") == "cue"), 1):
                try:
                    position = float(poi.get("Pos") or 0.0)
                    slot = int(poi.get("Num") or cue_order)
                    if not 1 <= slot <= 12:
                        slot = cue_order
                    argb = int(poi.get("Color") or 0) & 0xFFFFFF
                    cue_entries.append((position, poi.get("Name") or f"Cue {slot}", f"#{argb:06X}", slot))
                except ValueError:
                    continue
            cue_entries.sort(key=lambda entry: entry[0])
            duration = 0.0
            infos = song.find("Infos")
            if infos is not None and infos.get("SongLength"):
                try:
                    duration = float(infos.get("SongLength"))
                except ValueError:
                    pass
            bpm, grid_anchor = 0.0, None
            scan = song.find("Scan")
            if scan is not None and scan.get("Bpm"):
                try:
                    seconds_per_beat = float(scan.get("Bpm"))
                    if seconds_per_beat > 0:
                        bpm = 60.0 / seconds_per_beat
                except ValueError:
                    pass
                if scan.get("Phase"):
                    try:
                        grid_anchor = float(scan.get("Phase"))
                    except ValueError:
                        pass
            for poi in song.findall("Poi"):
                if poi.get("Type") == "beatgrid" and poi.get("Pos"):
                    try:
                        grid_anchor = float(poi.get("Pos"))
                        break
                    except ValueError:
                        pass
            tags = song.find("Tags")
            genre = tags.get("Genre", "") if tags is not None else ""
            musical_key = (tags.get("Key", "") or tags.get("InitialKey", "")) if tags is not None else ""
            return {
                "filepath": filepath,
                "cues": [(position, name, color) for position, name, color, _slot in cue_entries],
                "existing_cues": [(position, name, color) for position, name, color, _slot in cue_entries],
                "cue_slots": [slot for _position, _name, _color, slot in cue_entries],
                "vdj_source_has_cues": bool(cue_entries),
                "duration": duration,
                "bpm": bpm,
                "grid_anchor": grid_anchor,
                "genre": genre,
                "key": musical_key,
            }
    except (ET.ParseError, OSError, ValueError):
        return None
    return None


class SectionBarOverlay(tk.Toplevel):
    def __init__(self, parent, tracks, on_close, cfg, deck_filter=None, on_track_loaded=None, on_files_dropped=None, on_player_export=None, on_cues_changed=None, player_mode_override=None, cue_editor_role=None, embed_container=None, external_playback_state_provider=None):
        self.embedded = embed_container is not None
        super().__init__(
            parent,
            **({"use": embed_container.winfo_id()} if self.embedded else {}),
        )
        self.deck_filter = deck_filter
        self.cue_editor_role = cue_editor_role
        self.external_playback_state_provider = external_playback_state_provider
        self.on_track_loaded = on_track_loaded
        self.on_files_dropped = on_files_dropped
        self.on_player_export = on_player_export
        self.on_cues_changed = on_cues_changed
        self.player_mode = bool(cfg.get("vdj_player_mode", False)) if player_mode_override is None else bool(player_mode_override)
        self.local_player = None
        self.local_player_ipc = None
        self.local_player_io = None
        self.local_player_lock = threading.RLock()
        self.local_player_ipc_write_lock = threading.Lock()
        self.local_player_ipc_stop = threading.Event()
        self.local_player_playing = False
        self.local_player_volume = max(0.0, min(1.0, float(cfg.get("vdj_player_volume", 0.85))))
        self.local_player_muted = bool(cfg.get("vdj_player_muted", False))
        self.local_player_audio_device = "" if self.player_mode else str(cfg.get("vdj_audio_device", ""))
        self.local_player_path = ""
        self.local_play_start_position = 0.0
        self.local_play_started_at = 0.0
        self.configure(bg=THEME["body"])
        if not self.embedded:
            self.title("AI DJ Cue Player" if self.player_mode else (f"AI DJ Deck {deck_filter} Section Bar" if deck_filter else "AI DJ Section Bar"))
            if self.player_mode:
                self.geometry("1680x320")
                self.minsize(1440, 280)
            else:
                self.geometry("980x280")
                self.minsize(560, 240)
            _enable_windows_dark_title_bar(self)
            self.after(100, lambda: _enable_windows_dark_title_bar(self))
            _set_app_icon(self)
            self.attributes("-topmost", bool(cfg.get("vdj_topmost", True)))
        self.on_close = on_close
        self.cfg = cfg
        self.tracks = list(tracks)
        self.track_cache = {}
        stored_overrides = cfg.get("vdj_cue_overrides", {})
        self.cue_overrides = {
            track_identity(path): list(cues)
            for path, cues in stored_overrides.items()
            if isinstance(stored_overrides, dict) and isinstance(cues, list)
        } if isinstance(stored_overrides, dict) else {}
        stored_slots = cfg.get("vdj_cue_slots", {})
        self.cue_slot_overrides = {
            track_identity(path): [int(slot) for slot in slots]
            for path, slots in stored_slots.items()
            if isinstance(stored_slots, dict) and isinstance(slots, list)
        } if isinstance(stored_slots, dict) else {}
        stored_grid_anchors = cfg.get("vdj_grid_anchor_overrides", {})
        self.grid_anchor_overrides = {
            track_identity(path): float(anchor)
            for path, anchor in stored_grid_anchors.items()
            if isinstance(stored_grid_anchors, dict)
            and isinstance(anchor, (int, float))
        } if isinstance(stored_grid_anchors, dict) else {}
        self.pad_style_syncs = {}
        self.cue_sync_pool = ThreadPoolExecutor(max_workers=1)
        self.current_index = max(0, len(self.tracks) - 1)
        self.vdj_states = []
        self.vdj_sync_stop = threading.Event()
        self.vdj_poll_wake = threading.Event()
        self.vdj_poll_generation = 0
        self.playhead_geometry = {}
        self.last_scroll_refresh_at = 0.0
        self.resizing_lanes = False
        self.drag_cue_index = None
        self.drag_cue_deck = None
        self.drag_preview_position = None
        self.drag_phrase_deck = None
        self.drag_phrase_marker_time = None
        self.drag_phrase_original_anchor = None
        self.phrase_marker_geometry = {}
        self.phrase_drag_redraw_after = None
        self.drag_start_x = 0
        self.drag_start_y = 0
        self.drag_moved = False
        self.selected_cue_deck = None
        self.selected_cue_index = None
        self.pending_cue_edits = {}
        self.cue_edit_originals = {}
        self.audition = None
        self.pending_deck_control = None
        self.click_seek_deck = None
        self.click_seek_geometry = None
        self.seek_preview_position = None
        self.pending_play_states = {}
        self.last_scrub_sent_at = 0.0
        self.scrub_future = None
        self.last_auto_turbo_attempts = {}
        self.transport_pool = ThreadPoolExecutor(max_workers=1)
        self.deck_split_ratio = max(0.2, min(0.8, float(cfg.get("vdj_split_ratio", 0.5))))
        self.title_status = ""
        self.last_title = ""
        self.geometry_save_after = None
        self.overlay_geometry_ready = False
        if not self.embedded:
            self.protocol("WM_DELETE_WINDOW", self.close)
            self.bind("<Configure>", self._schedule_overlay_geometry_save)

        self.track_var = tk.StringVar()
        self.pin_var = tk.BooleanVar(value=bool(cfg.get("vdj_topmost", True)))
        self.vdj_sync_var = tk.BooleanVar(value=bool(cfg.get("vdj_sync_overlay", False)) and not self.player_mode)
        self.deck_count_var = tk.StringVar(value=str(max(1, min(4, int(cfg.get("vdj_deck_count", 2))))))
        self.vdj_layout_var = tk.StringVar(value=cfg.get("vdj_layout", "Stacked"))
        self.vdj_port_var = tk.StringVar(value=str(cfg.get("vdj_port", 80)))
        self.vdj_token_var = tk.StringVar(value=str(cfg.get("vdj_bearer", "")))
        opacity_levels = cfg.get("vdj_opacity_levels", {})
        if not isinstance(opacity_levels, dict):
            opacity_levels = {}
        opacity_key = str(deck_filter if deck_filter is not None else 1)
        self.opacity_var = tk.DoubleVar(value=max(55.0, min(100.0, float(opacity_levels.get(opacity_key, cfg.get("vdj_opacity", 100.0))))))
        self.zoom_deck_var = tk.StringVar(value="1")
        zoom_levels = cfg.get("vdj_zoom_levels", {})
        if not isinstance(zoom_levels, dict):
            zoom_levels = {}
        self.zoom_var = tk.DoubleVar(value=max(1.0, min(8.0, float(zoom_levels.get("1", 1.0)))))
        self.vdj_fps_var = tk.StringVar(value=str(cfg.get("vdj_fps", 60)))
        self.vdj_poll_hz_var = tk.StringVar(value=str(max(30, min(60, int(cfg.get("vdj_poll_hz", 60))))))
        self.set_opacity(self.opacity_var.get(), save=False)

        editor_bar = ttk.Frame(self, padding=(8, 4))
        editor_bar.pack(fill="x", padx=6, pady=(5, 0))
        self.cue_edit_status_var = tk.StringVar(value="Select a cue to edit")
        cue_status_pill, self.cue_edit_status_label = create_pill_label(
            editor_bar,
            textvariable=self.cue_edit_status_var,
            width=420,
        )
        cue_status_pill.pack(side="left")
        self.cue_save_btn = ttk.Button(editor_bar, text="Save", command=self.save_pending_cue_edits, state="disabled")
        self.cue_save_btn.pack(side="right", padx=(6, 0))
        self.cue_revert_btn = ttk.Button(editor_bar, text="Revert", command=self.revert_pending_cue_edits, state="disabled")
        self.cue_revert_btn.pack(side="right", padx=(6, 0))
        ttk.Button(editor_bar, text="+10 ms", command=lambda: self.nudge_selected_cue(0.01)).pack(side="right", padx=(6, 0))
        ttk.Button(editor_bar, text="−10 ms", command=lambda: self.nudge_selected_cue(-0.01)).pack(side="right", padx=(6, 0))
        ttk.Button(editor_bar, text="Slot", command=self.reassign_selected_cue_slot).pack(side="right", padx=(6, 0))
        ttk.Button(editor_bar, text="Color", command=self.pick_selected_cue_color).pack(side="right")
        self.remove_trim_btn = ttk.Button(
            editor_bar,
            text="Remove Trim",
            command=self.remove_leading_trim,
        )
        self.remove_trim_btn.pack(side="right", padx=(0, 6))
        Tooltip(self.remove_trim_btn, "Save a new audio file with everything before the Trim cue removed.")
        cue_insert_left = bool(self.cfg.get("vdj_cue_insert_left", True))
        self.cue_insert_right_var = tk.BooleanVar(value=not cue_insert_left)
        self.cue_insert_side_switch = ctk.CTkSwitch(
            editor_bar,
            text="Cue Add: Right" if self.cue_insert_right_var.get() else "Cue Add: Left",
            variable=self.cue_insert_right_var,
            command=self._toggle_cue_insert_side,
            width=112,
            height=22,
            fg_color=THEME["entry"],
            progress_color=THEME["accent"],
            button_color="#D8E3EE",
            button_hover_color="#FFFFFF",
            text_color=THEME["text"],
            font=("Segoe UI", 9, "bold"),
            bg_color=THEME["body"],
        )
        self.cue_insert_side_switch.pack(side="right", padx=(0, 6))
        Tooltip(
            self.cue_insert_side_switch,
            "Left/off: the new cue region extends left from the click. Right/on: it extends right.",
        )
        self.analyze_phrasing_btn = ttk.Button(
            editor_bar,
            text="Analyze Phrasing",
            command=self.analyze_current_phrasing,
        )
        self.analyze_phrasing_btn.pack(side="right", padx=(0, 6))
        Tooltip(
            self.analyze_phrasing_btn,
            "Analyze local audio for BPM, beat phase, phrase length, and likely drop boundaries.",
        )
        if self.player_mode:
            volume_panel = ctk.CTkFrame(
                editor_bar,
                fg_color=THEME["entry"],
                border_width=1,
                border_color=THEME["border"],
                corner_radius=8,
                height=27,
            )
            self.player_mute_btn = RoundedButton(
                volume_panel,
                text="",
                image=_ui_control_icon(
                    "speaker_muted" if self.local_player_muted else "speaker"
                ),
                command=self.toggle_local_player_mute,
                width=1,
                height=27,
            )
            self.player_mute_btn.pack(side="left", padx=(4, 2))
            Tooltip(self.player_mute_btn, "Mute or unmute this Cue Player.")
            ctk.CTkLabel(
                volume_panel, text="Volume", text_color=THEME["muted"],
                font=("Segoe UI", 11, "bold"),
            ).pack(side="left", padx=(0, 6), pady=2)
            self.player_volume_var = tk.DoubleVar(value=self.local_player_volume)
            self.player_volume_label_var = tk.StringVar(value=f"{int(round(self.local_player_volume * 100))}%")
            SegmentedVolumeSlider(
                volume_panel,
                variable=self.player_volume_var,
                command=self.set_local_player_volume,
                width=104,
                height=18,
            ).pack(side="left", pady=2)
            volume_readout = PillReadout(
                volume_panel,
                textvariable=self.player_volume_label_var,
                width=56,
                height=25,
                fill=THEME["control"],
                font=("Segoe UI", 10, "bold"),
                text_color="#FFFFFF",
            )
            volume_readout.pack(side="left", padx=(7, 4))
            self.player_audio_output_device_var = tk.StringVar(
                value=_audio_output_label() if not self.local_player_audio_device else self.local_player_audio_device
            )
            self.player_audio_output_device_map = {
                self.player_audio_output_device_var.get(): self.local_player_audio_device
            }
            self.player_audio_output_combo = ttk.Combobox(
                volume_panel,
                textvariable=self.player_audio_output_device_var,
                values=[self.player_audio_output_device_var.get()],
                state="readonly",
                width=24,
                postcommand=self.refresh_player_audio_output_devices,
            )
            self.player_audio_output_combo.pack(side="left", padx=(4, 0))
            self.player_audio_output_combo.bind("<<ComboboxSelected>>", self.select_player_audio_output_device)
            Tooltip(self.player_audio_output_combo, "Select the audio output device used by this Cue Player.")

        audition_bar = ttk.Frame(self, padding=(8, 3))
        audition_bar.pack(fill="x", padx=6)
        audition_label_pill, _audition_label = create_pill_label(
            audition_bar, text="Cue Audition:"
        )
        audition_label_pill.pack(side="left", padx=(0, 6))
        self.audition_source_var = tk.StringVar(value="Current")
        ttk.Combobox(audition_bar, textvariable=self.audition_source_var, values=["Current", "AI", "Existing VDJ"], state="readonly", width=11).pack(side="left")
        self.audition_window_var = tk.StringVar(value="8s")
        ttk.Combobox(audition_bar, textvariable=self.audition_window_var, values=["4s", "6s", "8s"], state="readonly", width=4).pack(side="left", padx=(6, 0))
        ttk.Button(audition_bar, text="◀", width=3, command=lambda: self.step_audition_cue(-1)).pack(side="left", padx=(8, 0))
        ttk.Button(audition_bar, text="Audition", command=self.start_cue_audition).pack(side="left", padx=(4, 0))
        ttk.Button(audition_bar, text="▶", width=3, command=lambda: self.step_audition_cue(1)).pack(side="left", padx=(4, 0))
        ttk.Button(audition_bar, text="Stop", command=self.stop_cue_audition).pack(side="left", padx=(4, 0))
        self.live_deck_play_buttons = {}
        self.beat_bar_indicators = {}
        if not self.player_mode:
            deck_ids = (
                [int(self.deck_filter)]
                if self.deck_filter is not None
                else list(range(1, int(self.cfg.get("vdj_deck_count", 2)) + 1))
            )
            for deck_id in deck_ids:
                button = RoundedButton(
                    audition_bar,
                    text=f"Deck {deck_id} · PLAY",
                    command=lambda target_deck=deck_id: self._toggle_vdj_deck(target_deck),
                    style="Accent.TButton",
                    width=12,
                    height=27,
                )
                button.pack(side="left", padx=(6, 0))
                self.live_deck_play_buttons[deck_id] = button
                indicator = BeatBarIndicator(
                    audition_bar,
                    deck_label=f"D{deck_id}",
                    playback_provider=lambda target_deck=deck_id: self._beat_indicator_playback(target_deck),
                    phrase_bars=self.cfg.get("vdj_phrase_bars", 16),
                    on_phrase_bars_changed=self._set_phrase_bars,
                )
                indicator.pack(side="left", padx=(6, 0))
                self.beat_bar_indicators[deck_id] = indicator
        if self.player_mode:
            self.player_transport_var = tk.StringVar(value="PLAY")
            self.player_transport_btn = ttk.Button(
                audition_bar,
                textvariable=self.player_transport_var,
                command=self._toggle_local_player,
                style="Accent.TButton",
                width=7,
            )
            self.player_transport_btn.pack(side="left", padx=(8, 0))
            indicator = BeatBarIndicator(
                audition_bar,
                playback_provider=lambda: self._beat_indicator_playback(1),
                phrase_bars=self.cfg.get("vdj_phrase_bars", 16),
                on_phrase_bars_changed=self._set_phrase_bars,
            )
            indicator.pack(side="left", padx=(6, 0))
            self.beat_bar_indicators[1] = indicator
            audio_transport = ttk.Frame(audition_bar, style="TFrame")
            audio_transport.pack(side="left", padx=(8, 0))
            self.player_mute_btn = RoundedButton(
                audio_transport,
                text="",
                image=_ui_control_icon(
                    "speaker_muted" if self.local_player_muted else "speaker"
                ),
                command=self.toggle_local_player_mute,
                width=1,
                height=27,
            )
            self.player_mute_btn.pack(side="left", padx=(0, 4))
            Tooltip(self.player_mute_btn, "Mute or unmute this Cue Player.")
            self.player_audio_output_combo = ttk.Combobox(
                audio_transport,
                textvariable=self.player_audio_output_device_var,
                values=[self.player_audio_output_device_var.get()],
                state="readonly",
                width=20,
                postcommand=self.refresh_player_audio_output_devices,
            )
            self.player_audio_output_combo.pack(side="left", padx=(0, 6))
            self.player_audio_output_combo.bind(
                "<<ComboboxSelected>>",
                self.select_player_audio_output_device,
            )
            SegmentedVolumeSlider(
                audio_transport,
                variable=self.player_volume_var,
                command=self.set_local_player_volume,
                width=104,
                height=18,
            ).pack(side="left", padx=(0, 3))
            PillReadout(
                audio_transport,
                textvariable=self.player_volume_label_var,
                width=56,
                height=25,
                fill=THEME["control"],
                font=("Segoe UI", 10, "bold"),
                text_color="#FFFFFF",
            ).pack(side="left")
        self.audition_compare_var = tk.StringVar(value="Choose AI or Existing VDJ to compare cue timing")
        audition_compare_pill, self.audition_compare_label = create_pill_label(
            audition_bar,
            textvariable=self.audition_compare_var,
            text_color=THEME["muted"],
            font=("Segoe UI", 10),
            width=520,
        )
        audition_compare_pill.pack(side="right")
        make_toolbar_responsive(audition_bar)

        initial_canvas_bg = "#000000" if cfg.get("vdj_readability_mode", "Standard") == "DJ Booth" else THEME["body"]
        self.canvas = tk.Canvas(self, bg=initial_canvas_bg, highlightthickness=0, cursor="crosshair", takefocus=True)
        self.canvas.pack(fill="both", expand=True, padx=6, pady=(0, 3))
        self.canvas.bind("<Configure>", lambda _event: self.draw())
        self.canvas.bind("<Motion>", self.show_hover_time)
        self.canvas.bind("<ButtonPress-1>", self.start_lane_resize)
        self.canvas.bind("<B1-Motion>", self.resize_lane)
        self.canvas.bind("<ButtonRelease-1>", self.finish_lane_resize)
        self.canvas.bind("<Double-Button-1>", self.rename_selected_cue)
        self.canvas.bind("<Button-3>", self.right_click_canvas)
        self.canvas.bind("<Leave>", self.leave_canvas)
        self.canvas.bind("<Left>", lambda _event: self.nudge_selected_cue(-0.01))
        self.canvas.bind("<Right>", lambda _event: self.nudge_selected_cue(0.01))
        self.canvas.bind("<Shift-Left>", lambda _event: self.nudge_selected_cue(-0.10))
        self.canvas.bind("<Shift-Right>", lambda _event: self.nudge_selected_cue(0.10))
        self.canvas.bind("<Control-Left>", lambda _event: self.nudge_selected_cue(-1.0))
        self.canvas.bind("<Control-Right>", lambda _event: self.nudge_selected_cue(1.0))
        self.canvas.bind("<Control-s>", lambda _event: self.save_pending_cue_edits())
        self.canvas.bind("<Control-z>", lambda _event: self.revert_pending_cue_edits())
        self.canvas.bind("<Up>", lambda _event: self.step_audition_cue(-1))
        self.canvas.bind("<Down>", lambda _event: self.step_audition_cue(1))
        self.canvas.bind("<space>", lambda _event: self.start_cue_audition())
        if DND_FILES is not None and self.on_files_dropped is not None:
            try:
                self.drop_target_register(DND_FILES)
                self.dnd_bind("<<Drop>>", lambda event: self.on_files_dropped(event.data))
            except tk.TclError:
                pass
        self._refresh_selector()
        if self.player_mode:
            if not self.embedded:
                self.geometry("1680x320")
            geometries = self.cfg.get("vdj_window_geometries", {})
            if self.cue_editor_role is None and isinstance(geometries, dict) and geometries.get("player"):
                try:
                    set_window_geometry_safely(self, str(geometries["player"]))
                except tk.TclError:
                    pass
            self._load_local_player_track()
        else:
            self.configure_vdj_sync(start_polling=False)
            if self.vdj_sync_var.get():
                self._start_vdj_polling()
        self.after(600, lambda: setattr(self, "overlay_geometry_ready", True))
        self.after(self._animation_delay(), self._animate_playheads)
        self.draw()
        self.after_idle(lambda: attach_control_tooltips(self))

    @staticmethod
    def _shade(color, amount=0.26):
        value = color.lstrip("#")
        if len(value) != 6:
            return "#27272a"
        rgb = [int(value[i:i + 2], 16) for i in (0, 2, 4)]
        return "#{:02X}{:02X}{:02X}".format(*(int(v * amount) for v in rgb))

    @staticmethod
    def _time_text(seconds):
        minutes, secs = divmod(max(0.0, float(seconds)), 60.0)
        return f"{int(minutes)}:{secs:04.1f}"

    @staticmethod
    def _beat_mark_color(background):
        value = str(background).lstrip("#")
        if len(value) != 6:
            return "#FFFFFF"
        red, green, blue = (int(value[i:i + 2], 16) for i in (0, 2, 4))
        luminance = (0.299 * red + 0.587 * green + 0.114 * blue) / 255.0
        return "#111318" if luminance > 0.60 else "#F8FAFC"

    def _close_local_player(self):
        with self.local_player_lock:
            io = self.local_player_io
            process = self.local_player
            self.local_player_ipc_stop.set()
            self.local_player_io = None
            self.local_player = None
            self.local_player_playing = False
            if io is not None:
                try:
                    self._mpv_command("quit", io=io)
                except Exception:
                    pass
                try:
                    if isinstance(io, int):
                        os.close(io)
                    else:
                        io.close()
                except Exception:
                    pass
            if process is not None and process.poll() is None:
                try:
                    process.terminate()
                    process.wait(timeout=1.0)
                except Exception:
                    pass
            unregister_mpv_process(process)
            self.local_player_path = ""

    def _connect_mpv_ipc(self):
        for _attempt in range(50):
            try:
                if os.name == "nt":
                    self.local_player_io = os.open(self.local_player_ipc, os.O_RDWR | os.O_BINARY)
                    os.set_blocking(self.local_player_io, False)
                else:
                    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    client.connect(self.local_player_ipc)
                    self.local_player_io = client
                self.local_player_ipc_stop.clear()
                threading.Thread(target=self._drain_mpv_ipc, daemon=True).start()
                return
            except (FileNotFoundError, ConnectionRefusedError, OSError):
                time.sleep(0.05)
        raise RuntimeError("MPV IPC server did not become ready")

    def _drain_mpv_ipc(self):
        while not self.local_player_ipc_stop.is_set():
            connection = self.local_player_io
            if connection is None:
                break
            try:
                if os.name == "nt":
                    data = os.read(connection, 8192)
                else:
                    data = connection.recv(8192)
                if not data:
                    break
            except BlockingIOError:
                time.sleep(0.005)
                continue
            except (OSError, ValueError):
                break

    def _mpv_command(self, *arguments, io=None):
        connection = io if io is not None else self.local_player_io
        if connection is None:
            raise RuntimeError("MPV player is not connected")
        payload = (json.dumps({"command": list(arguments)}, separators=(",", ":")) + "\n").encode("utf-8")
        with self.local_player_ipc_write_lock:
            if os.name == "nt":
                remaining = payload
                deadline = time.monotonic() + 0.05
                while remaining:
                    try:
                        written = os.write(connection, remaining)
                        remaining = remaining[written:]
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            raise RuntimeError("MPV command buffer is busy")
                        time.sleep(0.002)
            else:
                connection.sendall(payload)

    def _ensure_local_mpv_player(self, filepath):
        with self.local_player_lock:
            if self.local_player is not None and self.local_player.poll() is None:
                if self.local_player_path != filepath:
                    self._mpv_command("loadfile", filepath, "replace")
                    self._mpv_command("set_property", "pause", True)
                    self.local_play_start_position = 0.0
                    self.local_play_started_at = 0.0
                    self.local_player_path = filepath
                return
            suffix = f"{os.getpid()}_{id(self)}"
            self.local_player_ipc = rf"\\.\pipe\ai_dj_autocue_{suffix}" if os.name == "nt" else os.path.join(tempfile.gettempdir(), f"ai_dj_autocue_{suffix}.sock")
            si = subprocess.STARTUPINFO() if os.name == "nt" else None
            if si:
                si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            player_args = [
                MPV_BIN, "--no-video", "--no-terminal", "--idle=yes",
                f"--input-ipc-server={self.local_player_ipc}",
                f"--volume={int(round(self.local_player_volume * 100.0))}",
            ]
            if self.local_player_audio_device:
                player_args.append(f"--audio-device={self.local_player_audio_device}")
            player_args.extend(["--pause", filepath])
            self.local_player = subprocess.Popen(
                player_args,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                startupinfo=si,
            )
            register_mpv_process(self.local_player)
            self._connect_mpv_ipc()
            self.local_player_path = filepath
            self.local_play_start_position = 0.0
            self.local_play_started_at = 0.0

    def _start_local_playback_at(self, track, position):
        filepath = str(track.get("filepath", ""))
        if not filepath or not os.path.isfile(filepath):
            raise RuntimeError("A readable local audio file is required")
        configured_device = self.local_player_audio_device
        devices = [configured_device, ""] if configured_device else ["", ""]
        last_error = None
        for attempt, device_id in enumerate(devices):
            self.local_player_audio_device = device_id
            try:
                self._ensure_local_mpv_player(filepath)
                self._mpv_command("set_property", "audio-device", device_id or "auto")
                self._mpv_command("set_property", "mute", self.local_player_muted)
                self._mpv_command("set_property", "volume", int(round(self.local_player_volume * 100.0)))
                self._mpv_command("seek", float(position), "absolute+exact")
                self._mpv_command("set_property", "pause", False)
                if configured_device and not device_id:
                    self.cfg["vdj_audio_device"] = ""
                    save_config(self.cfg)
                    self.draw_status("Selected audio device unavailable; using the system default")
                return
            except (OSError, RuntimeError) as exc:
                last_error = exc
                self._close_local_player()
                if attempt == 0:
                    continue
        raise RuntimeError(str(last_error or "MPV playback could not start"))

    def _restart_local_playback(self, position):
        track = self.vdj_states[0].get("track") if self.vdj_states else None
        if track is None and self.tracks:
            track = self.tracks[self.current_index]
        if track is None:
            return
        self._start_local_playback_at(track, position)
        self.local_play_start_position = float(position)
        self.local_play_started_at = time.monotonic()
        self.local_player_playing = True

    def _stop_local_playback(self, preserve_position=True):
        if self.local_player_playing and self.vdj_states and preserve_position:
            self.vdj_states[0]["position"] = self._local_player_position()
        if self.local_player_io is not None:
            self._mpv_command("set_property", "pause", True)
        self.local_player_playing = False

    def _local_player_position(self):
        if self.local_player_playing:
            return self.local_play_start_position + max(0.0, time.monotonic() - self.local_play_started_at)
        return float(self.vdj_states[0].get("position", 0.0)) if self.vdj_states else self.local_play_start_position

    def _flush_track_edits_to_database(self, track):
        filepath = str(track.get("filepath", ""))
        if self.player_mode and self.on_player_export is not None:
            try:
                self.on_player_export(track)
            except Exception as exc:
                self.draw_status(f"Player export failed: {exc}")
        network_connected = False
        try:
            version = self._vdj_query(int(self.vdj_port_var.get()), self.vdj_token_var.get().strip(), "get_version")
            network_connected = bool(version and not version.lower().startswith("error:"))
        except (OSError, ValueError, TimeoutError, urllib.error.URLError, urllib.error.HTTPError):
            pass
        if network_connected or is_virtualdj_running():
            self.draw_status("VirtualDJ is open; cue and beat-grid changes were not written to database.xml")
            return False
        db_path = get_db_path(filepath)
        if not db_path or not os.path.exists(db_path):
            self.draw_status("Cue and beat-grid edits saved locally; VirtualDJ database was not found")
            return False
        try:
            with open(db_path, "r", encoding="utf-8-sig") as source:
                xml_text = source.read()
            root = ET.fromstring(xml_text)
            drive = os.path.splitdrive(db_path)[0]
            target = os.path.normcase(os.path.abspath(filepath))
            raw_path = None
            for song in root.findall("Song"):
                candidate = song.get("FilePath", "")
                full_path = (drive + candidate) if (os.name == "nt" and candidate.startswith("\\")) else candidate
                if candidate and os.path.normcase(os.path.abspath(full_path)) == target:
                    raw_path = candidate
                    break
            if raw_path is None:
                self.draw_status("Cue and beat-grid edits saved locally; track is not yet present in VirtualDJ database")
                return False
            updated_text, updated = inject_xml(
                xml_text,
                raw_path,
                self._resolved_track_cues(track),
                track.get("grid_anchor"),
            )
            if not updated:
                self.draw_status("Cue and beat-grid edits saved locally; VirtualDJ database entry was not updated")
                return False
            backup_path = db_path + ".bak"
            if not os.path.exists(backup_path):
                shutil.copy2(db_path, backup_path)
            fd, temp_path = tempfile.mkstemp(prefix="ai_autocue_", suffix=".xml", dir=os.path.dirname(db_path))
            try:
                with os.fdopen(fd, "w", encoding="utf-8-sig", newline="\r\n") as target_file:
                    target_file.write(updated_text)
                os.replace(temp_path, db_path)
            except Exception:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                raise
            track["player_db_dirty"] = False
            self.draw_status("Cue and beat-grid edits saved to VirtualDJ database")
            return True
        except (OSError, ET.ParseError, ValueError) as exc:
            self.draw_status(f"Player database save failed: {exc}")
            return False

    def _flush_player_cues_to_database(self):
        if not self.player_mode or not self.vdj_states:
            return True
        track = self.vdj_states[0].get("track")
        if not isinstance(track, dict) or not track.get("player_db_dirty"):
            return True
        return self._flush_track_edits_to_database(track)

    def set_local_player_volume(self, value=None):
        try:
            volume = max(0.0, min(1.0, float(self.player_volume_var.get() if value is None else value)))
        except (TypeError, ValueError):
            return
        self.local_player_volume = volume
        self.player_volume_var.set(volume)
        self.player_volume_label_var.set(f"{int(round(volume * 100))}%")
        self.cfg["vdj_player_volume"] = round(volume, 3)
        save_config(self.cfg)
        if self.local_player_io is not None:
            self._mpv_command("set_property", "volume", int(round(volume * 100.0)))

    def toggle_local_player_mute(self):
        self.local_player_muted = not self.local_player_muted
        self.player_mute_btn.configure(
            image=_ui_control_icon(
                "speaker_muted" if self.local_player_muted else "speaker"
            )
        )
        self.cfg["vdj_player_muted"] = self.local_player_muted
        save_config(self.cfg)
        if self.local_player_io is not None:
            self._mpv_command("set_property", "mute", self.local_player_muted)
        self.draw_status(
            "Cue Player muted" if self.local_player_muted else "Cue Player unmuted"
        )

    def refresh_player_audio_output_devices(self):
        options = _audio_output_options()
        self.player_audio_output_device_map = {}
        labels = []
        for device_id, label in options:
            labels.append(label)
            self.player_audio_output_device_map[label] = device_id
        selected = next(
            (label for device_id, label in options if device_id == self.local_player_audio_device),
            labels[0] if labels else _audio_output_label(),
        )
        self.player_audio_output_combo.configure(values=labels)
        self.player_audio_output_device_var.set(selected)

    def select_player_audio_output_device(self, _event=None):
        label = self.player_audio_output_device_var.get()
        device_id = str(self.player_audio_output_device_map.get(label, ""))
        self.local_player_audio_device = device_id
        self.cfg["vdj_audio_device"] = device_id
        save_config(self.cfg, immediate=True)
        if self.local_player_io is not None:
            self._mpv_command("set_property", "audio-device", device_id or "auto")
        self.draw_status(f"Audio output: {label}")

    def _load_local_player_track(self):
        if not self.player_mode:
            return
        if MPV_BIN == "mpv" and shutil.which("mpv") is None:
            self.vdj_states = []
            self.draw_status("mpv is required for standalone cue playback")
            return
        if not self.tracks or not (0 <= self.current_index < len(self.tracks)):
            self._close_local_player()
            self.vdj_states = []
            self.draw()
            return
        track = self.tracks[self.current_index]
        filepath = str(track.get("filepath", ""))
        if filepath == self.local_player_path and self.local_player is not None:
            state = self.vdj_states[0] if self.vdj_states else None
            if state is not None:
                state["track"] = track
            self.draw()
            return
        self._flush_player_cues_to_database()
        self._close_local_player()
        try:
            self.local_player_path = filepath
            self.vdj_states = [{
                "deck": 1,
                "filepath": filepath,
                "track": track,
                "position": 0.0,
                "duration": float(track.get("duration", 0.0) or 0.0),
                "velocity": 0.0,
                "playing": False,
                "sampled_at": time.monotonic(),
            }]
            self.draw_status("Player ready - click the transport button or scrub the waveform")
        except Exception as exc:
            self._close_local_player()
            self.vdj_states = []
            self.draw_status(f"Player unavailable: {exc}")
        self.draw()

    def _tick_local_player(self):
        if not self.vdj_states:
            if hasattr(self, "player_transport_var"):
                self.player_transport_var.set("PLAY")
            return
        state = self.vdj_states[0]
        duration = float(state.get("duration", 0.0) or 0.0)
        if self.external_playback_state_provider is not None:
            external_state = self.external_playback_state_provider()
            if external_state is not None:
                position, playing, velocity = external_state
                state["position"] = min(duration, max(0.0, float(position))) if duration > 0 else max(0.0, float(position))
                state["velocity"] = float(velocity) if playing else 0.0
                state["playing"] = bool(playing)
                state["sampled_at"] = time.monotonic()
                if hasattr(self, "player_transport_var"):
                    self.player_transport_var.set("PAUSE" if playing else "PLAY")
                return
        if self.local_player_playing and self.local_player is not None and self.local_player.poll() is not None:
            self.local_player_playing = False
            self.draw_status("MPV playback stopped unexpectedly")
            self.after(0, self.draw)
        state["position"] = min(duration, self._local_player_position()) if duration > 0 else self._local_player_position()
        state["velocity"] = 1.0 if self.local_player_playing else 0.0
        state["playing"] = self.local_player_playing
        state["sampled_at"] = time.monotonic()
        if hasattr(self, "player_transport_var"):
            self.player_transport_var.set("PAUSE" if self.local_player_playing else "PLAY")

    def _toggle_local_player(self):
        if not self.vdj_states:
            return
        if self.local_player_playing:
            self._stop_local_playback(preserve_position=True)
        else:
            position = float(self.vdj_states[0].get("position", 0.0) or 0.0)
            try:
                self._restart_local_playback(position)
            except Exception as exc:
                self.draw_status(f"Player control failed: {exc}")
        self._tick_local_player()
        self.draw()

    def _seek_local_player(self, position, announce=False):
        if not self.vdj_states:
            return
        duration = float(self.vdj_states[0].get("duration", 0.0) or 0.0)
        target = max(0.0, min(duration, float(position))) if duration > 0 else max(0.0, float(position))
        self.vdj_states[0]["position"] = target
        self.vdj_states[0]["sampled_at"] = time.monotonic()
        if self.local_player_io is not None and self.local_player is not None and self.local_player.poll() is None:
            seek_mode = "absolute+exact" if announce else "absolute"
            self._mpv_command("seek", float(target), seek_mode)
            self.local_play_start_position = target
            self.local_play_started_at = time.monotonic()
        elif self.local_player_playing:
            self._restart_local_playback(target)
        if announce:
            self.draw_status(f"Player moved to {self._time_text(target)}")

    def _schedule_overlay_geometry_save(self, _event=None):
        if not self.overlay_geometry_ready:
            return
        if self.geometry_save_after is not None:
            try:
                self.after_cancel(self.geometry_save_after)
            except tk.TclError:
                pass
        self.geometry_save_after = self.after(500, self.save_window_geometry)

    def save_window_geometry(self):
        self.geometry_save_after = None
        if self.embedded or (
            self.cue_editor_role is not None
            and not getattr(self, "cfg", {}).get("cue_editor_players_unlocked", False)
        ):
            return
        geometries = self.cfg.get("vdj_window_geometries", {})
        if not isinstance(geometries, dict):
            geometries = {}
        key = "player" if self.player_mode else (str(self.deck_filter) if self.deck_filter is not None else "combined")
        geometries[key] = self.geometry()
        self.cfg["vdj_window_geometries"] = geometries
        save_config(self.cfg)

    def close(self):
        if self.pending_cue_edits:
            choice = messagebox.askyesnocancel(
                "Unsaved Cue Edits",
                "Save cue edits before closing?",
                parent=self,
            )
            if choice is None:
                return
            if choice:
                if not self.save_pending_cue_edits():
                    return
            else:
                self.revert_pending_cue_edits()
        self.vdj_sync_stop.set()
        self._flush_player_cues_to_database()
        self._close_local_player()
        self.save_window_geometry()
        self.on_close()
        self.destroy()

    def set_opacity(self, value=None, save=True):
        opacity = max(55.0, min(100.0, float(value if value is not None else self.opacity_var.get())))
        self.opacity_var.set(opacity)
        try:
            if not self.embedded:
                self.attributes("-alpha", opacity / 100.0)
        except tk.TclError:
            pass
        if save:
            self.cfg["vdj_opacity"] = opacity
            save_config(self.cfg)

    def load_deck_zoom(self, _event=None):
        levels = self.cfg.get("vdj_zoom_levels", {})
        if not isinstance(levels, dict):
            levels = {}
        self.zoom_var.set(max(1.0, min(8.0, float(levels.get(self.zoom_deck_var.get(), 1.0)))))
        self.draw()

    def set_deck_zoom(self, value=None):
        zoom = max(1.0, min(8.0, float(value if value is not None else self.zoom_var.get())))
        self.zoom_var.set(zoom)
        levels = self.cfg.get("vdj_zoom_levels", {})
        if not isinstance(levels, dict):
            levels = {}
        levels[self.zoom_deck_var.get()] = round(zoom, 2)
        self.cfg["vdj_zoom_levels"] = levels
        save_config(self.cfg)
        self.draw()

    def configure_render_fps(self, _event=None):
        try:
            fps = 60 if int(self.vdj_fps_var.get()) >= 60 else 30
        except ValueError:
            fps = 60
        self.vdj_fps_var.set(str(fps))
        self.cfg["vdj_fps"] = fps
        save_config(self.cfg)

    def configure_vdj_sync(self, start_polling=True):
        try:
            port = max(1, min(65535, int(self.vdj_port_var.get().strip() or 80)))
        except ValueError:
            port = 80
        self.vdj_port_var.set(str(port))
        self.cfg["vdj_port"] = port
        self.cfg["vdj_bearer"] = self.vdj_token_var.get()
        self.cfg["vdj_deck_count"] = max(1, min(4, int(self.deck_count_var.get() or 2)))
        self.cfg["vdj_layout"] = self.vdj_layout_var.get()
        self.cfg["vdj_sync_overlay"] = bool(self.vdj_sync_var.get())
        deck_values = [str(i) for i in range(1, self.cfg["vdj_deck_count"] + 1)]
        if self.zoom_deck_var.get() not in deck_values:
            self.zoom_deck_var.set("1")
            self.load_deck_zoom()
        save_config(self.cfg)
        deck_numbers = [self.deck_filter] if self.deck_filter is not None else list(range(1, self.cfg["vdj_deck_count"] + 1))
        self.vdj_states = [
            {"deck": deck, "filepath": "", "position": 0.0, "duration": 0.0, "track": None, "error": ""}
            for deck in deck_numbers
        ]
        if self.deck_filter is not None and self.vdj_sync_var.get():
            width, height = 590, 125
            column = (self.deck_filter - 1) % 2
            row = (self.deck_filter - 1) // 2
            if not self.embedded:
                self.geometry(f"{width}x{height}+{40 + column * 620}+{120 + row * 150}")
                self.minsize(240, 82)
        elif self.vdj_sync_var.get() and self.vdj_layout_var.get() == "Side by side":
            width, height = 1180, 175
            if not self.embedded:
                self.geometry(f"{width}x{height}")
                self.minsize(420, 82)
        else:
            width = 980
            height = 90 + (84 * len(deck_numbers) if self.vdj_sync_var.get() else 0)
            if not self.embedded:
                self.geometry(f"{width}x{height}")
                self.minsize(420, 82 if self.vdj_sync_var.get() else 110)
        geometries = self.cfg.get("vdj_window_geometries", {})
        key = str(self.deck_filter) if self.deck_filter is not None else "combined"
        if self.cue_editor_role is None and isinstance(geometries, dict) and geometries.get(key):
            try:
                set_window_geometry_safely(self, str(geometries[key]))
            except tk.TclError:
                pass
        if start_polling and self.vdj_sync_var.get():
            self._start_vdj_polling()
        self.draw()

    def _start_vdj_polling(self):
        self.vdj_poll_generation += 1
        self.vdj_sync_stop.clear()
        generation = self.vdj_poll_generation
        port = int(self.vdj_port_var.get())
        token = self.vdj_token_var.get().strip()
        decks = (self.deck_filter,) if self.deck_filter is not None else tuple(range(1, self.cfg["vdj_deck_count"] + 1))
        threading.Thread(target=self._poll_virtualdj, args=(generation, port, token, decks), daemon=True).start()

    def toggle_vdj_sync(self):
        if self.vdj_sync_var.get():
            self.vdj_sync_stop.set()
            self.configure_vdj_sync()
        else:
            self.vdj_sync_stop.set()
            self.cfg["vdj_sync_overlay"] = False
            save_config(self.cfg)
            if not self.embedded:
                self.geometry("980x280")
            self.draw()

    @staticmethod
    def _vdj_query(port, token, script):
        query = urllib.parse.urlencode({"script": script})
        request = urllib.request.Request(f"http://127.0.0.1:{port}/query?{query}")
        if token:
            request.add_header("Authorization", "Bearer " + token)
        with urllib.request.urlopen(request, timeout=1.0) as response:
            return response.read().decode("utf-8", errors="replace").strip()

    @staticmethod
    def _vdj_execute(port, token, script):
        data = urllib.parse.urlencode({"script": script}).encode("utf-8")
        request = urllib.request.Request(f"http://127.0.0.1:{port}/execute", data=data, method="POST")
        if token:
            request.add_header("Authorization", "Bearer " + token)
        with urllib.request.urlopen(request, timeout=3.0) as response:
            return response.read().decode("utf-8", errors="replace").strip()

    @staticmethod
    def _vdj_query_number(value, divisor=1.0):
        text = str(value).strip()
        if not text or text.lower().startswith("error:"):
            return None
        try:
            return float(text) / divisor
        except ValueError:
            return None

    @staticmethod
    def _vdj_query_text(value, fallback=""):
        text = str(value).strip()
        return fallback if not text or text.lower().startswith("error:") else text

    def _read_live_vdj_track(self, port, token, deck, identifier, duration_sec):
        cues = []
        cue_slots = []
        for slot in range(1, 13):
            position_ms = self._vdj_query_number(self._vdj_query(port, token, f"deck {deck} cue_pos {slot} mseconly"))
            if position_ms is None:
                continue
            raw_name = self._vdj_query(port, token, f"deck {deck} cue_name {slot}")
            raw_color_value = self._vdj_query(port, token, f"deck {deck} cue_color {slot}")
            name = self._vdj_query_text(raw_name, f"Cue {slot}")
            raw_color = self._vdj_query_text(raw_color_value, "#38BDF8")
            if position_ms <= 0 and str(raw_name).lower().startswith("error:") and str(raw_color_value).lower().startswith("error:"):
                continue
            color = raw_color.upper() if re.fullmatch(r"#[0-9A-Fa-f]{6}", raw_color) else PAD_SLOT_COLORS[(slot - 1) % len(PAD_SLOT_COLORS)]
            cues.append((max(0.0, position_ms / 1000.0), name, color))
            cue_slots.append(slot)
        title = self._vdj_query_text(self._vdj_query(port, token, f'deck {deck} get_loaded_song "title"'), os.path.basename(identifier) or identifier)
        artist = self._vdj_query_text(self._vdj_query(port, token, f'deck {deck} get_loaded_song "artist"'), "")
        bpm = self._vdj_query_number(self._vdj_query(port, token, f"deck {deck} get_bpm")) or 0.0
        musical_key = self._vdj_query_text(self._vdj_query(port, token, f'deck {deck} get_loaded_song "key"'), "")
        key = track_identity(identifier)
        cached = self.track_cache.get(key)
        if cached and cached.get("filepath") == identifier:
            cached.update({
                "title": title, "artist": artist, "duration": duration_sec,
                "bpm": bpm, "key": musical_key, "cues": cues, "existing_cues": list(cues), "cue_slots": cue_slots,
                "vdj_source_has_cues": bool(cues), "streaming": not os.path.isfile(identifier),
            })
            cached.pop("cue_read_failed", None)
            return cached
        track = {
            "filepath": identifier,
            "title": title,
            "artist": artist,
            "duration": duration_sec,
            "bpm": bpm,
            "key": musical_key,
            "grid_anchor": None,
            "cues": cues,
            "existing_cues": list(cues),
            "cue_slots": cue_slots,
            "waveform": [] if not os.path.isfile(identifier) else None,
            "vdj_source_has_cues": bool(cues),
            "streaming": not os.path.isfile(identifier),
        }
        self.track_cache[key] = track
        return track

    def _poll_virtualdj(self, generation, port, token, deck_numbers):
        previous = {}
        metadata = {}
        play_cache = {}
        last_status_at = 0.0
        while generation == self.vdj_poll_generation and not self.vdj_sync_stop.is_set():
            cycle_started = time.monotonic()
            try:
                states = []
                loaded_changes = []
                track_changed = False
                play_changed = False
                for deck in deck_numbers:
                    now = time.monotonic()
                    meta = metadata.get(deck)
                    if meta is None or now - meta[2] >= 1.0:
                        filepath = self._vdj_query(port, token, f'deck {deck} get_loaded_song "fullpath"')
                        duration = self._vdj_query(port, token, f'deck {deck} get_time "total"')
                        duration_sec = 0.0
                        try:
                            if not duration.startswith("error:"):
                                duration_sec = max(0.0, float(duration) / 1000.0)
                        except ValueError:
                            pass
                        valid_path = bool(filepath and not filepath.lower().startswith("error:"))
                        current_path = filepath if valid_path else ""
                        track = self._find_track(current_path) if current_path else None
                        if current_path and track is not None and track.get("streaming"):
                            track["duration"] = max(float(track.get("duration", 0.0)), duration_sec)
                        if duration_sec <= 0 and track is not None:
                            duration_sec = float(track.get("duration", 0.0) or 0.0)
                        if duration_sec <= 0 and current_path and os.path.isfile(current_path):
                            try:
                                media = MutagenFile(current_path)
                                duration_sec = float(getattr(getattr(media, "info", None), "length", 0.0) or 0.0)
                            except Exception:
                                pass
                        old_meta = previous.get(deck, {}).get("filepath") if previous.get(deck) else None
                        streaming_needs_read = bool(
                            current_path and not os.path.isfile(current_path)
                            and (current_path != old_meta or not track or track.get("cue_read_failed"))
                        )
                        if streaming_needs_read:
                            try:
                                track = self._read_live_vdj_track(port, token, deck, current_path, duration_sec)
                            except (OSError, TimeoutError, urllib.error.URLError, urllib.error.HTTPError):
                                track = track or {
                                    "filepath": current_path, "cues": [], "duration": duration_sec,
                                    "bpm": 0.0, "waveform": [], "streaming": True,
                                }
                                track["cue_read_failed"] = True
                        if current_path != old_meta and current_path:
                            track_changed = True
                            loaded_changes.append((deck, current_path, track))
                        if (
                            self.on_track_loaded
                            and self.cfg.get("vdj_auto_turbo", False)
                            and current_path
                            and os.path.isfile(current_path)
                            and track is not None
                            and not track.get("cues")
                        ):
                            attempt_key = (int(deck), track_identity(current_path))
                            last_attempt = float(
                                self.last_auto_turbo_attempts.get(attempt_key, 0.0)
                            )
                            if time.monotonic() - last_attempt >= 30.0:
                                self.last_auto_turbo_attempts[attempt_key] = time.monotonic()
                                candidate = (deck, current_path, track)
                                if candidate not in loaded_changes:
                                    loaded_changes.append(candidate)
                        meta = (current_path, duration_sec, time.monotonic(), track)
                        metadata[deck] = meta

                    filepath, duration_sec, _, track = meta
                    elapsed_time = self._vdj_query(port, token, f"deck {deck} get_time elapsed")
                    sampled_at = time.monotonic()
                    position_sec = None
                    text = str(elapsed_time).strip()
                    try:
                        if text and not text.startswith("error:"):
                            if ":" in text:
                                parts = [float(part) for part in text.split(":")]
                                position_sec = sum(part * (60 ** idx) for idx, part in enumerate(reversed(parts)))
                            else:
                                position_sec = float(text) / 1000.0
                    except ValueError:
                        pass
                    if position_sec is None:
                        normalized_position = self._vdj_query(port, token, f"deck {deck} get_position")
                        sampled_at = time.monotonic()
                        try:
                            position_text = normalized_position.strip()
                            is_percent = position_text.endswith("%")
                            ratio = float(position_text.rstrip("%"))
                            if is_percent or ratio > 1.0:
                                ratio /= 100.0
                            if 0.0 <= ratio <= 1.0 and duration_sec > 0:
                                position_sec = ratio * duration_sec
                        except ValueError:
                            pass
                    if position_sec is None:
                        elapsed_sec = self._vdj_query(port, token, f"deck {deck} get_time_sec")
                        sampled_at = time.monotonic()
                        try:
                            if not elapsed_sec.startswith("error:"):
                                position_sec = max(0.0, float(elapsed_sec))
                        except ValueError:
                            pass
                    timeline_duration_sec = duration_sec
                    if track is not None:
                        try:
                            file_duration = float(track.get("duration", 0.0) or 0.0)
                            if file_duration > 0:
                                timeline_duration_sec = file_duration
                        except (TypeError, ValueError):
                            pass
                    if position_sec is not None and duration_sec > 0:
                        position_sec = (position_sec / duration_sec) * timeline_duration_sec
                    play_at, playing = play_cache.get(deck, (0.0, True))
                    if sampled_at - play_at >= 0.5:
                        try:
                            playing_text = self._vdj_query(port, token, f"deck {deck} play")
                            queried_playing = playing_text.strip().lower() in ("1", "true", "yes", "on")
                            pending_play = self.pending_play_states.get(deck)
                            if pending_play is not None:
                                desired_playing, requested_at = pending_play
                                if queried_playing == desired_playing or sampled_at - requested_at >= 1.5:
                                    self.pending_play_states.pop(deck, None)
                                    playing = queried_playing
                                else:
                                    playing = desired_playing
                            else:
                                playing = queried_playing
                        except (OSError, urllib.error.URLError):
                            pass
                        play_cache[deck] = (sampled_at, playing)
                    if position_sec is None:
                        position_sec = 0.0

                    old = previous.get(deck)
                    velocity = 0.0
                    if old and old["filepath"] == filepath:
                        elapsed = max(0.0, sampled_at - old["sampled_at"])
                        raw_delta = position_sec - old["position"]
                        if playing and elapsed > 0 and -0.02 <= raw_delta <= elapsed * 2.5:
                            velocity = raw_delta / elapsed
                    elif playing:
                        velocity = 1.0
                    if old is not None and bool(old.get("playing")) != playing:
                        play_changed = True

                    state = {
                        "deck": deck,
                        "filepath": filepath,
                        "position": position_sec,
                        "duration": timeline_duration_sec,
                        "vdj_duration": duration_sec,
                        "velocity": velocity,
                        "playing": playing,
                        "sampled_at": sampled_at,
                        "track": track,
                        "error": "",
                    }
                    previous[deck] = state
                    states.append(state)
                if generation != self.vdj_poll_generation or self.vdj_sync_stop.is_set():
                    break
                self.vdj_states = states
                if track_changed or play_changed:
                    self.after(0, self.draw)
                if self.on_track_loaded and loaded_changes:
                    for deck, filepath, track in loaded_changes:
                        self.after(0, lambda d=deck, path=filepath, loaded_track=track: self.on_track_loaded(d, path, loaded_track))
                for state in states:
                    self._sync_pad_styles_if_needed(state)
                now = time.monotonic()
                if now - last_status_at >= 1.0:
                    last_status_at = now
                    self.after(0, lambda: self.draw_status("VirtualDJ sync connected"))
            except (OSError, TimeoutError, urllib.error.URLError, urllib.error.HTTPError) as exc:
                if self.vdj_sync_stop.is_set():
                    break
                self.after(0, lambda message=str(exc): self.draw_status(f"VirtualDJ sync unavailable: {message}"))
            try:
                configured_poll_hz = max(30, min(60, int(self.vdj_poll_hz_var.get())))
            except (ValueError, tk.TclError):
                configured_poll_hz = 30
            is_scrubbing = self.click_seek_deck is not None or self.seek_preview_position is not None or bool(self.pending_play_states)
            is_playing = any(bool(state.get("playing")) for state in self.vdj_states)
            poll_hz = configured_poll_hz if is_playing or is_scrubbing else 2.0
            remaining = max(0.0, (1.0 / poll_hz) - (time.monotonic() - cycle_started))
            self.vdj_poll_wake.wait(remaining)
            self.vdj_poll_wake.clear()
            if self.vdj_sync_stop.is_set():
                break

    def _display_position(self, state):
        if self.click_seek_deck == state.get("deck") and self.seek_preview_position is not None:
            return self.seek_preview_position
        position = float(state.get("position", 0.0))
        velocity = float(state.get("velocity", 0.0))
        sampled_at = float(state.get("sampled_at", 0.0))
        try:
            poll_hz = max(30, min(60, int(self.vdj_poll_hz_var.get())))
        except (ValueError, tk.TclError):
            poll_hz = 1
        extrapolation_limit = max(0.1, min(0.2, (2.0 / poll_hz) + 0.03))
        extrapolation = min(extrapolation_limit, max(0.0, time.monotonic() - sampled_at)) if sampled_at else 0.0
        duration = float(state.get("duration", 0.0) or 0.0)
        projected = position + (velocity * extrapolation)
        return max(0.0, min(duration, projected)) if duration > 0 else max(0.0, projected)

    def _animation_delay(self):
        return 33

    def _refresh_live_deck_play_buttons(self):
        for deck_id, button in self.live_deck_play_buttons.items():
            state = next(
                (
                    item
                    for item in self.vdj_states
                    if int(item.get("deck", 0)) == int(deck_id)
                ),
                None,
            )
            desired_text = f"Deck {deck_id} · {'PAUSE' if state and state.get('playing') else 'PLAY'}"
            try:
                if button.cget("text") != desired_text:
                    button.configure(text=desired_text)
            except tk.TclError:
                pass

    def _set_phrase_bars(self, phrase_bars):
        phrase_bars = int(phrase_bars)
        self.cfg["vdj_phrase_bars"] = phrase_bars
        for indicator in self.beat_bar_indicators.values():
            indicator.phrase_bars = phrase_bars
            indicator.phrase_bars_var.set(str(phrase_bars))
            indicator._draw()
        save_config(self.cfg)
        self.draw()

    def analyze_current_phrasing(self):
        track = self._trim_action_track()
        if not isinstance(track, dict):
            self.draw_status("Select one deck track before analyzing phrasing")
            return
        filepath = str(track.get("filepath", ""))
        if not filepath or not os.path.isfile(filepath):
            messagebox.showerror(
                "Analyze Phrasing",
                "Phrase analysis requires a readable local audio file. Streaming-only tracks are not supported yet.",
                parent=self,
            )
            return
        self.analyze_phrasing_btn.configure(state="disabled")
        self.draw_status("Analyzing local BPM, beat phase, phrases, and drop boundaries…")

        def finish(error=None, result=None):
            self.analyze_phrasing_btn.configure(state="normal")
            if error is not None:
                messagebox.showerror("Analyze Phrasing", str(error), parent=self)
                self.draw_status(f"Phrase analysis failed: {error}")
                return
            track["phrasing_analysis"] = result
            if not 30.0 <= float(track.get("bpm", 0.0) or 0.0) <= 300.0:
                track["bpm"] = result["bpm"]
            if track.get("grid_anchor") is None:
                track["grid_anchor"] = result["grid_anchor"]
            phrase_bars = int(result.get("phrase_bars", 16))
            self._set_phrase_bars(phrase_bars)
            self.draw()
            alternate = result.get("alternates", [])
            alternate_text = ", ".join(
                f"{item['phrase_bars']} bars ({item['confidence']:.0%})"
                for item in alternate[:2]
            )
            drop_count = len(result.get("drops", []))
            summary = (
                f"Detected {phrase_bars}-bar phrasing at {result['confidence']:.0%} confidence. "
                f"{drop_count} likely transition/drop boundary"
                f"{'s' if drop_count != 1 else ''} found."
            )
            if alternate_text:
                summary += f"\n\nAlternates: {alternate_text}."
            self.draw_status(summary.replace("\n", " "))
            if drop_count and messagebox.askyesno(
                "Phrase Analysis",
                summary + "\n\nAdd the strongest suggested Drop cues now? You can still edit or revert them.",
                parent=self,
            ):
                self._apply_phrasing_drop_cues(track, result)
            else:
                messagebox.showinfo("Phrase Analysis", summary, parent=self)

        def worker():
            try:
                result = analyze_track_phrasing(
                    filepath,
                    bpm=track.get("bpm", 0.0),
                    grid_anchor=track.get("grid_anchor"),
                    cues=track.get("cues", []),
                )
                self.after(0, lambda: finish(result=result))
            except (OSError, RuntimeError, ValueError, TypeError, subprocess.SubprocessError) as exc:
                self.after(0, lambda error=exc: finish(error=error))

        threading.Thread(target=worker, daemon=True).start()

    def _apply_phrasing_drop_cues(self, track, result):
        existing_cues = sorted(track.get("cues", []), key=lambda cue: float(cue[0]))
        beat_seconds = 60.0 / max(30.0, float(result.get("bpm", 120.0)))
        candidates = [
            suggestion
            for suggestion in result.get("drops", [])
            if suggestion.get("label") == "Drop"
            and not any(
                abs(float(cue[0]) - float(suggestion["position"])) < beat_seconds / 2.0
                for cue in existing_cues
            )
        ]
        candidates = candidates[:max(0, 12 - len(existing_cues))]
        if not candidates:
            self.draw_status("Suggested drop boundaries are already covered by existing cues")
            return
        deck = 1 if self.player_mode else (self.selected_cue_deck or next((state.get("deck") for state in self.vdj_states if state.get("track") is track), 1))
        self._begin_cue_edit(deck, track)
        drop_name, drop_default_color = self.cfg.get("cues", {}).get(
            "drop", DEFAULT_CUE_STYLES["drop"]
        )
        additions = []
        for suggestion in candidates[:8]:
            cue_name, cue_color = self._cue_style_for_name(
                drop_name,
                drop_default_color,
                existing_cues + additions,
            )
            additions.append((float(suggestion["position"]), cue_name, cue_color))
        existing_cues.extend(additions)
        track["cues"] = sorted(existing_cues, key=lambda cue: float(cue[0]))
        track["cue_slots"] = list(range(1, len(track["cues"]) + 1))
        track["cue_confidences"] = [
            float(next((item["confidence"] for item in sorted(candidates, key=lambda value: value["position"]) if abs(item["position"] - float(cue[0])) < 0.001), 1.0))
            for cue in track["cues"]
        ]
        track["cue_confidence_sources"] = [
            "phrase-analysis" if any(abs(item["position"] - float(cue[0])) < 0.001 for item in additions) else "existing"
            for cue in track["cues"]
        ]
        track["cue_color_overrides"] = [cue[2] for cue in track["cues"]]
        track["cue_color_override_map"] = dict(track.get("cue_color_override_map", {}))
        for cue in additions:
            track["cue_color_override_map"][f"{float(cue[0]):.6f}|{cue[1].casefold()}"] = cue[2]
        self._refresh_cue_editor_buttons()
        self.draw()
        self.draw_status(f"Added {len(additions)} suggested Drop cue(s); review and Save to commit")

    def _beat_indicator_playback(self, deck_id):
        state = next(
            (
                item
                for item in self.vdj_states
                if int(item.get("deck", 0)) == int(deck_id)
            ),
            None,
        )
        track = state.get("track") if state else None
        if self.player_mode and self.external_playback_state_provider is None:
            position = self._local_player_position()
            playing = bool(self.local_player_playing)
            rate = 1.0 if playing else 0.0
        else:
            position = self._display_position(state) if state else 0.0
            playing = bool(state and state.get("playing"))
            rate = state.get("velocity", 1.0) if state and playing else 0.0
        return (
            position,
            track.get("bpm", 0.0) if isinstance(track, dict) else 0.0,
            track.get("grid_anchor") if isinstance(track, dict) else None,
            playing,
            rate,
        )

    def _refresh_beat_bar_indicators(self):
        for deck_id, indicator in self.beat_bar_indicators.items():
            indicator.set_playback(*self._beat_indicator_playback(deck_id))

    def _animate_playheads(self):
        if not self.winfo_exists():
            return
        waveform_changed = self._attach_completed_waveforms()
        if waveform_changed:
            self.draw()
        if self.audition is not None:
            audition_deck = int(self.audition.get("deck", 0))
            audition_position = None
            if self.player_mode:
                audition_position = self._local_player_position()
            else:
                audition_state = next((state for state in self.vdj_states if int(state.get("deck", 0)) == audition_deck), None)
                if audition_state is not None:
                    audition_position = self._display_position(audition_state)
            audition_seconds = float(self.audition.get("seconds", max(0.0, self.audition.get("end", 0.0) - self.audition.get("start", 0.0))))
            audition_started = float(self.audition.get("started_at", time.monotonic()))
            if not self.audition.get("paused") and time.monotonic() - audition_started >= audition_seconds:
                self.stop_cue_audition()
        self._refresh_live_deck_play_buttons()
        if self.player_mode and self.vdj_states:
            self._tick_local_player()
        if (self.player_mode or self.vdj_sync_var.get()) and self.vdj_states:
            needs_view_redraw = False
            for state in self.vdj_states:
                geometry = self.playhead_geometry.get(state.get("deck"))
                if not geometry:
                    needs_view_redraw = True
                    break
                dynamic_start, dynamic_duration = self._timeline_window(state.get("track"), state)
                if dynamic_duration <= 0:
                    continue
                drift_pixels = (
                    abs(dynamic_start - geometry.get("view_start", dynamic_start))
                    / dynamic_duration
                    * geometry.get("bar_width", 1.0)
                )
                look_ahead_limit = geometry.get("bar_width", 1.0) * 3.0
                if abs(geometry.get("scene_offset", 0.0)) >= look_ahead_limit - 16.0 or drift_pixels >= look_ahead_limit or abs(dynamic_duration - geometry.get("view_duration", dynamic_duration)) > 0.01:
                    needs_view_redraw = True
                    break
            if needs_view_redraw:
                self.draw()
            else:
                self._move_playheads_only()
        self.after(self._animation_delay(), self._animate_playheads)

    def _move_playheads_only(self):
        for state in self.vdj_states:
            deck = state.get("deck")
            geometry = self.playhead_geometry.get(deck)
            if not geometry or geometry["view_duration"] <= 0:
                continue
            view_start = geometry["view_start"]
            view_duration = geometry["view_duration"]
            dynamic_start, dynamic_duration = self._timeline_window(state.get("track"), state)
            if dynamic_duration > 0:
                scene_shift = -(
                    (dynamic_start - view_start) / dynamic_duration
                ) * geometry["bar_width"]
                if abs(scene_shift) >= 0.05:
                    self.canvas.move(f"lane-scene-{deck}", scene_shift, 0)
                    geometry["scene_offset"] = geometry.get("scene_offset", 0.0) + scene_shift
                    if deck in self.phrase_marker_geometry:
                        self.phrase_marker_geometry[deck] = [
                            (marker_time, marker_x + scene_shift, top, bottom)
                            for marker_time, marker_x, top, bottom
                            in self.phrase_marker_geometry[deck]
                        ]
                geometry["view_start"] = dynamic_start
                view_start = dynamic_start
            position = self._display_position(state)
            x = geometry["bar_x0"] + (
                (position - view_start) / view_duration
            ) * geometry["bar_width"]
            x = max(geometry["bar_x0"], min(geometry["bar_x0"] + geometry["bar_width"], x))
            top, bottom = geometry["top"], geometry["bottom"]
            lines = self.canvas.find_withtag(f"playhead-line-{deck}")
            arrows = self.canvas.find_withtag(f"playhead-arrow-{deck}")
            time_backgrounds = self.canvas.find_withtag(f"playhead-time-bg-{deck}")
            time_texts = self.canvas.find_withtag(f"playhead-time-text-{deck}")
            badge_x = max(geometry["bar_x0"] + 25.0, min(geometry["bar_x0"] + geometry["bar_width"] - 25.0, x))
            for item_id in time_backgrounds:
                self.canvas.coords(item_id, badge_x - 25, top - 28, badge_x + 25, top - 15)
            for item_id in time_texts:
                self.canvas.coords(item_id, badge_x, top - 21)
                self.canvas.itemconfig(item_id, text=self._time_text(position))
            for item_id in lines:
                self.canvas.coords(item_id, x, top - 9, x, bottom + 1)
            for item_id in arrows:
                self.canvas.coords(item_id, x - 4, top - 10, x + 4, top - 10, x, top - 5)

    def _attach_completed_waveforms(self):
        changed = False
        tracks = list(self.tracks)
        tracks.extend(state.get("track") for state in self.vdj_states if state.get("track"))
        seen = set()
        for track in tracks:
            filepath = track.get("filepath") if track else None
            if not filepath or filepath in seen or track.get("waveform") is not None:
                continue
            if not os.path.isfile(filepath):
                track["waveform"] = []
                continue
            seen.add(filepath)
            future = prefetch_waveform(filepath)
            if future.done() and not future.cancelled():
                try:
                    track["waveform"] = future.result()
                    changed = True
                except Exception:
                    track["waveform"] = []
        return changed

    def _find_track(self, filepath):
        if not filepath:
            return None
        key = track_identity(filepath)
        track = next(
            (item for item in self.tracks if track_identity(item.get("filepath")) == key),
            None,
        )
        if track is None:
            if key not in self.track_cache:
                self.track_cache[key] = read_vdj_section_track(filepath) if os.path.isfile(filepath) else None
            track = self.track_cache[key]
        if track is not None:
            grid_override = self.grid_anchor_overrides.get(key)
            if grid_override is not None:
                track["grid_anchor"] = grid_override
            if "existing_cues" not in track:
                track["existing_cues"] = [tuple(cue) for cue in track.get("cues", [])]
            if "vdj_source_has_cues" not in track:
                track["vdj_source_has_cues"] = bool(track.get("cues"))
            override = self.cue_overrides.get(key)
            auto_generated = self.cfg.get("vdj_auto_generated", {})
            is_auto_generated = isinstance(auto_generated, dict) and any(
                track_identity(saved_path) == key
                for saved_path in auto_generated
            )
            allow_override = (
                not self.cfg.get("vdj_auto_turbo", False)
                or track.get("vdj_source_has_cues", False)
                or is_auto_generated
            )
            if override is not None and allow_override:
                track["ai_cues"] = [tuple(cue) for cue in override]
                track["cues"] = list(override)
                track["cue_color_overrides"] = [str(cue[2]).upper() for cue in override]
                saved_slots = self.cue_slot_overrides.get(key)
                if saved_slots and len(saved_slots) == len(override):
                    track["cue_slots"] = list(saved_slots)
            track["cues"] = resolve_cue_colors(
                track.get("cues", []), self.cfg.get("cues", {}), self.cfg.get("color_mode", "section")
            )
            if os.path.isfile(track["filepath"]):
                prefetch_waveform(track["filepath"])
        return track

    def toggle_topmost(self):
        if not self.embedded:
            self.attributes("-topmost", bool(self.pin_var.get()))

    def add_track(self, track):
        override_key = track_identity(track["filepath"])
        self.cue_overrides.pop(override_key, None)
        self.cue_slot_overrides.pop(override_key, None)
        self.grid_anchor_overrides.pop(override_key, None)
        auto_generated = self.cfg.get("vdj_auto_generated", {})
        if isinstance(auto_generated, dict):
            for saved_path in list(auto_generated):
                if track_identity(saved_path) == override_key:
                    auto_generated.pop(saved_path, None)
                    save_config(self.cfg)
        stored = self.cfg.get("vdj_cue_overrides", {})
        stored_slots = self.cfg.get("vdj_cue_slots", {})
        stored_grid_anchors = self.cfg.get("vdj_grid_anchor_overrides", {})
        changed = False
        if isinstance(stored, dict):
            for saved_path in list(stored):
                if track_identity(saved_path) == override_key:
                    stored.pop(saved_path, None)
                    changed = True
        if isinstance(stored_slots, dict):
            for saved_path in list(stored_slots):
                if track_identity(saved_path) == override_key:
                    stored_slots.pop(saved_path, None)
                    changed = True
        if isinstance(stored_grid_anchors, dict):
            for saved_path in list(stored_grid_anchors):
                if track_identity(saved_path) == override_key:
                    stored_grid_anchors.pop(saved_path, None)
                    changed = True
        if changed:
            save_config(self.cfg)
        same_path = next((i for i, item in enumerate(self.tracks) if item["filepath"] == track["filepath"]), None)
        if same_path is None:
            self.tracks.append(track)
            self.current_index = len(self.tracks) - 1
        else:
            self.tracks[same_path] = track
            self.current_index = same_path
        self.track_cache[override_key] = track
        if os.path.isfile(track["filepath"]):
            prefetch_waveform(track["filepath"])
        self._refresh_selector()
        if self.player_mode and self.current_index == len(self.tracks) - 1:
            self._load_local_player_track()
        else:
            self.draw()

    def _refresh_selector(self):
        if self.tracks and not (0 <= self.current_index < len(self.tracks)):
            self.current_index = len(self.tracks) - 1

    def select_track(self, index):
        if 0 <= int(index) < len(self.tracks):
            self.current_index = int(index)
            if self.player_mode:
                self._load_local_player_track()
            else:
                self.draw()

    def apply_settings(self, cfg, restart=False):
        self.cfg = cfg
        self.pad_style_syncs.clear()
        for track in self.tracks:
            track["cues"] = resolve_cue_colors(
                track.get("cues", []), cfg.get("cues", {}), cfg.get("color_mode", "section")
            )
        self.deck_split_ratio = max(0.2, min(0.8, float(cfg.get("vdj_split_ratio", 0.5))))
        self.pin_var.set(bool(cfg.get("vdj_topmost", True)))
        if not self.embedded:
            self.attributes("-topmost", self.pin_var.get())
        self.local_player_volume = max(0.0, min(1.0, float(cfg.get("vdj_player_volume", 0.85))))
        self.vdj_sync_var.set(bool(cfg.get("vdj_sync_overlay", False)))
        self.deck_count_var.set(str(max(1, min(4, int(cfg.get("vdj_deck_count", 2))))))
        self.vdj_layout_var.set(cfg.get("vdj_layout", "Stacked"))
        self.vdj_port_var.set(str(cfg.get("vdj_port", 80)))
        self.vdj_token_var.set(str(cfg.get("vdj_bearer", "")))
        self.canvas.configure(bg="#000000" if cfg.get("vdj_readability_mode", "Standard") == "DJ Booth" else THEME["body"])
        self.vdj_fps_var.set(str(cfg.get("vdj_fps", 60)))
        self.vdj_poll_hz_var.set(str(max(30, min(60, int(cfg.get("vdj_poll_hz", 60))))))
        opacity_levels = cfg.get("vdj_opacity_levels", {})
        if not isinstance(opacity_levels, dict):
            opacity_levels = {}
        opacity_key = str(self.deck_filter if self.deck_filter is not None else 1)
        self.set_opacity(opacity_levels.get(opacity_key, cfg.get("vdj_opacity", 100.0)), save=False)
        if restart:
            self.vdj_sync_stop.set()
            self.configure_vdj_sync(start_polling=True)
        else:
            self.draw()

    def draw_status(self, text):
        self.title_status = str(text)
        if self.player_mode and hasattr(self, "audition_compare_var"):
            self.audition_compare_var.set(self.title_status)
        self._update_window_title()

    def _update_window_title(self):
        filepath = ""
        active_track = None
        if self.player_mode:
            if self.vdj_states:
                filepath = self.vdj_states[0].get("filepath", "")
                active_track = self.vdj_states[0].get("track")
            elif self.tracks and 0 <= self.current_index < len(self.tracks):
                active_track = self.tracks[self.current_index]
                filepath = active_track.get("filepath", "")
            if str(self.cue_editor_role).startswith("transition-"):
                base = f"AI DJ Deck {str(self.cue_editor_role).rsplit('-', 1)[-1].upper()} Cue Player"
            else:
                base = "AI DJ Cue Player"
        elif self.deck_filter is not None:
            state = next((item for item in self.vdj_states if item.get("deck") == self.deck_filter), None)
            if state:
                filepath = state.get("filepath", "")
                active_track = state.get("track")
            base = f"AI DJ Deck {self.deck_filter} Section Bar"
        else:
            if self.vdj_sync_var.get() and self.vdj_states:
                base = "AI DJ Multi-Deck Section Bar"
            elif self.tracks and 0 <= self.current_index < len(self.tracks):
                active_track = self.tracks[self.current_index]
                filepath = active_track.get("filepath", "")
                base = "AI DJ Section Bar"
            else:
                base = "AI DJ Section Bar"
        filename = os.path.basename(filepath) if filepath else ""
        title = f"{base} — {filename}" if filename else base
        media_details = _track_bpm_key(active_track)
        if filename and media_details:
            title += f" · {media_details}"
        status = self.title_status.strip()
        if status and (status.startswith("VirtualDJ sync unavailable") or status.startswith("Drag to") or status.startswith("Deck ")):
            title += f" — {status}"
        if title != self.last_title:
            self.last_title = title
            if not self.embedded:
                self.title(title)

    def _lane_bounds(self, index, count):
        width = max(1, self.canvas.winfo_width())
        height = max(1, self.canvas.winfo_height())
        if self.vdj_layout_var.get() == "Side by side" and count > 1:
            columns = 2
            rows = max(1, (count + columns - 1) // columns)
            column = index % columns
            row = index // columns
            split = width * self.deck_split_ratio
            lane_x0 = 0 if column == 0 else split
            lane_x1 = split if column == 0 else width
            return lane_x0, lane_x1, row * height / rows, (row + 1) * height / rows
        lane_height = height / max(1, count)
        return 0, width, index * lane_height, (index + 1) * lane_height

    def _timeline_window(self, item, state):
        total = max(
            float(state.get("duration", 0.0) or 0.0),
            float(item.get("duration", 0.0) or 0.0) if item else 0.0,
            max((float(cue[0]) for cue in item.get("cues", [])), default=0.0) + 0.1 if item else 0.1,
        )
        reference_total = total
        if self.vdj_sync_var.get() and self.deck_filter is None:
            active_totals = [
                float(active.get("duration", 0.0) or 0.0)
                for active in self.vdj_states
                if float(active.get("duration", 0.0) or 0.0) > 0
            ]
            if active_totals:
                reference_total = min(active_totals)
        if state.get("deck") == self.click_seek_deck and self.click_seek_geometry is not None:
            return float(self.click_seek_geometry["view_start"]), float(self.click_seek_geometry["view_duration"])
        levels = self.cfg.get("vdj_zoom_levels", {})
        if not isinstance(levels, dict):
            levels = {}
        zoom = max(1.0, min(8.0, float(levels.get(str(state.get("deck", 1)), 1.0))))
        vdj_duration = float(state.get("vdj_duration", 0.0) or 0.0)
        timeline_rate = total / vdj_duration if vdj_duration > 0 else 1.0
        visible = min(total, (reference_total / zoom) * timeline_rate) if reference_total > 0 and total > 0 else 0.0
        start = max(0.0, min(max(0.0, total - visible), self._display_position(state) - (visible / 2.0)))
        return start, visible

    @staticmethod
    def _vdj_string(value):
        return '"' + str(value).replace('\\', '\\\\').replace('"', '\\"') + '"'

    def _cue_style_for_name(self, name, fallback="#38BDF8", existing_cues=None):
        normalized = str(name).strip().casefold()
        for label, color in self.cfg.get("cues", {}).values():
            if str(label).strip().casefold() == normalized:
                return str(label), str(color).upper()
        clean_name = str(name).strip() or "Cue"
        if existing_cues is not None and self.cfg.get("color_mode", "section") == "section":
            for _position, existing_name, existing_color in existing_cues:
                if str(existing_name).strip().casefold() == normalized:
                    return clean_name, str(existing_color).upper()
            used_colors = {str(color).upper() for _position, _name, color in existing_cues}
            for candidate in PAD_SLOT_COLORS:
                if candidate.upper() not in used_colors:
                    return clean_name, candidate.upper()
        return clean_name, fallback

    def _resolved_track_cues(self, track):
        resolved = resolve_cue_colors(
            track.get("cues", []), self.cfg.get("cues", {}), self.cfg.get("color_mode", "section")
        )
        overrides = track.get("cue_color_overrides", [])
        if isinstance(overrides, list):
            for index, color in enumerate(overrides[:len(resolved)]):
                if isinstance(color, str) and re.fullmatch(r"#[0-9A-Fa-f]{6}", color):
                    position, name, _current = resolved[index]
                    resolved[index] = (position, name, color.upper())
        override_map = track.get("cue_color_override_map", {})
        if isinstance(override_map, dict):
            for index, (position, name, color) in enumerate(resolved):
                key = f"{float(position):.6f}|{str(name).casefold()}"
                mapped_color = override_map.get(key)
                if isinstance(mapped_color, str) and re.fullmatch(r"#[0-9A-Fa-f]{6}", mapped_color):
                    resolved[index] = (position, name, mapped_color.upper())
        return resolved

    def _resolved_track_cues_with_slots(self, track):
        cues = self._resolved_track_cues(track)
        raw_cues = list(track.get("cues", []))
        slots = track.get("cue_slots")
        if isinstance(slots, list) and len(slots) == len(raw_cues):
            ordered_slots = [
                int(slot)
                for _cue, slot in sorted(zip(raw_cues, slots), key=lambda pair: float(pair[0][0]))
                if 1 <= int(slot) <= 12
            ]
            if len(ordered_slots) == len(cues):
                return list(zip(ordered_slots, cues))
        return list(zip(range(1, min(12, len(cues)) + 1), cues[:12]))

    def _sync_track_cues_to_vdj(self, deck, track, clear=False):
        port = int(self.vdj_port_var.get())
        token = self.vdj_token_var.get().strip()
        slot_cues = self._resolved_track_cues_with_slots(track)
        occupied_slots = {int(slot) for slot, _cue in slot_cues}
        state = next(
            (item for item in self.vdj_states if int(item.get("deck", 0)) == int(deck)),
            None,
        )
        source_duration = float(
            (state or {}).get("duration", 0.0)
            or track.get("duration", 0.0)
            or 0.0
        )
        if source_duration <= 0:
            raise RuntimeError("VirtualDJ track duration is unavailable; cue slots were not written")
        original_position = float((state or {}).get("position", 0.0) or 0.0)
        restore_ratio = max(0.0, min(1.0, original_position / source_duration))
        used_seek_fallback = False
        try:
            for slot, (position, name, color) in slot_cues:
                positional_command = (
                    f"deck {deck} set_cue {slot} {int(round(float(position) * 1000.0))}ms & "
                    f"deck {deck} cue_name {slot} {self._vdj_string(name)} & "
                    f"deck {deck} cue_color {slot} {self._vdj_string(color)}"
                )
                response = self._vdj_execute(
                    port, token, positional_command
                ).strip().lower()
                if response != "false":
                    continue
                used_seek_fallback = True
                cue_ratio = max(0.0, min(1.0, float(position) / source_duration))
                commands = (
                    f"deck {deck} goto {cue_ratio * 100.0:.6f}%",
                    f"deck {deck} set_cue {slot}",
                    f"deck {deck} cue_name {slot} {self._vdj_string(name)}",
                    f"deck {deck} cue_color {slot} {self._vdj_string(color)}",
                )
                for command in commands:
                    fallback_response = self._vdj_execute(
                        port, token, command
                    ).strip().lower()
                    if fallback_response == "false":
                        raise RuntimeError(f"VirtualDJ rejected cue slot {slot}")
        finally:
            if used_seek_fallback:
                try:
                    self._vdj_execute(
                        port,
                        token,
                        f"deck {deck} goto {restore_ratio * 100.0:.6f}%",
                    )
                except (OSError, RuntimeError, TimeoutError, urllib.error.URLError, urllib.error.HTTPError):
                    pass
        if clear:
            for slot in range(12, 0, -1):
                if slot in occupied_slots:
                    continue
                response = self._vdj_execute(port, token, f"deck {deck} delete_cue {slot}").strip().lower()
                if response == "false":
                    raise RuntimeError(f"VirtualDJ rejected deleting stale cue {slot}")

    def _sync_pad_styles_if_needed(self, state):
        track = state.get("track")
        filepath = str(state.get("filepath") or "")
        if track is None or not filepath or not track.get("cues") or track.get("streaming"):
            return
        if self._cue_edit_key(int(state.get("deck", 0)), track) in self.pending_cue_edits:
            return
        cues = self._resolved_track_cues(track)
        slot_cues = tuple(self._resolved_track_cues_with_slots(track))
        signature = (
            self.cfg.get("color_mode", "section"),
            slot_cues,
            tuple((key, tuple(style)) for key, style in self.cfg.get("cues", {}).items()),
        )
        sync_key = (int(state.get("deck", 0)), track_identity(filepath))
        if self.pad_style_syncs.get(sync_key) == signature:
            return
        self.pad_style_syncs[sync_key] = signature
        track["cues"] = list(cues)
        deck = int(state.get("deck", 0))
        port = int(self.vdj_port_var.get())
        token = self.vdj_token_var.get().strip()

        def commit():
            try:
                if track.get("cue_slot_reindex"):
                    self._sync_track_cues_to_vdj(deck, track, clear=True)
                    track["cue_slot_reindex"] = False
                    return
                commands = [
                    f"deck {deck} cue_name {slot} {self._vdj_string(name)} & "
                    f"deck {deck} cue_color {slot} {self._vdj_string(color)}"
                    for slot, (_position, name, color) in self._resolved_track_cues_with_slots(track)
                ]
                if commands:
                    self._vdj_execute(port, token, " & ".join(commands))
            except (OSError, RuntimeError, TimeoutError, urllib.error.URLError, urllib.error.HTTPError):
                self.pad_style_syncs.pop(sync_key, None)

        self.cue_sync_pool.submit(commit)

    def _store_cue_override(self, filepath, cues, cue_slots=None, preserve_colors=False):
        key = track_identity(filepath)
        normalized = [
            (float(cue[0]), str(cue[1]), str(cue[2]).upper())
            for cue in cues
        ] if preserve_colors else list(resolve_cue_colors(
            cues, self.cfg.get("cues", {}), self.cfg.get("color_mode", "section")
        ))
        self.cue_overrides[key] = normalized
        stored = self.cfg.get("vdj_cue_overrides")
        if not isinstance(stored, dict):
            stored = {}
            self.cfg["vdj_cue_overrides"] = stored
        stored[str(filepath)] = [list(cue) for cue in normalized]
        if cue_slots and len(cue_slots) == len(normalized):
            self.cue_slot_overrides[key] = list(cue_slots)
            stored_slot_map = self.cfg.get("vdj_cue_slots")
            if not isinstance(stored_slot_map, dict):
                stored_slot_map = {}
                self.cfg["vdj_cue_slots"] = stored_slot_map
            stored_slot_map[str(filepath)] = list(cue_slots)
        save_config(self.cfg)
        if self.on_cues_changed is not None:
            self.on_cues_changed(str(filepath), list(normalized), list(cue_slots) if cue_slots else [])
        return normalized

    @staticmethod
    def _cue_edit_key(deck, track):
        return f"{int(deck)}:{track_identity(track.get('filepath'))}"

    def _store_grid_anchor_override(self, filepath, grid_anchor):
        key = track_identity(filepath)
        anchor = float(grid_anchor)
        self.grid_anchor_overrides[key] = anchor
        stored = self.cfg.get("vdj_grid_anchor_overrides")
        if not isinstance(stored, dict):
            stored = {}
            self.cfg["vdj_grid_anchor_overrides"] = stored
        stored[str(filepath)] = anchor
        save_config(self.cfg)

    def _begin_cue_edit(self, deck, track):
        key = self._cue_edit_key(deck, track)
        if key not in self.cue_edit_originals:
            self.cue_edit_originals[key] = {
                "deck": int(deck), "track": track, "clear": False,
                "grid_anchor_changed": False,
                "original_grid_anchor": track.get("grid_anchor"),
                "original_cues": [tuple(cue) for cue in track.get("cues", [])],
                "original_slots": list(track.get("cue_slots", [])),
                "original_color_overrides": list(track.get("cue_color_overrides", [])),
                "original_color_override_map": dict(track.get("cue_color_override_map", {})),
                "original_confidences": list(track.get("cue_confidences", [])),
                "original_confidence_sources": list(track.get("cue_confidence_sources", [])),
            }

    @staticmethod
    def _cue_validation_errors(track):
        cues = sorted([tuple(cue) for cue in track.get("cues", [])], key=lambda cue: float(cue[0]))
        errors = []
        for index in range(1, len(cues)):
            gap = float(cues[index][0]) - float(cues[index - 1][0])
            if gap < 0.025:
                errors.append(f"Cues {index} and {index + 1} overlap by less than 25 ms")
        slots = [int(slot) for slot in track.get("cue_slots", []) if str(slot).isdigit()]
        duplicates = sorted({slot for slot in slots if slots.count(slot) > 1})
        if duplicates:
            errors.append("Duplicate cue slot(s): " + ", ".join(map(str, duplicates)))
        return errors

    def _refresh_cue_editor_buttons(self):
        pending = bool(self.pending_cue_edits)
        self.cue_save_btn.config(state="normal" if pending else "disabled")
        self.cue_revert_btn.config(state="normal" if pending else "disabled")
        if pending:
            self.cue_edit_status_var.set(f"{len(self.pending_cue_edits)} pending cue edit transaction(s) · Ctrl+S save · Ctrl+Z revert")
        elif self.selected_cue_index is not None:
            self.cue_edit_status_var.set("Arrow keys nudge selected cue · Shift = 100 ms · Ctrl = 1 s")
        else:
            self.cue_edit_status_var.set("Select a cue to edit")

    def _toggle_cue_insert_side(self):
        insert_left = not bool(self.cue_insert_right_var.get())
        self.cfg["vdj_cue_insert_left"] = insert_left
        self.cue_insert_side_switch.configure(
            text="Cue Add: Right" if self.cue_insert_right_var.get() else "Cue Add: Left"
        )
        save_config(self.cfg)

    def _trim_action_track(self):
        if self.player_mode:
            track = self.vdj_states[0].get("track") if self.vdj_states else None
            if isinstance(track, dict):
                return track
            if self.tracks and 0 <= self.current_index < len(self.tracks):
                return self.tracks[self.current_index]
            return None
        selected_deck = self.selected_cue_deck
        if selected_deck is not None:
            state = next(
                (item for item in self.vdj_states if int(item.get("deck", 0)) == int(selected_deck)),
                None,
            )
            if isinstance((state or {}).get("track"), dict):
                return state["track"]
        available = [state.get("track") for state in self.vdj_states if isinstance(state.get("track"), dict)]
        return available[0] if len(available) == 1 else None

    def remove_leading_trim(self):
        if self.pending_cue_edits and not self.save_pending_cue_edits():
            return
        track = self._trim_action_track()
        if not isinstance(track, dict):
            self.draw_status("Select a deck cue before removing its leading trim")
            return
        source = str(track.get("filepath", ""))
        if not source or not os.path.isfile(source):
            messagebox.showerror(
                "Remove Trim",
                "A readable local audio file is required. Streaming or offline-only VirtualDJ tracks cannot be trimmed here.",
                parent=self,
            )
            return
        trim_name = str(self.cfg.get("cues", {}).get("trim", DEFAULT_CUE_STYLES["trim"])[0]).strip()
        slot_cues = self._resolved_track_cues_with_slots(track)
        trim_entry = next(
            (
                (slot, cue)
                for slot, cue in slot_cues
                if str(cue[1]).strip().casefold() in {trim_name.casefold(), "trim"}
            ),
            None,
        )
        if trim_entry is None:
            messagebox.showerror("Remove Trim", "This track does not contain a Trim cue.", parent=self)
            return
        trim_seconds = max(0.0, float(trim_entry[1][0]))
        if trim_seconds < 0.001:
            messagebox.showinfo("Remove Trim", "The Trim cue is already at the start of this track.", parent=self)
            return
        extension = os.path.splitext(source)[1]
        stem = os.path.splitext(os.path.basename(source))[0]
        destination = filedialog.asksaveasfilename(
            parent=self,
            title="Save Track Without Leading Trim",
            initialdir=os.path.dirname(source),
            initialfile=f"{stem}_trimmed{extension}",
            defaultextension=extension,
            filetypes=[("Audio file", f"*{extension}"), ("All files", "*.*")],
        )
        if not destination:
            return
        if os.path.normcase(os.path.abspath(source)) == os.path.normcase(os.path.abspath(destination)):
            messagebox.showerror("Remove Trim", "Choose a different filename; the original audio is kept unchanged.", parent=self)
            return
        if not messagebox.askyesno(
            "Remove Trim",
            f"Remove {self._time_text(trim_seconds)} from the start and save a new file?\n\n"
            f"Original: {os.path.basename(source)}\n"
            f"New file: {os.path.basename(destination)}",
            parent=self,
        ):
            return
        new_cues = _shift_cues_after_trim(
            [cue for _slot, cue in slot_cues],
            trim_seconds,
        )
        kept_slots = [
            slot
            for slot, cue in slot_cues
            if float(cue[0]) + 0.000001 >= trim_seconds
        ]
        shifted_grid_anchor = _shift_grid_anchor_after_trim(
            track.get("grid_anchor"), trim_seconds, track.get("bpm", 0.0)
        )
        new_track = dict(track)
        new_track.update({
            "filepath": os.path.normpath(destination),
            "cues": new_cues,
            "existing_cues": list(new_cues),
            "cue_slots": kept_slots,
            "cue_confidences": [],
            "cue_confidence_sources": [],
            "cue_color_overrides": [],
            "cue_color_override_map": {},
            "grid_anchor": shifted_grid_anchor,
            "duration": max(0.0, float(track.get("duration", 0.0) or 0.0) - trim_seconds),
            "waveform": None,
            "player_db_dirty": False,
            "trimmed_from": source,
            "removed_trim_seconds": trim_seconds,
        })
        for cue_field in ("ai_cues", "existing_cues"):
            new_track[cue_field] = _shift_cues_after_trim(track.get(cue_field, []), trim_seconds)
        new_track["existing_cues"] = list(new_cues)
        self.remove_trim_btn.configure(state="disabled")
        self.draw_status(f"Removing {self._time_text(trim_seconds)} of leading audio…")

        def finish(error=None, metadata=None):
            self.remove_trim_btn.configure(state="normal")
            if error is not None:
                messagebox.showerror("Remove Trim", str(error), parent=self)
                self.draw_status(f"Trim removal failed: {error}")
                return
            if isinstance(metadata, dict):
                new_track.update(metadata)
                new_track["filepath"] = os.path.normpath(destination)
                new_track["cues"] = list(new_cues)
                new_track["existing_cues"] = list(new_cues)
                new_track["cue_slots"] = kept_slots
                new_track["grid_anchor"] = shifted_grid_anchor
                if metadata.get("duration"):
                    new_track["duration"] = float(metadata["duration"])
            if self.player_mode:
                existing = next(
                    (
                        index
                        for index, item in enumerate(self.tracks)
                        if track_identity(item.get("filepath")) == track_identity(destination)
                    ),
                    None,
                )
                if existing is None:
                    self.tracks.append(new_track)
                    self.current_index = len(self.tracks) - 1
                else:
                    self.tracks[existing] = new_track
                    self.current_index = existing
                self.track_cache[track_identity(destination)] = new_track
                prefetch_waveform(destination)
                self._load_local_player_track()
            self.draw()
            message = f"Saved {os.path.basename(destination)} with {self._time_text(trim_seconds)} removed. Original unchanged."
            self.draw_status(message)
            messagebox.showinfo("Remove Trim", message, parent=self)

        def worker():
            try:
                _trim_audio_file(source, destination, trim_seconds, new_cues)
                metadata = get_audio_meta(destination)
                self.after(0, lambda: finish(metadata=metadata))
            except (OSError, RuntimeError, ValueError, TypeError, subprocess.SubprocessError) as exc:
                self.after(0, lambda error=exc: finish(error=error))

        threading.Thread(target=worker, daemon=True).start()

    def save_pending_cue_edits(self):
        if not self.pending_cue_edits:
            return True
        warning_messages = []
        for pending in self.pending_cue_edits.values():
            errors = self._cue_validation_errors(pending["track"])
            if errors:
                messagebox.showerror("Cue Validation", "\n".join(errors), parent=self)
                self.draw_status("Cue save blocked by overlap/slot validation")
                return False
            track = pending["track"]
            health = assess_cue_health(
                track.get("cues", []), track.get("cue_slots", []), track.get("cue_confidences", []),
                track.get("bpm", 0.0), track.get("grid_anchor"), self.cfg.get("cues", DEFAULT_CUE_STYLES),
            )
            if health["status"] == "ERROR":
                messagebox.showerror("Cue Health Check", "\n".join(item["message"] for item in health["findings"] if item["severity"] == "ERROR"), parent=self)
                self.draw_status("Cue save blocked by health errors")
                return False
            warning_messages.extend(item["message"] for item in health["findings"] if item["severity"] == "WARN")
        if warning_messages and not messagebox.askyesno(
            "Cue Health Warnings",
            "Save these cue edits despite the warnings?\n\n" + "\n".join(warning_messages[:8]),
            parent=self,
        ):
            return False
        try:
            for key, pending in list(self.pending_cue_edits.items()):
                deck = pending["deck"]
                track = pending["track"]
                if pending.get("grid_anchor_changed") and track.get("grid_anchor") is not None:
                    self._store_grid_anchor_override(track.get("filepath", ""), track["grid_anchor"])
                if self.player_mode or not self.vdj_sync_var.get():
                    track["player_db_dirty"] = True
                    if not self._flush_track_edits_to_database(track):
                        return False
                else:
                    snapshot = self._resolved_track_cues(track)
                    state = next((item for item in self.vdj_states if int(item.get("deck", 0)) == int(deck)), None)
                    if state is None or track_identity(state.get("filepath")) != track_identity(track.get("filepath")):
                        raise RuntimeError(f"Deck {deck} changed tracks; cue edits were not saved")
                    sync_track = {"cues": snapshot, "cue_slots": list(track.get("cue_slots", [])), "filepath": track.get("filepath", "")}
                    self._sync_track_cues_to_vdj(deck, sync_track, clear=pending.get("clear", True))
                self.pending_cue_edits.pop(key, None)
                self.cue_edit_originals.pop(key, None)
        except (OSError, RuntimeError, TimeoutError, urllib.error.URLError, urllib.error.HTTPError) as exc:
            messagebox.showerror("Save Cue Edits", str(exc), parent=self)
            self.draw_status(f"Cue save failed: {exc}")
            return False
        self._refresh_cue_editor_buttons()
        self.draw()
        self.draw_status("Cue and beat-grid edits saved")
        return True

    def revert_pending_cue_edits(self):
        if not self.pending_cue_edits:
            return
        for pending in list(self.pending_cue_edits.values()):
            track = pending["track"]
            track["grid_anchor"] = pending.get("original_grid_anchor")
            track["cues"] = [tuple(cue) for cue in pending["original_cues"]]
            track["cue_slots"] = list(pending["original_slots"])
            track["cue_color_overrides"] = list(pending["original_color_overrides"])
            track["cue_color_override_map"] = dict(pending["original_color_override_map"])
            track["cue_confidences"] = list(pending["original_confidences"])
            track["cue_confidence_sources"] = list(pending["original_confidence_sources"])
            filepath = track.get("filepath")
            if filepath:
                self._store_cue_override(filepath, self._resolved_track_cues(track), track.get("cue_slots"), preserve_colors=True)
        self.pending_cue_edits.clear()
        self.cue_edit_originals.clear()
        self._refresh_cue_editor_buttons()
        self.draw()
        self.draw_status("Cue edits reverted")

    def _queue_cue_sync(self, deck, track, clear=False, defer=True):
        slot_cues = self._resolved_track_cues_with_slots(track)
        snapshot = {
            "cues": [cue for _slot, cue in slot_cues],
            "cue_slots": [slot for slot, _cue in slot_cues],
            "source_id": str(track.get("filepath", "")),
        }
        track["cues"] = list(snapshot["cues"])
        track["cue_slots"] = list(snapshot["cue_slots"])
        filepath = track.get("filepath")
        if filepath:
            snapshot["cues"] = self._store_cue_override(filepath, snapshot["cues"], snapshot["cue_slots"], preserve_colors=True)
        if defer:
            key = self._cue_edit_key(deck, track)
            self._begin_cue_edit(deck, track)
            self.pending_cue_edits[key] = self.cue_edit_originals[key]
            self.pending_cue_edits[key]["clear"] = clear or self.pending_cue_edits[key].get("clear", False)
            self._refresh_cue_editor_buttons()
            self.draw()
            self.draw_status("Cue edits pending — click Save to synchronize")
            return
        if self.player_mode:
            track["player_db_dirty"] = True
            self.draw()
            self.draw_status("Player cues saved")
            return

        def commit():
            try:
                state = next((item for item in self.vdj_states if int(item.get("deck", 0)) == int(deck)), None)
                if state is None or track_identity(state.get("filepath")) != track_identity(snapshot.get("source_id")):
                    self.after(0, lambda: self.draw_status(f"Deck {deck} changed tracks; cue write cancelled"))
                    return
                self._sync_track_cues_to_vdj(deck, snapshot, clear=clear)
                self.after(0, lambda: self.draw_status(f"Deck {deck} cues synchronized"))
            except (OSError, RuntimeError, TimeoutError, urllib.error.URLError, urllib.error.HTTPError) as exc:
                self.after(0, lambda message=str(exc): self.draw_status(f"Cue update failed: {message}"))

        self.cue_sync_pool.submit(commit)

    def _audition_cues(self, track):
        source = self.audition_source_var.get()
        if source == "AI":
            cues = track.get("ai_cues", [])
        elif source == "Existing VDJ":
            cues = track.get("existing_cues", [])
        else:
            cues = track.get("cues", [])
        return sorted([tuple(cue) for cue in cues], key=lambda cue: float(cue[0]))

    def _audition_track_context(self):
        if self.player_mode and self.vdj_states:
            state = self.vdj_states[0]
            track = state.get("track")
            if track:
                return int(state.get("deck", 1)), state, track
        if self.vdj_sync_var.get() and self.vdj_states:
            deck = self.selected_cue_deck if self.selected_cue_deck is not None else int(self.vdj_states[0].get("deck", 1))
            state = next((item for item in self.vdj_states if int(item.get("deck", 0)) == int(deck)), None)
            track = state.get("track") if state else None
            if state and track:
                return deck, state, track
        if self.tracks:
            track = self.tracks[self.current_index]
            return 0, {"deck": 0, "track": track, "duration": track.get("duration", 0), "filepath": track.get("filepath", "")}, track
        return None, None, None

    def step_audition_cue(self, direction):
        deck, state, track = self._audition_track_context()
        if not track:
            self.audition_compare_var.set("Load a track first")
            return
        cues = self._audition_cues(track)
        if not cues:
            self.audition_compare_var.set(f"No cues in {self.audition_source_var.get()} set")
            return
        index = self.selected_cue_index if self.selected_cue_index is not None else 0
        index = max(0, min(len(cues) - 1, index + int(direction)))
        self.selected_cue_deck = deck
        self.selected_cue_index = index
        cue = cues[index]
        self.audition_compare_var.set(self._audition_compare_text(track, cue, index))
        self.draw()
        if self.audition is not None:
            self.start_cue_audition()

    @staticmethod
    def _nearest_named_cue(cues, target, index):
        if index < len(cues):
            candidate = cues[index]
            if str(candidate[1]).casefold() == str(target[1]).casefold():
                return candidate
        matches = [cue for cue in cues if str(cue[1]).casefold() == str(target[1]).casefold()]
        return min(matches, key=lambda cue: abs(float(cue[0]) - float(target[0]))) if matches else (cues[index] if index < len(cues) else None)

    def _audition_compare_text(self, track, cue, index):
        ai = sorted(track.get("ai_cues", []), key=lambda item: float(item[0]))
        existing = sorted(track.get("existing_cues", []), key=lambda item: float(item[0]))
        if not ai and not existing:
            return f"{cue[1]} · {self._time_text(cue[0])} · no AI or Existing VDJ cue sets available"
        if not ai:
            return f"{cue[1]} · {self._time_text(cue[0])} · AI cues unavailable — run a cue scan"
        if not existing:
            return f"{cue[1]} · {self._time_text(cue[0])} · no Existing VDJ cues found in database.xml"
        ai_cue = self._nearest_named_cue(ai, cue, index)
        existing_cue = self._nearest_named_cue(existing, cue, index)
        if ai_cue is None or existing_cue is None:
            return f"{cue[1]} · {self._time_text(cue[0])}"
        delta = float(ai_cue[0]) - float(existing_cue[0])
        return f"{cue[1]} · AI {self._time_text(ai_cue[0])} · Existing {self._time_text(existing_cue[0])} · Δ {delta:+.2f}s"

    def start_cue_audition(self):
        deck, state, track = self._audition_track_context()
        if not state or not track:
            self.audition_compare_var.set("Load a track before starting cue audition")
            self.draw_status("Cue audition needs a loaded track")
            return
        cues = self._audition_cues(track)
        if not cues:
            self.audition_compare_var.set(f"No cues in {self.audition_source_var.get()} set")
            return
        index = self.selected_cue_index if self.selected_cue_index is not None else 0
        index = max(0, min(len(cues) - 1, index))
        self.selected_cue_deck = deck
        self.selected_cue_index = index
        cue = cues[index]
        seconds = float(str(self.audition_window_var.get()).rstrip("s"))
        half = seconds / 2.0
        center = float(cue[0])
        start = max(0.0, center - half)
        duration = float(state.get("duration", 0.0) or track.get("duration", start + seconds) or start + seconds)
        end = min(duration, center + half)
        self.audition = {
            "deck": deck,
            "start": start,
            "end": end,
            "index": index,
            "cue": cue,
            "seconds": seconds,
            "started_at": time.monotonic(),
            "paused": False,
            "local": False,
            "track": track,
        }
        self.audition_compare_var.set(self._audition_compare_text(track, cue, index) + f" · {seconds:.0f}s preview")
        filepath = str(track.get("filepath", state.get("filepath", "")))
        use_local_audio = self.player_mode or deck == 0 or (filepath and os.path.isfile(filepath))
        if use_local_audio:
            try:
                self._start_local_playback_at(track, start)
                self.local_play_start_position = start
                self.local_play_started_at = time.monotonic()
                self.local_player_playing = True
                self.audition["local"] = True
                if state is not None:
                    state["position"] = start
                    state["sampled_at"] = time.monotonic()
                self.draw()
            except (OSError, RuntimeError) as exc:
                if deck > 0:
                    self.audition["local"] = False
                    self.draw_status(f"Local cue audition unavailable ({exc}); trying VirtualDJ")
                    threading.Thread(
                        target=self._audition_vdj_seek_and_play,
                        args=(deck, start),
                        daemon=True,
                    ).start()
                else:
                    self.audition = None
                    self.audition_compare_var.set(f"Cue audition failed: {exc}")
                    self.draw_status(f"Cue audition failed: {exc}")
                    return
        else:
            threading.Thread(target=self._audition_vdj_seek_and_play, args=(deck, start), daemon=True).start()

    def toggle_cue_audition_playback(self):
        if self.audition is None:
            self.start_cue_audition()
            return
        audition = self.audition
        deck = int(audition.get("deck", 0))
        paused = bool(audition.get("paused"))
        if not paused:
            elapsed = max(0.0, time.monotonic() - float(audition.get("started_at", time.monotonic())))
            audition["remaining"] = max(0.1, float(audition.get("seconds", 0.0)) - elapsed)
            audition["paused"] = True
            if audition.get("local"):
                self._stop_local_playback()
            else:
                state = next((item for item in self.vdj_states if int(item.get("deck", 0)) == deck), None)
                if state is not None and state.get("playing"):
                    self._toggle_vdj_deck(deck)
            self.audition_compare_var.set("Cue audition paused")
            return
        remaining = max(0.1, float(audition.get("remaining", audition.get("seconds", 0.1))))
        if audition.get("local"):
            self._start_local_playback_at(audition.get("track"), self._local_player_position())
            self.local_player_playing = True
        else:
            state = next((item for item in self.vdj_states if int(item.get("deck", 0)) == deck), None)
            if state is not None and not state.get("playing"):
                self._toggle_vdj_deck(deck)
        audition["started_at"] = time.monotonic()
        audition["seconds"] = remaining
        audition["paused"] = False
        self.audition_compare_var.set(f"Cue audition resumed · {remaining:.1f}s remaining")

    def _audition_vdj_seek_and_play(self, deck, position):
        try:
            port = int(self.vdj_port_var.get())
            token = self.vdj_token_var.get().strip()
            state = next(
                (item for item in self.vdj_states if int(item.get("deck", 0)) == int(deck)),
                None,
            )
            if state is None:
                raise RuntimeError(f"VirtualDJ deck {deck} is no longer available")
            duration = float(state.get("duration", 0.0) or 0.0)
            if duration <= 0:
                raise RuntimeError(f"VirtualDJ deck {deck} has no usable track duration")
            ratio = max(0.0, min(1.0, float(position) / duration))
            seek_response = self._vdj_execute(
                port, token, f"deck {deck} goto {ratio * 100.0:.6f}%"
            ).strip().lower()
            if seek_response == "false":
                raise RuntimeError("VirtualDJ rejected the audition seek")
            play_response = self._vdj_execute(port, token, f"deck {deck} play").strip().lower()
            if play_response == "false":
                raise RuntimeError("VirtualDJ rejected the audition play command")
            now = time.monotonic()
            state["position"] = float(position)
            state["playing"] = True
            state["velocity"] = 1.0
            state["sampled_at"] = now
            self.pending_play_states[deck] = (True, now)
            self.vdj_poll_wake.set()
            self.after(0, self.draw)
        except (OSError, RuntimeError, TimeoutError, urllib.error.URLError, urllib.error.HTTPError) as exc:
            message = str(exc)

            def report_failure():
                self.audition = None
                self.audition_compare_var.set(f"Cue audition failed: {message}")
                self.draw_status(f"Cue audition failed: {message}")
                self.draw()

            self.after(0, report_failure)

    def stop_cue_audition(self):
        if self.audition is None:
            return
        deck = int(self.audition.get("deck", 0))
        if self.audition.get("local"):
            self._stop_local_playback()
        elif deck > 0:
            port = int(self.vdj_port_var.get())
            token = self.vdj_token_var.get().strip()
            threading.Thread(target=lambda: self._vdj_execute(port, token, f"deck {deck} pause"), daemon=True).start()
        self.audition = None
        self.audition_compare_var.set("Audition stopped")

    def _selected_cue_context(self):
        if self.selected_cue_deck is None or self.selected_cue_index is None:
            return None
        state = next((item for item in self.vdj_states if item.get("deck") == self.selected_cue_deck), None)
        if self.selected_cue_deck == 0 and not self.vdj_sync_var.get() and self.tracks:
            track = self.tracks[self.current_index]
            state = {"deck": 0, "track": track, "duration": float(track.get("duration", 0.0) or 0.0), "filepath": track.get("filepath", "")}
        track = state.get("track") if state else None
        cues = self._resolved_track_cues(track) if track else []
        if track is None or not 0 <= self.selected_cue_index < len(cues):
            return None
        return state, track, cues

    @staticmethod
    def _mark_cue_manual(track, index):
        count = len(track.get("cues", []))
        confidence_values = (list(track.get("cue_confidences", [])) + [None] * count)[:count]
        confidence_sources = (list(track.get("cue_confidence_sources", [])) + ["unknown"] * count)[:count]
        if 0 <= index < count:
            confidence_values[index] = 1.0
            confidence_sources[index] = "manual"
        track["cue_confidences"] = confidence_values
        track["cue_confidence_sources"] = confidence_sources

    def nudge_selected_cue(self, delta):
        context = self._selected_cue_context()
        if context is None:
            self.draw_status("Click a cue marker before using keyboard nudging")
            return
        state, track, cues = context
        index = self.selected_cue_index
        self._begin_cue_edit(state["deck"], track)
        previous = float(cues[index - 1][0]) + 0.025 if index > 0 else 0.0
        following = float(cues[index + 1][0]) - 0.025 if index + 1 < len(cues) else float(state.get("duration", 0.0) or track.get("duration", 0.0) or cues[index][0] + 1.0)
        position = max(previous, min(following, float(cues[index][0]) + float(delta)))
        if self.cfg.get("vdj_snap_cue_edits", False):
            bpm = float(track.get("bpm", 0.0) or 0.0)
            anchor = track.get("grid_anchor")
            if 30.0 <= bpm <= 300.0 and anchor is not None:
                beat = 60.0 / bpm
                position = float(anchor) + round((position - float(anchor)) / beat) * beat
                position = max(previous, min(following, position))
        cue = cues[index]
        cues[index] = (position, cue[1], cue[2])
        track["cues"] = cues
        self._mark_cue_manual(track, index)
        self.draw()
        self._refresh_cue_editor_buttons()
        self.canvas.focus_set()
        self._queue_cue_sync(state["deck"], track, clear=False)

    def pick_selected_cue_color(self):
        context = self._selected_cue_context()
        if context is None:
            messagebox.showinfo("Cue Color", "Select a cue marker first.", parent=self)
            return
        state, track, cues = context
        index = self.selected_cue_index
        chosen = choose_rgb_color(self, initial=cues[index][2], title=f"Choose Color for {cues[index][1]}")
        if not chosen:
            return
        self._begin_cue_edit(state["deck"], track)
        overrides = list(track.get("cue_color_overrides", []))
        if len(overrides) != len(cues):
            overrides = [None] * len(cues)
        overrides[index] = chosen.upper()
        track["cue_color_overrides"] = overrides
        cue = cues[index]
        override_map = dict(track.get("cue_color_override_map", {}))
        override_map[f"{float(cue[0]):.6f}|{str(cue[1]).casefold()}"] = chosen.upper()
        track["cue_color_override_map"] = override_map
        cues[index] = (cue[0], cue[1], chosen.upper())
        track["cues"] = cues
        self._mark_cue_manual(track, index)
        self._queue_cue_sync(state["deck"], track, clear=False)

        def repaint_selected_color():
            if not self.winfo_exists():
                return
            self.draw()
            marker_tag = f"cue-marker-{state['deck']}-{index}"
            self.canvas.itemconfigure(marker_tag, fill=chosen.upper())

        self.after_idle(repaint_selected_color)
        self.after(50, repaint_selected_color)
        self._refresh_cue_editor_buttons()
        self.canvas.focus_set()

    def reassign_selected_cue_slot(self):
        context = self._selected_cue_context()
        if context is None:
            messagebox.showinfo("Cue Slot", "Select a cue marker first.", parent=self)
            return
        state, track, cues = context
        index = self.selected_cue_index
        slot_cues = self._resolved_track_cues_with_slots(track)
        current_slots = [int(slot) for slot, _cue in slot_cues]
        current = current_slots[index] if index < len(current_slots) else index + 1
        chosen = simpledialog.askinteger("Cue Slot", "Assign pad slot (1-12):", initialvalue=current, minvalue=1, maxvalue=12, parent=self)
        if chosen is None or chosen == current:
            return
        if chosen in current_slots and current_slots.index(chosen) != index:
            messagebox.showwarning("Cue Slot", f"Cue slot {chosen} is already used.", parent=self)
            return
        self._begin_cue_edit(state["deck"], track)
        current_slots[index] = chosen
        track["cue_slots"] = current_slots
        self._queue_cue_sync(state["deck"], track, clear=True)

    def _state_at_pointer(self, event):
        for index, state in enumerate(self.vdj_states):
            x0, x1, y0, y1 = self._lane_bounds(index, len(self.vdj_states))
            if x0 <= event.x <= x1 and y0 <= event.y <= y1:
                return state, index, x0, x1, y0, y1
        if self.tracks and not self.vdj_sync_var.get() and not self.player_mode:
            track = self.tracks[self.current_index]
            state = {
                "deck": 0, "track": track, "filepath": track.get("filepath", ""),
                "duration": float(track.get("duration", 0.0) or 0.0), "position": 0.0, "playing": False,
            }
            return state, 0, 0, self.canvas.winfo_width(), 0, self.canvas.winfo_height()
        return None

    def _deck_control_at_pointer(self, event):
        for item_id in self.canvas.find_overlapping(event.x, event.y, event.x, event.y):
            for tag in self.canvas.gettags(item_id):
                match = re.match(r"^deck-control-(-?\d+)$", tag)
                if match:
                    return int(match.group(1))
        return None

    def _cue_label_at_pointer(self, event):
        items = self.canvas.find_overlapping(event.x, event.y, event.x, event.y)
        for item_id in items:
            for tag in self.canvas.gettags(item_id):
                match = re.match(r"^cue-label-(-?\d+)-(-?\d+)$", tag)
                if match:
                    deck, index = int(match.group(1)), int(match.group(2))
                    if deck > 0 and index >= 0:
                        return deck, index
                return None

    def _cue_at_pointer(self, event):
        items = self.canvas.find_overlapping(event.x - 7, event.y - 7, event.x + 7, event.y + 7)
        for item_id in items:
            for tag in self.canvas.gettags(item_id):
                match = re.match(r"^cue-marker-(-?\d+)-(-?\d+)$", tag)
                if match:
                    deck, index = int(match.group(1)), int(match.group(2))
                    if deck > 0 and index >= 0:
                        return deck, index
                preview = re.match(r"^cue-marker-preview-(\d+)$", tag)
                if preview:
                    return 0, int(preview.group(1))
        return None

    def _phrase_marker_at_pointer(self, event):
        closest = None
        for deck, markers in self.phrase_marker_geometry.items():
            for marker_time, marker_x, triangle_top, triangle_bottom in markers:
                if triangle_top <= event.y <= triangle_bottom and abs(event.x - marker_x) <= 9:
                    distance = abs(event.x - marker_x)
                    if closest is None or distance < closest[0]:
                        closest = (distance, deck, marker_time)
        return None if closest is None else (closest[1], closest[2])

    def _toggle_vdj_deck(self, deck):
        if self.player_mode:
            self._toggle_local_player()
            return
        state = next((item for item in self.vdj_states if item.get("deck") == deck), None)
        if state is None or not state.get("filepath"):
            return
        previous_playing = bool(state.get("playing"))
        desired_playing = not previous_playing
        state["playing"] = desired_playing
        state["velocity"] = 0.0
        state["sampled_at"] = time.monotonic()
        self.pending_play_states[deck] = (desired_playing, time.monotonic())
        self.vdj_poll_wake.set()
        self.draw()
        port = int(self.vdj_port_var.get())
        token = self.vdj_token_var.get().strip()

        def apply_confirmed_state(playing):
            current = next((item for item in self.vdj_states if item.get("deck") == deck), None)
            if current is not None:
                current["playing"] = playing
                current["velocity"] = 0.0 if not playing else current.get("velocity", 0.0)
                current["sampled_at"] = time.monotonic()
            self.draw()

        def commit():
            try:
                actual_text = self._vdj_query(port, token, f"deck {deck} play").strip().lower()
                if actual_text.startswith("error:"):
                    raise RuntimeError("VirtualDJ did not report playback state")
                actual_playing = actual_text in ("1", "true", "yes", "on")
                confirmed_playing = not actual_playing
                self.pending_play_states[deck] = (confirmed_playing, time.monotonic())
                response = self._vdj_execute(port, token, f"deck {deck} {'play' if confirmed_playing else 'pause'}")
                if response.strip().lower() == "false":
                    raise RuntimeError("VirtualDJ rejected the playback command")
                self.after(0, lambda: apply_confirmed_state(confirmed_playing))
                self.after(0, lambda: self.draw_status(f"Deck {deck} {'playing' if confirmed_playing else 'paused'}"))
            except (OSError, RuntimeError, TimeoutError, urllib.error.URLError, urllib.error.HTTPError) as exc:
                self.pending_play_states.pop(deck, None)
                self.after(0, lambda: apply_confirmed_state(previous_playing))
                self.after(0, lambda message=str(exc): self.draw_status(f"Deck {deck} playback failed: {message}"))

        self.transport_pool.submit(commit)

    def _execute_vdj_seek(self, deck, position, announce=True):
        if self.player_mode:
            self._seek_local_player(position, announce)
            return
        state = next((item for item in self.vdj_states if item.get("deck") == deck), None)
        if state is None:
            return
        source_duration = float(state.get("duration", 0.0) or 0.0)
        if source_duration <= 0:
            return
        ratio = max(0.0, min(1.0, float(position) / source_duration))
        port = int(self.vdj_port_var.get())
        token = self.vdj_token_var.get().strip()
        try:
            response = self._vdj_execute(port, token, f"deck {deck} goto {ratio * 100.0:.6f}%")
            if response.strip().lower() == "false":
                raise RuntimeError("VirtualDJ rejected the seek command")
            if announce:
                self.after(0, lambda: self.draw_status(f"Deck {deck} moved to {self._time_text(position)}"))
        except (OSError, RuntimeError, TimeoutError, urllib.error.URLError, urllib.error.HTTPError) as exc:
            self.after(0, lambda message=str(exc): self.draw_status(f"Deck {deck} seek failed: {message}"))

    def _jump_to_track_cue(self, deck, cue_slot, position):
        state = next((item for item in self.vdj_states if item.get("deck") == deck), None)
        if state is None:
            return
        state["position"] = float(position)
        state["velocity"] = 1.0 if state.get("playing") else 0.0
        state["sampled_at"] = time.monotonic()
        self.draw()
        if self.player_mode:
            threading.Thread(target=self._seek_local_player, args=(position, True), daemon=True).start()
            return
        port = int(self.vdj_port_var.get())
        token = self.vdj_token_var.get().strip()

        def jump():
            try:
                response = self._vdj_execute(port, token, f"deck {deck} hot_cue {cue_slot}").strip().lower()
                if response == "false":
                    self._vdj_execute(port, token, f"deck {deck} goto {max(0.0, min(100.0, (position / max(0.001, float(state.get('duration', 0.0)))) * 100.0)):.6f}%")
            except (OSError, RuntimeError, TimeoutError, urllib.error.URLError, urllib.error.HTTPError) as exc:
                self.after(0, lambda message=str(exc): self.draw_status(f"Cue jump failed: {message}"))

        threading.Thread(target=jump, daemon=True).start()

    def _seek_vdj_deck_to_position(self, deck, position):
        self.vdj_poll_wake.set()
        state = next((item for item in self.vdj_states if item.get("deck") == deck), None)
        if state is None:
            return
        source_duration = float(state.get("duration", 0.0) or 0.0)
        position = max(0.0, min(source_duration, float(position))) if source_duration > 0 else max(0.0, float(position))
        state["position"] = position
        state["velocity"] = 0.0
        state["sampled_at"] = time.monotonic()
        threading.Thread(
            target=self._execute_vdj_seek,
            args=(deck, position, True),
            daemon=True,
        ).start()
        self.draw()

    def _seek_vdj_deck_at_pointer(self, deck, event):
        state = next((item for item in self.vdj_states if item.get("deck") == deck), None)
        geometry = self.click_seek_geometry or self.playhead_geometry.get(deck)
        if state is None or geometry is None or geometry.get("bar_width", 0.0) <= 0:
            return
        position = self.seek_preview_position
        if position is None:
            position = geometry["view_start"] + (
                (event.x - geometry["bar_x0"]) / geometry["bar_width"]
            ) * geometry["view_duration"]
        source_duration = float(state.get("duration", 0.0) or 0.0)
        if source_duration <= 0:
            return
        position = max(0.0, min(source_duration, position))
        self._seek_vdj_deck_to_position(deck, position)

    def _near_lane_split(self, event):
        return (
            self.vdj_sync_var.get()
            and self.vdj_layout_var.get() == "Side by side"
            and len(self.vdj_states) >= 2
            and abs(event.x - (self.canvas.winfo_width() * self.deck_split_ratio)) <= 7
        )

    def right_click_canvas(self, event):
        hit = self._cue_at_pointer(event)
        state_info = self._state_at_pointer(event)
        if state_info is None:
            return
        state, lane_index, x0, x1, _y0, _y1 = state_info
        track = state.get("track")
        if not track:
            return
        cues = sorted(track.get("cues", []), key=lambda cue: float(cue[0]))
        cue_slots = [slot for slot, _cue in self._resolved_track_cues_with_slots(track)]
        if hit is not None:
            deck, cue_index = hit
            if deck != state.get("deck") or cue_index >= len(cues):
                return
            self.selected_cue_deck = deck
            self.selected_cue_index = cue_index
            self.canvas.focus_set()
            cue = cues[cue_index]
            if not messagebox.askyesno("Delete Cue", f"Delete cue {cue_index + 1} ({cue[1]}) at {self._time_text(cue[0])}?", parent=self):
                return
            self._begin_cue_edit(deck, track)
            cues.pop(cue_index)
            for field in ("cue_confidences", "cue_confidence_sources", "cue_color_overrides"):
                values = list(track.get(field, []))
                if cue_index < len(values):
                    values.pop(cue_index)
                    track[field] = values
            cue_slots = list(range(1, len(cues) + 1))
            track["cue_slots"] = cue_slots
            track["cues"] = sorted(cues, key=lambda item: float(item[0]))
            self.selected_cue_index = min(cue_index, len(track["cues"]) - 1) if track["cues"] else None
            self.selected_cue_deck = state["deck"] if self.selected_cue_index is not None else None
            self.draw()
            self._queue_cue_sync(state["deck"], track, clear=True)
            return
        else:
            if len(cues) >= 12:
                messagebox.showwarning("Cue Limit", "This track already has 12 section cues.", parent=self)
                return
            geometry = self.playhead_geometry.get(state.get("deck"))
            if geometry is None:
                view_start, view_duration = self._timeline_window(track, state)
                lane_height = max(1, _y1 - _y0)
                compact = lane_height < 115
                horizontal_pad = 8 if compact else 12
                bar_x0 = x0 + horizontal_pad
                bar_x1 = max(x0 + horizontal_pad + 1, x1 - horizontal_pad)
                bar_width = max(1, bar_x1 - bar_x0)
                geometry = {
                    "bar_x0": bar_x0,
                    "bar_width": bar_width,
                    "view_start": view_start,
                    "view_duration": view_duration,
                }
            position = max(0.0, min(geometry["view_duration"] + geometry["view_start"], geometry["view_start"] + ((event.x - geometry["bar_x0"]) / geometry["bar_width"]) * geometry["view_duration"]))
            position = round(position, 3)
            if any(abs(float(existing[0]) - position) < 0.025 for existing in cues):
                messagebox.showwarning("Duplicate Cue Position", "A cue already exists within 25 ms of this position.", parent=self)
                return
            new_name = simpledialog.askstring("Add Cue", f"Add cue at {self._time_text(position)}:", initialvalue="Cue", parent=self)
            if new_name is None or not new_name.strip():
                return
            self._begin_cue_edit(state["deck"], track)
            insert_at = next((idx for idx, cue in enumerate(cues) if float(cue[0]) > position), len(cues))
            source_index = max(0, insert_at - 1) if cues else -1
            previous_name = cues[source_index][1] if cues else "Cue"
            cue_color = cues[source_index][2] if cues else "#38BDF8"
            requested_name = new_name.strip()
            if requested_name.casefold() in ("cue", "new cue", ""):
                requested_name = previous_name
            cue_name, cue_color = self._cue_style_for_name(requested_name, cue_color, cues)
            old_cues = list(cues)
            old_confidence = list(track.get("cue_confidences", []))
            old_sources = list(track.get("cue_confidence_sources", []))
            old_colors = list(track.get("cue_color_overrides", []))
            previous_count = len(old_cues)
            old_confidence = (old_confidence + [None] * previous_count)[:previous_count]
            old_sources = (old_sources + ["unknown"] * previous_count)[:previous_count]
            old_colors = (old_colors + [None] * previous_count)[:previous_count]
            if not self.cue_insert_right_var.get():
                cues, selected_index, duplicated_index = _insert_cue_region_left(
                    old_cues,
                    position,
                    cue_name,
                    cue_color,
                )
                if duplicated_index >= 0:
                    confidence_values = list(old_confidence)
                    confidence_sources = list(old_sources)
                    color_overrides = list(old_colors)
                    confidence_values[duplicated_index] = 1.0
                    confidence_sources[duplicated_index] = "manual"
                    color_overrides[duplicated_index] = cue_color
                    confidence_values.insert(duplicated_index + 1, old_confidence[duplicated_index])
                    confidence_sources.insert(duplicated_index + 1, old_sources[duplicated_index])
                    color_overrides.insert(duplicated_index + 1, old_colors[duplicated_index])
                else:
                    confidence_values = [1.0]
                    confidence_sources = ["manual"]
                    color_overrides = [cue_color]
            else:
                cues, selected_index = _insert_cue_region_right(
                    old_cues,
                    position,
                    cue_name,
                    cue_color,
                )
                confidence_values = list(old_confidence)
                confidence_sources = list(old_sources)
                color_overrides = list(old_colors)
                confidence_values.insert(selected_index, 1.0)
                confidence_sources.insert(selected_index, "manual")
                color_overrides.insert(selected_index, cue_color)
            track["cue_confidences"] = confidence_values
            track["cue_confidence_sources"] = confidence_sources
            track["cue_color_overrides"] = color_overrides
            override_map = dict(track.get("cue_color_override_map", {}))
            new_cue = cues[selected_index]
            override_map[f"{float(new_cue[0]):.6f}|{new_cue[1].casefold()}"] = cue_color
            track["cue_color_override_map"] = override_map
            self.selected_cue_deck = state["deck"]
            self.selected_cue_index = selected_index
            cue_slots = list(range(1, len(cues) + 1))
            track["cue_slots"] = cue_slots
        track["cues"] = sorted(cues, key=lambda cue: float(cue[0]))
        self.draw()
        self._queue_cue_sync(state["deck"], track, clear=True)

    def start_lane_resize(self, event):
        self.drag_preview_position = None
        self.drag_start_x = event.x
        self.drag_start_y = event.y
        self.drag_moved = False
        label_hit = self._cue_label_at_pointer(event)
        if label_hit is not None:
            deck, cue_index = label_hit
            state = next((item for item in self.vdj_states if item.get("deck") == deck), None)
            track = state.get("track") if state else (self.tracks[self.current_index] if deck == 0 and self.tracks else None)
            cues = sorted(track.get("cues", []), key=lambda cue: float(cue[0])) if track else []
            slot_cues = self._resolved_track_cues_with_slots(track) if track else []
            if 0 <= cue_index < len(cues) and cue_index < len(slot_cues):
                self.selected_cue_deck = deck
                self.selected_cue_index = cue_index
                self.canvas.focus_set()
                self._refresh_cue_editor_buttons()
                self.draw()
                self._jump_to_track_cue(deck, int(slot_cues[cue_index][0]), float(cues[cue_index][0]))
            return
        control_deck = self._deck_control_at_pointer(event)
        if control_deck is not None:
            self.pending_deck_control = None
            self.click_seek_deck = None
            self.click_seek_geometry = None
            self.seek_preview_position = None
            self._toggle_vdj_deck(control_deck)
            return
        self.pending_deck_control = None
        self.click_seek_deck = None
        self.click_seek_geometry = None
        self.seek_preview_position = None
        phrase_hit = self._phrase_marker_at_pointer(event)
        if phrase_hit is not None:
            deck, marker_time = phrase_hit
            state = next((item for item in self.vdj_states if item.get("deck") == deck), None)
            track = state.get("track") if state else (self.tracks[self.current_index] if deck == 0 and self.tracks else None)
            if track and 30.0 <= float(track.get("bpm", 0.0) or 0.0) <= 300.0:
                self.drag_phrase_deck = deck
                self.drag_phrase_marker_time = float(marker_time)
                self.drag_phrase_original_anchor = float(track.get("grid_anchor") or 0.0)
                self._begin_cue_edit(deck, track)
                key = self._cue_edit_key(deck, track)
                self.pending_cue_edits[key] = self.cue_edit_originals[key]
                self.pending_cue_edits[key]["grid_anchor_changed"] = True
                self.canvas.focus_set()
                self.canvas.config(cursor="sb_h_double_arrow")
                self._refresh_cue_editor_buttons()
                return
        cue_hit = self._cue_at_pointer(event)
        if cue_hit is not None:
            self.drag_cue_deck, self.drag_cue_index = cue_hit
            self.selected_cue_deck, self.selected_cue_index = cue_hit
            state = next((item for item in self.vdj_states if item.get("deck") == self.drag_cue_deck), None)
            track = state.get("track") if state else (self.tracks[self.current_index] if self.drag_cue_deck == 0 and self.tracks else None)
            if track:
                self._begin_cue_edit(self.drag_cue_deck, track)
            self.canvas.focus_set()
        else:
            self.drag_cue_deck = self.drag_cue_index = None
        self.resizing_lanes = False if self.drag_cue_index is not None or self.pending_deck_control is not None else self._near_lane_split(event)
        if self.pending_deck_control is None and self.drag_cue_index is None and not self.resizing_lanes and (self.player_mode or self.vdj_sync_var.get()):
            state_info = self._state_at_pointer(event)
            geometry = self.playhead_geometry.get(state_info[0].get("deck")) if state_info else None
            if state_info and geometry and geometry["top"] <= event.y <= geometry["bottom"]:
                self.click_seek_deck = state_info[0].get("deck")
                self.click_seek_geometry = dict(geometry)
                self.seek_preview_position = geometry["view_start"] + ((event.x - geometry["bar_x0"]) / geometry["bar_width"]) * geometry["view_duration"]
                self.last_scrub_sent_at = 0.0
                self.vdj_poll_wake.set()
        if self.drag_cue_index is not None:
            self.canvas.config(cursor="sb_h_double_arrow")
            self._refresh_cue_editor_buttons()

    def resize_lane(self, event):
        if abs(event.x - self.drag_start_x) + abs(event.y - self.drag_start_y) >= 4:
            self.drag_moved = True
        if self.drag_moved and self.drag_phrase_deck is not None:
            state = next((item for item in self.vdj_states if item.get("deck") == self.drag_phrase_deck), None)
            track = state.get("track") if state else (self.tracks[self.current_index] if self.drag_phrase_deck == 0 and self.tracks else None)
            geometry = self.playhead_geometry.get(self.drag_phrase_deck)
            if track is None or geometry is None:
                return
            pointer_time = geometry["view_start"] + ((event.x - geometry["bar_x0"]) / geometry["bar_width"]) * geometry["view_duration"]
            delta = pointer_time - float(self.drag_phrase_marker_time)
            track["grid_anchor"] = float(self.drag_phrase_original_anchor) + delta
            self.draw_status(f"Beat grid anchor {float(track['grid_anchor']):.4f}s · Save to keep")
            if self.phrase_drag_redraw_after is None:
                self.phrase_drag_redraw_after = self.after(16, self._redraw_phrase_drag)
            return
        if self.drag_moved and self.click_seek_deck is not None and self.click_seek_geometry is not None:
            geometry = self.click_seek_geometry
            state = next((item for item in self.vdj_states if item.get("deck") == self.click_seek_deck), None)
            if state is None:
                return
            duration = float(state.get("duration", 0.0) or 0.0)
            position = geometry["view_start"] + ((event.x - geometry["bar_x0"]) / geometry["bar_width"]) * geometry["view_duration"]
            self.seek_preview_position = max(0.0, min(duration, position)) if duration > 0 else max(0.0, position)
            self.draw_status(f"Deck {self.click_seek_deck} - scrub to {self._time_text(self.seek_preview_position)}")
            self.draw()
            now = time.monotonic()
            if now - self.last_scrub_sent_at >= 0.05 and (self.scrub_future is None or self.scrub_future.done()):
                self.last_scrub_sent_at = now
                self.scrub_future = self.transport_pool.submit(self._execute_vdj_seek, self.click_seek_deck, self.seek_preview_position, False)
            return
        if self.drag_cue_index is not None and self.drag_cue_deck is not None:
            state = next((item for item in self.vdj_states if item.get("deck") == self.drag_cue_deck), None)
            if state is None and self.drag_cue_deck == 0 and self.tracks:
                preview_track = self.tracks[self.current_index]
                state = {"deck": 0, "track": preview_track, "duration": float(preview_track.get("duration", 0.0) or 0.0)}
            track = state.get("track") if state else None
            geometry = self.playhead_geometry.get(self.drag_cue_deck)
            if track is None or geometry is None or not track.get("cues"):
                return
            cues = sorted(track["cues"], key=lambda cue: float(cue[0]))
            if not 0 <= self.drag_cue_index < len(cues):
                return
            start = geometry["view_start"]
            duration = geometry["view_duration"]
            if duration <= 0:
                return
            position = start + ((event.x - geometry["bar_x0"]) / geometry["bar_width"]) * duration
            previous_pos = float(cues[self.drag_cue_index - 1][0]) + 0.05 if self.drag_cue_index > 0 else 0.0
            next_pos = float(cues[self.drag_cue_index + 1][0]) - 0.05 if self.drag_cue_index + 1 < len(cues) else float(state.get("duration", 0.0) or track.get("duration", position + 0.1))
            position = max(previous_pos, min(next_pos, position))
            if self.cfg.get("vdj_snap_cue_edits", False):
                bpm = float(track.get("bpm", 0.0) or 0.0)
                grid_anchor = track.get("grid_anchor")
                if 30.0 <= bpm <= 300.0 and grid_anchor is not None:
                    beat = 60.0 / bpm
                    snapped = float(grid_anchor) + round((position - float(grid_anchor)) / beat) * beat
                    position = max(previous_pos, min(next_pos, snapped))
            old = cues[self.drag_cue_index]
            cues[self.drag_cue_index] = (position, old[1], old[2])
            track["cues"] = cues
            if track.get("filepath"):
                self.cue_overrides[track_identity(track["filepath"])] = list(cues)
            self.drag_preview_position = position
            self.draw()
            return
        if not self.resizing_lanes:
            return
        width = max(1, self.canvas.winfo_width())
        self.deck_split_ratio = max(0.2, min(0.8, event.x / width))
        self.draw()

    def _redraw_phrase_drag(self):
        self.phrase_drag_redraw_after = None
        self.draw()

    def finish_lane_resize(self, event=None):
        if self.drag_phrase_deck is not None:
            if self.phrase_drag_redraw_after is not None:
                try:
                    self.after_cancel(self.phrase_drag_redraw_after)
                except tk.TclError:
                    pass
                self.phrase_drag_redraw_after = None
            deck = self.drag_phrase_deck
            state = next((item for item in self.vdj_states if item.get("deck") == deck), None)
            track = state.get("track") if state else (self.tracks[self.current_index] if deck == 0 and self.tracks else None)
            if track is not None and not self.drag_moved:
                key = self._cue_edit_key(deck, track)
                self.pending_cue_edits.pop(key, None)
                self.cue_edit_originals.pop(key, None)
            self.drag_phrase_deck = None
            self.drag_phrase_marker_time = None
            self.drag_phrase_original_anchor = None
            self.canvas.config(cursor="crosshair")
            self._refresh_cue_editor_buttons()
            self.draw()
            return
        if self.pending_deck_control is not None:
            self.seek_preview_position = None
            self.click_seek_geometry = None
            deck = self.pending_deck_control
            self.pending_deck_control = None
            self.click_seek_deck = None
            self._toggle_vdj_deck(deck)
            return
        if self.drag_cue_index is not None and self.drag_cue_deck is not None:
            cue_index = self.drag_cue_index
            cue_deck = self.drag_cue_deck
            was_dragged = self.drag_moved
            self.drag_cue_index = None
            self.drag_cue_deck = None
            self.drag_preview_position = None
            self.canvas.config(cursor="crosshair")
            state = next((item for item in self.vdj_states if item.get("deck") == cue_deck), None)
            track = state.get("track") if state else (self.tracks[self.current_index] if cue_deck == 0 and self.tracks else None)
            if track and 0 <= cue_index < len(track.get("cues", [])):
                cues = sorted(track["cues"], key=lambda cue: float(cue[0]))
                should_sync = was_dragged
                if was_dragged:
                    self._mark_cue_manual(track, cue_index)
                if should_sync:
                    self._queue_cue_sync(cue_deck, track, clear=was_dragged)
                else:
                    self.cue_edit_originals.pop(self._cue_edit_key(cue_deck, track), None)
            self.draw()
        if self.resizing_lanes:
            self.cfg["vdj_split_ratio"] = round(self.deck_split_ratio, 3)
            save_config(self.cfg)
        if self.click_seek_deck is not None and event is not None and not self.resizing_lanes:
            self._seek_vdj_deck_at_pointer(self.click_seek_deck, event)
        self.click_seek_deck = None
        self.click_seek_geometry = None
        self.seek_preview_position = None
        self.resizing_lanes = False
        self.canvas.config(cursor="crosshair")

    def rename_selected_cue(self, _event=None):
        context = self._selected_cue_context()
        if context is None:
            return
        state, track, cues = context
        cue_index = self.selected_cue_index
        cue = cues[cue_index]
        new_name = simpledialog.askstring(
            "Rename Cue",
            f"Cue {cue_index + 1} at {self._time_text(cue[0])} name:",
            initialvalue=cue[1],
            parent=self,
        )
        if new_name is None:
            return
        old_name = str(cue[1])
        new_name, new_color = self._cue_style_for_name(new_name, cue[2], cues)
        cues[cue_index] = (cue[0], new_name, new_color)
        track["cues"] = cues
        overrides = list(track.get("cue_color_overrides", []))
        if len(overrides) != len(cues):
            overrides = [None] * len(cues)
        overrides[cue_index] = new_color
        track["cue_color_overrides"] = overrides
        override_map = dict(track.get("cue_color_override_map", {}))
        old_key = f"{float(cue[0]):.6f}|{old_name.casefold()}"
        override_map.pop(old_key, None)
        override_map[f"{float(cue[0]):.6f}|{new_name.casefold()}"] = new_color
        track["cue_color_override_map"] = override_map
        self._mark_cue_manual(track, cue_index)
        self._queue_cue_sync(state["deck"], track, clear=False)

    def leave_canvas(self, _event=None):
        if self.drag_cue_index is not None:
            self.finish_lane_resize()
            return
        if not self.resizing_lanes:
            self.canvas.config(cursor="crosshair")
            self.draw_status("move over the bar to inspect time")

    def show_hover_time(self, event):
        if self.drag_cue_index is not None or self.drag_phrase_deck is not None or self.resizing_lanes:
            return
        if self._deck_control_at_pointer(event) is not None:
            self.canvas.config(cursor="hand2")
            self.draw_status("Click to play or pause this deck")
            return
        label_hit = self._cue_label_at_pointer(event)
        if label_hit is not None:
            deck, cue_index = label_hit
            state = next((item for item in self.vdj_states if item.get("deck") == deck), None)
            track = state.get("track") if state else None
            cues = sorted(track.get("cues", []), key=lambda cue: float(cue[0])) if track else []
            if 0 <= cue_index < len(cues):
                self.canvas.config(cursor="hand2")
                confidence_values = track.get("cue_confidences", []) if track else []
                confidence = confidence_values[cue_index] if cue_index < len(confidence_values) else None
                confidence_text = f" · {confidence * 100:.0f}% confidence" if isinstance(confidence, (int, float)) else ""
                self.draw_status(f"Click to jump to {cues[cue_index][1]} at {self._time_text(cues[cue_index][0])}{confidence_text}")
                return
        phrase_hit = self._phrase_marker_at_pointer(event)
        if phrase_hit is not None:
            _deck, marker_time = phrase_hit
            self.canvas.config(cursor="sb_h_double_arrow")
            self.draw_status(f"Drag phrase marker at {self._time_text(marker_time)} to shift the entire beat grid; Save keeps it")
            return
        if self._cue_at_pointer(event) is not None:
            self.canvas.config(cursor="sb_h_double_arrow")
            self.draw_status("Click to rename; drag to move; right-click to delete")
            return
        if self._near_lane_split(event):
            self.canvas.config(cursor="sb_h_double_arrow")
            self.draw_status("Drag to resize deck panels")
            return
        self.canvas.config(cursor="crosshair")
        if (self.player_mode or self.vdj_sync_var.get()) and self.vdj_states:
            for index, state in enumerate(self.vdj_states):
                x0, x1, y0, y1 = self._lane_bounds(index, len(self.vdj_states))
                if x0 <= event.x <= x1 and y0 <= event.y <= y1:
                    item = state.get("track")
                    geometry = self.playhead_geometry.get(state.get("deck"))
                    if geometry and geometry["top"] <= event.y <= geometry["bottom"]:
                        self.canvas.config(cursor="hand2")
                    if geometry:
                        position = geometry["view_start"] + ((event.x - geometry["bar_x0"]) / geometry["bar_width"]) * geometry["view_duration"]
                    else:
                        view_start, view_duration = self._timeline_window(item, state)
                        lane_width = max(1, x1 - x0 - 24)
                        position = view_start + ((event.x - x0 - 12) / lane_width) * view_duration
                    self.draw_status(f"Deck {state['deck']} - {self._time_text(position)} - click-drag to scrub")
                    return
        elif self.tracks:
            duration = float(self.tracks[self.current_index].get("duration", 0.0))
            width = max(1, self.canvas.winfo_width() - 24)
            position = max(0.0, min(duration, ((event.x - 12) / width) * duration))
            self.draw_status(self._time_text(position))

    def _draw_section_lane(self, item, x0, x1, y0, y1, lane_title, live_position=None, live_duration=0.0, timeline_start=0.0, timeline_duration=0.0, deck_id=None):
        width = max(1, x1 - x0)
        lane_height = max(1, y1 - y0)
        compact = lane_height < 115
        very_compact = lane_height < 90
        readability_mode = self.cfg.get("vdj_readability_mode", "Standard")
        readability_boost = 4 if readability_mode == "DJ Booth" else (2 if readability_mode == "High Readability" else 0)
        high_readability = readability_boost > 0
        booth_mode = readability_mode == "DJ Booth"
        horizontal_pad = 0 if deck_id is not None else (8 if compact else 12)
        bar_x0, bar_x1 = x0 + horizontal_pad, max(x0 + horizontal_pad + 1, x1 - horizontal_pad)
        base_top = y0 + (15 if compact else 25)
        base_bottom = max(base_top + (16 if compact else 30), y1 - (20 if compact else 32))
        scale_levels = self.cfg.get("vdj_scale_levels", {})
        if not isinstance(scale_levels, dict):
            scale_levels = {}
        visual_scale = max(0.6, min(1.4, float(scale_levels.get(str(deck_id or 1), 1.0))))
        base_mid = (base_top + base_bottom) / 2.0
        base_span = max(12.0, base_bottom - base_top)
        target_span = max(10.0, base_span * visual_scale)
        top = max(y0 + (11 if compact else 17), base_mid - (target_span / 2.0))
        bottom = min(y1 - (3 if compact else 17), base_mid + (target_span / 2.0))
        if deck_id is not None:
            top = max(top, y0 + (29 if very_compact else 31))
        if bottom - top < 10:
            bottom = min(y1 - 3, top + 10)
        title_y = y0 + (4 if very_compact else (5 if compact else 8))
        combined_live_controls = (
            deck_id is not None
            and self.deck_filter is None
            and not self.player_mode
        )
        show_title = (not very_compact or self.deck_filter is None) and not combined_live_controls
        title_size = (10 if self.deck_filter is None else max(8, min(11, round(9 * visual_scale)))) + readability_boost
        title_width = len(lane_title) * title_size * 0.62
        header_tag = f"lane-header-{deck_id if deck_id is not None else 'preview'}"
        if show_title:
            self.canvas.create_text(bar_x0, title_y, anchor="w", text=lane_title, fill="#FFFFFF" if high_readability else "#d4d4d8", font=("Segoe UI", title_size, "bold"), tags=(header_tag,))
        if deck_id is not None:
            state = next((entry for entry in self.vdj_states if entry.get("deck") == deck_id), None)
            playing = bool(state and state.get("playing"))
            control_tag = f"deck-control-{deck_id}"
            control_width = (
                (112 if not very_compact else 102)
                if combined_live_controls
                else ((84 if not very_compact else 72) if self.player_mode else (58 if not very_compact else 50))
            ) + (12 if high_readability else 0)
            control_left = bar_x0 + (0 if combined_live_controls else (title_width + 8 if show_title else 0))
            control_right = min(bar_x1, control_left + control_width)
            control_top = y0 + 1
            control_bottom = control_top + (22 if very_compact else 26) + (4 if high_readability else 0)
            control_fill = "#2563EB"
            control_outline = "#60A5FA"
            action_text = "PAUSE" if playing else "PLAY"
            control_text = (
                f"Deck {deck_id} · {action_text}"
                if combined_live_controls
                else action_text
            )
            if self.player_mode:
                control_right = bar_x0 + title_width
            elif combined_live_controls:
                control_right = bar_x0
            else:
                radius = min(11, max(4, (control_bottom - control_top) / 2.0))
                control_points = [
                    control_left + radius, control_top,
                    control_right - radius, control_top,
                    control_right, control_top,
                    control_right, control_top + radius,
                    control_right, control_bottom - radius,
                    control_right, control_bottom,
                    control_right - radius, control_bottom,
                    control_left + radius, control_bottom,
                    control_left, control_bottom,
                    control_left, control_bottom - radius,
                    control_left, control_top + radius,
                    control_left, control_top,
                    control_left + radius, control_top,
                ]
                self.canvas.create_polygon(
                    control_points,
                    smooth=True,
                    splinesteps=24,
                    fill=control_fill,
                    outline=control_outline,
                    width=1,
                    tags=(control_tag,),
                )
                self.canvas.create_text(
                    (control_left + control_right) / 2,
                    (control_top + control_bottom) / 2,
                    text=control_text,
                    fill="#ffffff",
                    font=("Segoe UI", 9 + readability_boost, "bold"),
                    tags=(control_tag,),
                )
            if not booth_mode and self.deck_filter is None and item and item.get("filepath"):
                display_name = item.get("title") or os.path.basename(item["filepath"]) or item["filepath"]
                if item.get("artist"):
                    display_name = f"{display_name} — {item['artist']}"
                media_details = _track_bpm_key(item)
                if media_details:
                    display_name = f"{display_name} · {media_details}"
                self.canvas.create_text(control_right + 8, title_y, anchor="w", text=f"—  {display_name}", fill="#a1a1aa", font=("Segoe UI", max(7, title_size - 1), "normal"), tags=(header_tag,))
        elif not booth_mode and item and item.get("filepath") and show_title:
            display_name = item.get("title") or os.path.basename(item["filepath"]) or item["filepath"]
            if item.get("artist"):
                display_name = f"{display_name} — {item['artist']}"
            media_details = _track_bpm_key(item)
            if media_details:
                display_name = f"{display_name} · {media_details}"
            self.canvas.create_text(bar_x0 + title_width + 10, title_y, anchor="w", text=f"—  {display_name}", fill="#a1a1aa", font=("Segoe UI", max(7, title_size - 1), "normal"), tags=(header_tag,))
        if not item:
            self.canvas.create_text(x0 + width / 2, (top + bottom) / 2, text="Load a track to start cueing", fill="#52525b", font=("Segoe UI", 9))
            return
        if not item.get("cues") and not self.player_mode and not (self.vdj_sync_var.get() and item.get("streaming")):
            self.canvas.create_text(x0 + width / 2, (top + bottom) / 2, text="No analyzed cues for this loaded track", fill="#52525b", font=("Segoe UI", 9))
            return

        cues = self._resolved_track_cues(item)
        cue_confidences = list(item.get("cue_confidences", []))
        cue_confidence_sources = list(item.get("cue_confidence_sources", []))
        duration = max(float(live_duration), float(item.get("duration", 0.0)), max((p for p, _, _ in cues), default=0.0) + 0.1)
        view_start = max(0.0, min(duration, float(timeline_start)))
        view_duration = float(timeline_duration) if timeline_duration > 0 else duration - view_start
        if view_duration <= 0:
            return
        view_end = min(duration, view_start + view_duration)
        bar_width = bar_x1 - bar_x0
        geometry_key = deck_id if deck_id is not None else 0
        self.playhead_geometry[geometry_key] = {
            "bar_x0": bar_x0, "bar_width": bar_width, "top": top, "bottom": bottom,
            "view_start": view_start, "view_duration": view_duration, "scene_offset": 0.0,
        }
        behind_seconds = (32.0 / max(1.0, bar_width)) * view_duration
        ahead_seconds = ((bar_width * 3.0) / max(1.0, bar_width)) * view_duration
        render_start = max(0.0, view_start - behind_seconds)
        render_end = min(duration, view_end + ahead_seconds)
        def draw_region(region_start, region_end, label, color, index, draw_marker):
            visible_start = max(region_start, render_start)
            visible_end = min(region_end, render_end)
            if visible_end <= visible_start:
                return
            sx = bar_x0 + ((visible_start - view_start) / view_duration) * bar_width
            ex = bar_x0 + ((visible_end - view_start) / view_duration) * bar_width
            cue_confidence = cue_confidences[index] if 0 <= index < len(cue_confidences) else None
            low_confidence = isinstance(cue_confidence, (int, float)) and cue_confidence < 0.65
            outline_color = "#F59E0B" if low_confidence else color
            waveform_style = self.cfg.get("vdj_waveform_style", "Centered")
            beats_mode = waveform_style == "Beats"
            flat_bottom = waveform_style == "Flat bottom" or beats_mode
            modern = waveform_style in ("Modern", "Beats")
            section_fill = self._shade(color, 0.18 if modern else (0.16 if booth_mode else (0.21 if high_readability else 0.26)))
            self.canvas.create_rectangle(sx, top, ex, bottom, fill=section_fill, outline="#FFFFFF" if high_readability else outline_color, width=3 if low_confidence or high_readability else 1, dash=(4, 2) if low_confidence else ())
            waveform = item.get("waveform")
            mid = (top + bottom) / 2
            max_half = max(3.0, (bottom - top) * (0.47 if beats_mode else 0.40))
            try:
                dpi_scale = max(1.0, float(self.canvas.winfo_fpixels("1i")) / 96.0)
            except (tk.TclError, ValueError):
                dpi_scale = 1.0
            pixel_spacing = 2.8 if modern else 3.5
            target_columns = max(48, min(int(bar_width / pixel_spacing), int(360.0 / dpi_scale)))
            modern_glow_layers = 3 if bar_width <= 700.0 / dpi_scale else (2 if bar_width <= 1250.0 / dpi_scale else 1)
            if waveform:
                slot_seconds = max(0.001, view_duration / max(1, target_columns))
                first_slot = max(0, int(np.floor(visible_start / slot_seconds)))
                last_slot = int(np.ceil(visible_end / slot_seconds))
                waveform_last = max(0, len(waveform) - 1)
                for slot in range(first_slot, last_slot):
                    slot_start = slot * slot_seconds
                    slot_end = min(duration, slot_start + slot_seconds)
                    bar_time = (slot_start + slot_end) / 2.0
                    if bar_time < visible_start or bar_time >= visible_end or slot_end <= 0:
                        continue
                    f0 = max(0, min(waveform_last, int((slot_start / duration) * waveform_last)))
                    f1 = max(f0 + 1, min(len(waveform), int((slot_end / duration) * len(waveform))))
                    samples = waveform[f0:f1]
                    rgb_bands = None
                    if samples and isinstance(samples[0], (tuple, list)) and len(samples[0]) >= 4:
                        amplitude = max(float(sample[0]) for sample in samples) if samples else 0.0
                        rgb_bands = (
                            max(float(sample[1]) for sample in samples),
                            max(float(sample[2]) for sample in samples),
                            max(float(sample[3]) for sample in samples),
                        )
                    else:
                        amplitude = max(float(sample) for sample in samples) if samples else 0.0
                    lifted = float(amplitude) ** (0.52 if beats_mode else 0.75)
                    half = min(max_half, max(2.0, lifted * max_half))
                    gx = bar_x0 + ((bar_time - view_start) / view_duration) * bar_width
                    peak_top = max(top, bottom - (half * 2.0)) if flat_bottom else mid - half
                    peak_bottom = bottom if flat_bottom else mid + half
                    if modern:
                        if rgb_bands is not None:
                            low, middle, high = (float(value) ** 1.35 for value in rgb_bands)
                            brightness = 0.58 + 0.42 * min(1.0, lifted)
                            weights = np.array((low, middle, high), dtype=np.float32)
                            palette = np.array(
                                ((255.0, 64.0, 28.0), (52.0, 235.0, 104.0), (35.0, 148.0, 255.0)),
                                dtype=np.float32,
                            )
                            dominant = int(np.argmax(weights))
                            blended = np.average(palette, axis=0, weights=weights) if float(weights.sum()) > 0 else palette[1]
                            mixed = palette[dominant] * 0.78 + blended * 0.22
                            red = max(8, min(255, int(mixed[0] * brightness)))
                            green = max(14, min(255, int(mixed[1] * brightness)))
                            blue = max(18, min(255, int(mixed[2] * brightness)))
                            rgb_color = f"#{red:02X}{green:02X}{blue:02X}"
                            if modern_glow_layers >= 2:
                                self.canvas.create_line(gx, peak_top, gx, peak_bottom, fill=self._shade(rgb_color, 0.38), width=5, capstyle="round")
                            self.canvas.create_line(gx, peak_top, gx, peak_bottom, fill=rgb_color, width=2, capstyle="round")
                            self.canvas.create_line(gx, mid - 1, gx, mid + 1, fill=color, width=1, capstyle="round")
                        else:
                            upper_ratio = 0.82 + 0.16 * np.sin(slot * 0.79 + index * 1.7)
                            lower_ratio = 0.76 + 0.20 * np.cos(slot * 0.61 + index * 1.2)
                            modern_top = mid - half * upper_ratio
                            modern_bottom = mid + half * lower_ratio
                            if modern_glow_layers >= 2:
                                self.canvas.create_line(gx, modern_top, gx, mid, fill="#123B32", width=5, capstyle="round")
                                self.canvas.create_line(gx, mid, gx, modern_bottom, fill="#0D2F4D", width=5, capstyle="round")
                            self.canvas.create_line(gx, modern_top, gx, mid, fill="#42E58A", width=2, capstyle="round")
                            self.canvas.create_line(gx, mid, gx, modern_bottom, fill="#238EF5", width=2, capstyle="round")
                            self.canvas.create_line(gx, mid - 1, gx, mid + 1, fill=color, width=1, capstyle="round")
                    else:
                        self.canvas.create_line(gx, peak_top, gx, peak_bottom, fill=self._shade(color, 0.38), width=4, capstyle="round")
                        self.canvas.create_line(gx, peak_top, gx, peak_bottom, fill=color, width=3, capstyle="round")
            elif item.get("streaming"):
                self.canvas.create_line(sx, mid, ex, mid, fill=self._shade(color, 0.55), width=2, dash=(3, 4))
            else:
                fallback_step = max(4, int(round(bar_width / max(1, target_columns))))
                for gx in range(int(sx + 5), int(ex), fallback_step):
                    phase = ((gx - int(sx)) * 7 + index * 11) % 17
                    half = max(3, min(max_half, 4 + phase * 0.32))
                    peak_top = max(top, bottom - (half * 2.0)) if flat_bottom else mid - half
                    peak_bottom = bottom if flat_bottom else mid + half
                    if modern:
                        upper_ratio = 0.80 + 0.15 * np.sin((gx - sx) * 0.07 + index)
                        lower_ratio = 0.76 + 0.18 * np.cos((gx - sx) * 0.05 + index)
                        modern_top = mid - half * upper_ratio
                        modern_bottom = mid + half * lower_ratio
                        self.canvas.create_line(gx, modern_top, gx, mid, fill="#123B32", width=4, capstyle="round")
                        self.canvas.create_line(gx, mid, gx, modern_bottom, fill="#0D2F4D", width=4, capstyle="round")
                        self.canvas.create_line(gx, modern_top, gx, mid, fill="#42E58A", width=2, capstyle="round")
                        self.canvas.create_line(gx, mid, gx, modern_bottom, fill="#238EF5", width=2, capstyle="round")
                        self.canvas.create_line(gx, mid - 1, gx, mid + 1, fill=color, width=1, capstyle="round")
                    else:
                        self.canvas.create_line(gx, peak_top, gx, peak_bottom, fill=color, width=2, capstyle="round")
            if draw_marker:
                marker_y = top - 6
                marker_tag = f"cue-marker-{deck_id}-{index}" if deck_id is not None else f"cue-marker-preview-{index}"
                marker_color = "#F59E0B" if low_confidence else color
                selected = deck_id == self.selected_cue_deck and index == self.selected_cue_index
                self.canvas.create_polygon(sx, marker_y, sx - 5, marker_y - 7, sx + 5, marker_y - 7, fill=marker_color, outline="#FFFFFF" if selected else "", width=2 if selected else 1, tags=(marker_tag,))
                self.canvas.create_line(sx, marker_y, sx, bottom, fill=marker_color, width=3 if low_confidence else 2, tags=(marker_tag,))
            visible_left = max(bar_x0, sx)
            visible_right = min(bar_x1, ex)
            available = visible_right - visible_left
            label_x = (sx + ex) / 2.0
            if available >= 24 and label and bar_x0 <= label_x <= bar_x1:
                confidence_suffix = ""
                if isinstance(cue_confidence, (int, float)):
                    confidence_source = cue_confidence_sources[index] if 0 <= index < len(cue_confidence_sources) else "unknown"
                    confidence_suffix = f"  {cue_confidence * 100:.0f}%" + (" est." if str(confidence_source).startswith("spectral") else "")
                display_label = label + confidence_suffix
                shown = display_label if available >= len(display_label) * 7 else label[:max(2, int(available / 7) - 1)] + "..."
                label_size = max(10, min(22, round((12 if very_compact else (13 if compact else 14)) * visual_scale) + readability_boost))
                label_tag = f"cue-label-{deck_id}-{index}" if deck_id is not None and index >= 0 else "preview-cue-label"
                if booth_mode and confidence_suffix:
                    shown = label
                label_fill = "#F59E0B" if low_confidence else ("#FFFFFF" if high_readability else color)
                self.canvas.create_text(label_x, bottom + (9 if compact else 12), anchor="center", text=shown, fill=label_fill, font=("Segoe UI", label_size, "bold"), tags=(label_tag,))

        if not cues:
            draw_region(0.0, duration, "", "#52525B", -1, False)
        elif cues[0][0] > 0:
            draw_region(0.0, cues[0][0], "", "#52525B", -1, False)
        for i, (start, label, color) in enumerate(cues):
            section_end = cues[i + 1][0] if i + 1 < len(cues) else duration
            draw_region(start, section_end, label, color, i, render_start <= start <= render_end)

        previous_cues = [cue for cue in cues if cue[0] < view_start]
        upcoming_cues = [cue for cue in cues if cue[0] > view_end]
        edge_y = (top + bottom) / 2.0
        if previous_cues:
            _, label, color = previous_cues[-1]
            self.canvas.create_polygon(bar_x0, top, bar_x0 + 7, edge_y, bar_x0, bottom, fill=color, outline="")
            self.canvas.create_line(bar_x0 + 1, top - 6, bar_x0 + 1, bottom, fill=color, width=2)
        if upcoming_cues:
            _, label, color = upcoming_cues[0]
            self.canvas.create_polygon(bar_x1, top, bar_x1 - 7, edge_y, bar_x1, bottom, fill=color, outline="")
            self.canvas.create_line(bar_x1 - 1, top - 6, bar_x1 - 1, bottom, fill=color, width=2)

        bpm = float(item.get("bpm", 0.0) or 0.0)
        grid_anchor = item.get("grid_anchor")
        phrasing = item.get("phrasing_analysis")
        if isinstance(phrasing, dict):
            suggested_drops = {
                round(float(item["position"]), 3): float(item.get("confidence", 0.0))
                for item in phrasing.get("drops", [])
                if isinstance(item, dict) and "position" in item
            }
            for index, boundary in enumerate(phrasing.get("boundaries", [])):
                try:
                    boundary = float(boundary)
                except (TypeError, ValueError):
                    continue
                if not view_start <= boundary <= view_end:
                    continue
                x = bar_x0 + ((boundary - view_start) / view_duration) * bar_width
                is_drop = round(boundary, 3) in suggested_drops
                color = "#F59E0B" if is_drop else "#14B8A6"
                self.canvas.create_line(
                    x,
                    top,
                    x,
                    bottom,
                    fill=color,
                    width=2 if is_drop else 1,
                    dash=(5, 4),
                )
                if is_drop:
                    self.canvas.create_polygon(
                        x,
                        top - 2,
                        x - 5,
                        top - 9,
                        x + 5,
                        top - 9,
                        fill=color,
                        outline="",
                    )
        beats_mode = self.cfg.get("vdj_waveform_style", "Centered") == "Beats"
        try:
            phrase_bars = max(4, min(32, int(self.cfg.get("vdj_phrase_bars", 16))))
        except (TypeError, ValueError):
            phrase_bars = 16
        phrase_offset_bars = (
            int(phrasing.get("offset_bars", 0))
            if isinstance(phrasing, dict)
            else 0
        )
        if 30.0 <= bpm <= 300.0:
            beat_seconds = 60.0 / bpm
            phrase_anchor = float(grid_anchor) if grid_anchor is not None else 0.0
            phrase_seconds = phrase_bars * 4.0 * beat_seconds
            phrase_number = int(math.floor(
                (render_start - (phrase_anchor + phrase_offset_bars * 4.0 * beat_seconds))
                / max(phrase_seconds, 0.001)
            )) - 1
            marker_tip_y = bottom - 12
            marker_base_y = bottom - 2
            marker_half_width = 5
            while True:
                phrase_time = _phrase_boundary_time(
                    phrase_number,
                    phrase_bars,
                    bpm,
                    phrase_anchor,
                    phrase_offset_bars,
                )
                if phrase_time > render_end:
                    break
                if phrase_time >= render_start:
                    phrase_x = bar_x0 + ((phrase_time - view_start) / view_duration) * bar_width
                    marker_deck = int(deck_id) if deck_id is not None else 0
                    marker_tag = f"phrase-marker-{marker_deck}"
                    self.phrase_marker_geometry.setdefault(marker_deck, []).append(
                        (float(phrase_time), float(phrase_x), float(marker_tip_y), float(marker_base_y + 2))
                    )
                    self.canvas.create_line(
                        phrase_x,
                        top - 1,
                        phrase_x,
                        bottom + 1,
                        fill="#3EC7FF",
                        width=2,
                        dash=(6, 3),
                        tags=(marker_tag,),
                    )
                    self.canvas.create_polygon(
                        phrase_x,
                        marker_tip_y,
                        phrase_x - marker_half_width,
                        marker_base_y,
                        phrase_x + marker_half_width,
                        marker_base_y,
                        fill="#FF3B4F",
                        outline="#FFFFFF",
                        width=1,
                        tags=(marker_tag,),
                    )
                    if phrase_seconds / max(view_duration, 0.001) * bar_width >= 34 and phrase_number >= 0:
                        self.canvas.create_text(
                            min(bar_x1 - 18, phrase_x + 11),
                            top - 5,
                            anchor="sw",
                            text=f"P{phrase_number + 1:02d}",
                            fill="#7DD3FC",
                            font=("Segoe UI", 7, "bold"),
                        )
                phrase_number += 1
        if (beats_mode or self.cfg.get("vdj_beat_marks", True)) and 30.0 <= bpm <= 300.0 and grid_anchor is not None:
            beat_seconds = 60.0 / bpm
            beat_pixels = (beat_seconds / max(view_duration, 0.001)) * bar_width
            beat_stride = 1
            while beat_pixels * beat_stride < 4.0 and beat_stride < 16:
                beat_stride *= 2
            first_beat = int(np.ceil((render_start - float(grid_anchor)) / (beat_seconds * beat_stride)))
            beat_number = first_beat * beat_stride
            cue_index = 0
            line_weight = max(1, min(3, int(self.cfg.get("vdj_beat_line_weight", 1))))
            while True:
                beat_time = float(grid_anchor) + (beat_number * beat_seconds)
                if beat_time > render_end:
                    break
                if beat_time >= render_start:
                    while cue_index + 1 < len(cues) and cues[cue_index + 1][0] <= beat_time:
                        cue_index += 1
                    region_color = cues[0][2] if cues else "#333333"
                    if cue_index < len(cues) and cues[cue_index][0] <= beat_time:
                        region_color = cues[cue_index][2]
                    x = bar_x0 + ((beat_time - view_start) / view_duration) * bar_width
                    is_bar = beat_number % 4 == 0
                    is_phrase_boundary, _phrase_number = _phrase_grid_marker(
                        beat_number,
                        phrase_bars,
                        phrase_offset_bars,
                    )
                    if not is_phrase_boundary:
                        line_options = {
                            "fill": ("#8BCFFF" if is_bar else "#36546F") if beats_mode else self._beat_mark_color(region_color),
                            "width": line_weight + (1 if beats_mode else 0),
                        }
                        if not is_bar:
                            line_options["stipple"] = "gray50"
                        self.canvas.create_line(x, top + 1, x, bottom - 1, **line_options)
                beat_number += beat_stride
        if live_position is not None and view_start <= float(live_position) <= view_end:
            play_x = bar_x0 + ((float(live_position) - view_start) / view_duration) * bar_width
            line_tag = f"playhead-line-{deck_id}" if deck_id is not None else "preview-playhead-line"
            arrow_tag = f"playhead-arrow-{deck_id}" if deck_id is not None else "preview-playhead-arrow"
            time_bg_tag = f"playhead-time-bg-{deck_id}" if deck_id is not None else "preview-playhead-time-bg"
            time_text_tag = f"playhead-time-text-{deck_id}" if deck_id is not None else "preview-playhead-time-text"
            badge_x = max(bar_x0 + 25.0, min(bar_x1 - 25.0, play_x))
            self.canvas.create_rectangle(badge_x - 25, top - 28, badge_x + 25, top - 15, fill="#111318", outline="#52525B", width=1, tags=(time_bg_tag,))
            self.canvas.create_text(badge_x, top - 21, text=self._time_text(live_position), fill="#FFFFFF" if high_readability else "#FAFAFA", font=("Segoe UI", 7 + readability_boost, "bold"), tags=(time_text_tag,))
            self.canvas.create_line(play_x, top - 9, play_x, bottom + 1, fill="#FFFFFF", width=2, tags=(line_tag,))
            self.canvas.create_polygon(play_x - 4, top - 10, play_x + 4, top - 10, play_x, top - 5, fill="#FFFFFF", outline="", tags=(arrow_tag,))
            if deck_id is not None:
                self.playhead_geometry[deck_id] = {
                    "bar_x0": bar_x0,
                    "bar_width": bar_width,
                    "top": top,
                    "bottom": bottom,
                    "view_start": view_start,
                    "view_duration": view_duration,
                    "scene_offset": 0.0,
                }
        if not compact or lane_height >= 88:
            time_y = y1 - (4 if compact else 7)
            self.canvas.create_text(bar_x0, time_y, anchor="w", text=self._time_text(view_start), fill="#D1D5DB" if high_readability else "#71717a", font=("Segoe UI", (6 if compact else 7) + readability_boost), tags=(header_tag,))
            self.canvas.create_text(bar_x1, time_y, anchor="e", text=self._time_text(view_end), fill="#D1D5DB" if high_readability else "#71717a", font=("Segoe UI", (6 if compact else 7) + readability_boost), tags=(header_tag,))
        if deck_id is not None:
            self.canvas.tag_raise(f"deck-control-{deck_id}")

    def draw(self):
        if not self.winfo_exists() or not hasattr(self, "canvas"):
            return
        self.canvas.delete("all")
        self.playhead_geometry = {}
        self.phrase_marker_geometry = {}
        self._update_window_title()
        self.last_scroll_refresh_at = time.monotonic()
        width = max(1, self.canvas.winfo_width())
        height = max(1, self.canvas.winfo_height())
        if self.player_mode or self.vdj_sync_var.get():
            deck_numbers = [1] if self.player_mode else ([self.deck_filter] if self.deck_filter is not None else list(range(1, self.cfg.get("vdj_deck_count", 2) + 1)))
            states = self.vdj_states or [
                {"deck": deck, "filepath": "", "duration": 0.0, "position": 0.0, "track": None}
                for deck in deck_numbers
            ]
            for index, state in enumerate(states):
                track = state.get("track")
                if track is None and state.get("filepath"):
                    track = self._find_track(state["filepath"])
                    state["track"] = track
                x0, x1, y0, y1 = self._lane_bounds(index, len(states))
                view_start, view_duration = self._timeline_window(track, state)
                before_items = set(self.canvas.find_all())
                self._draw_section_lane(
                    track, x0, x1, y0, y1,
                    "Player" if self.player_mode else f"Deck {state['deck']}", self._display_position(state), state.get("duration", 0.0),
                    view_start, view_duration, state["deck"],
                )
                for item_id in set(self.canvas.find_all()) - before_items:
                    tags = self.canvas.gettags(item_id)
                    is_static = any(tag.startswith("playhead-") or tag.startswith("deck-control-") or tag.startswith("lane-header-") for tag in tags)
                    if not is_static:
                        self.canvas.addtag_withtag(f"lane-scene-{state['deck']}", item_id)
                if self.drag_cue_deck == state["deck"] and self.drag_preview_position is not None:
                    geometry = self.playhead_geometry.get(state["deck"])
                    if geometry:
                        preview_x = geometry["bar_x0"] + ((self.drag_preview_position - view_start) / view_duration) * geometry["bar_width"]
                        preview_x = max(x0 + 40, min(x1 - 40, preview_x))
                        preview_y = max(10, geometry["top"] - 18)
                        preview_text = self._time_text(self.drag_preview_position)
                        self.canvas.create_rectangle(preview_x - 30, preview_y - 9, preview_x + 30, preview_y + 9, fill="#111111", outline="#f59e0b")
                        self.canvas.create_text(preview_x, preview_y, text=preview_text, fill="#fbbf24", font=("Segoe UI", 8, "bold"))
            if self.vdj_layout_var.get() == "Side by side" and len(states) >= 2:
                split_x = width * self.deck_split_ratio
                self.canvas.create_line(split_x, 0, split_x, height, fill="#71717a", width=2, stipple="gray50")
                self.canvas.create_rectangle(split_x - 3, height / 2 - 14, split_x + 3, height / 2 + 14, fill="#a1a1aa", outline="")
            return
        if not self.tracks:
            self.canvas.create_text(width / 2, height / 2, text="Colored section spans appear here during a cue scan.", fill="#71717a", font=("Segoe UI", 11))
            return
        self._draw_section_lane(self.tracks[self.current_index], 0, width, 0, height, "Track")


class StandaloneDeckEngine:
    def __init__(self, filepath, volume=100, audio_device="", audio_id=None):
        self.filepath = str(filepath)
        self.audio_device = str(audio_device or "")
        self.audio_id = audio_id
        self.process = None
        self.ipc_path = ""
        self.ipc_io = None
        self.ipc_stop = threading.Event()
        self.ipc_reader = None
        self.write_lock = threading.Lock()
        self.playing = False
        self.muted = False
        self.pitch_locked = False
        self.position = 0.0
        self.started_at = 0.0
        self.duration = 0.0
        self.volume = float(volume)
        self.speed = 1.0
        self._start()

    def _start(self):
        self.ipc_stop.clear()
        suffix = f"{os.getpid()}_{id(self)}"
        self.ipc_path = rf"\\.\pipe\ai_dj_dual_{suffix}" if os.name == "nt" else os.path.join(tempfile.gettempdir(), f"ai_dj_dual_{suffix}.sock")
        si = subprocess.STARTUPINFO() if os.name == "nt" else None
        if si:
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        player_args = [
            MPV_BIN, "--no-video", "--no-terminal", "--idle=yes",
            "--keep-open=yes", "--mute=no", "--force-window=no",
            f"--input-ipc-server={self.ipc_path}", f"--volume={self.volume}",
            "--audio-pitch-correction=no",
            "--cache=yes",
            "--cache-secs=8",
            "--demuxer-readahead-secs=4",
            "--demuxer-max-bytes=67108864",
            "--audio-buffer=0.12",
        ]
        if self.audio_device:
            player_args.append(f"--audio-device={self.audio_device}")
        if self.audio_id is not None:
            player_args.append(f"--aid={int(self.audio_id)}")
        player_args.extend(["--pause", self.filepath])
        self.process = subprocess.Popen(
            player_args,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            startupinfo=si,
        )
        register_mpv_process(self.process)
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline and self.process.poll() is None:
            try:
                if os.name == "nt":
                    self.ipc_io = os.open(self.ipc_path, os.O_RDWR | os.O_BINARY)
                    os.set_blocking(self.ipc_io, False)
                else:
                    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    sock.settimeout(0.5)
                    sock.connect(self.ipc_path)
                    self.ipc_io = sock
                self.ipc_reader = threading.Thread(target=self._drain_ipc, args=(self.ipc_io,), daemon=True)
                self.ipc_reader.start()
                self.command("observe_property", 77, "time-pos")
                self.command("observe_property", 78, "pause")
                return
            except OSError:
                time.sleep(0.05)
        raise RuntimeError("mpv IPC did not become available")

    def _drain_ipc(self, io):
        buffer = b""
        while not self.ipc_stop.is_set():
            try:
                if os.name == "nt":
                    data = os.read(io, 65536)
                else:
                    data = io.recv(4096)
                    if not data:
                        break
                if data:
                    buffer += data
                    lines = buffer.split(b"\n")
                    buffer = lines[-1]
                    for line in lines[:-1]:
                        try:
                            message = json.loads(line.decode("utf-8", errors="replace"))
                        except (TypeError, ValueError, json.JSONDecodeError):
                            continue
                        if message.get("event") != "property-change":
                            continue
                        if message.get("name") == "time-pos":
                            value = message.get("data")
                            if isinstance(value, (int, float)):
                                self.position = float(value)
                                if self.playing:
                                    self.started_at = time.monotonic()
                        elif message.get("name") == "pause":
                            value = message.get("data")
                            if isinstance(value, bool):
                                if value:
                                    self.playing = False
                                    self.started_at = 0.0
                                else:
                                    self.started_at = time.monotonic()
                                    self.playing = True
            except BlockingIOError:
                time.sleep(0.01)
            except socket.timeout:
                time.sleep(0.02)
            except OSError:
                break

    def command(self, *arguments):
        if self.ipc_io is None:
            raise RuntimeError("mpv IPC unavailable")
        payload = (json.dumps({"command": list(arguments)}, separators=(",", ":")) + "\n").encode("utf-8")
        with self.write_lock:
            if os.name == "nt":
                for attempt in range(8):
                    try:
                        os.write(self.ipc_io, payload)
                        break
                    except BlockingIOError:
                        if attempt == 7:
                            raise RuntimeError("mpv IPC buffer is busy")
                        time.sleep(0.01)
            else:
                self.ipc_io.sendall(payload)

    def play(self):
        if not self.alive:
            resume_at = self.position
            if self.ipc_io is not None:
                try:
                    if os.name == "nt":
                        os.close(self.ipc_io)
                    else:
                        self.ipc_io.close()
                except OSError:
                    pass
                self.ipc_io = None
                unregister_mpv_process(self.process)
            self._start()
            self.command("seek", resume_at, "absolute+exact")
        self.command("set_property", "mute", self.muted)
        self.command("set_property", "volume", self.volume)
        self.command("set_property", "speed", self.speed)
        self.command("set_property", "audio-pitch-correction", self.pitch_locked)
        self.command("set_property", "pause", False)
        self.started_at = time.monotonic()
        self.playing = True

    def pause(self):
        if not self.alive:
            self.playing = False
            raise RuntimeError("mpv is not running")
        self.position = self.current_position()
        self.command("set_property", "pause", True)
        self.started_at = 0.0
        self.playing = False

    def seek(self, position):
        self.position = max(0.0, float(position))
        self.command("seek", self.position, "absolute+exact")
        if self.playing:
            self.started_at = time.monotonic()

    def set_volume(self, volume):
        self.volume = max(0.0, min(200.0, float(volume)))
        if self.ipc_io is None:
            return
        self.command("set_property", "volume", self.volume)

    def set_speed(self, speed):
        self.speed = max(0.5, min(2.0, float(speed)))
        self.command("set_property", "speed", self.speed)

    def current_position(self):
        if self.playing:
            return self.position + max(0.0, time.monotonic() - self.started_at) * self.speed
        return self.position

    @property
    def alive(self):
        return self.process is not None and self.process.poll() is None

    def close(self):
        self.ipc_stop.set()
        try:
            if self.alive:
                self.command("quit")
                self.process.wait(timeout=1.5)
        except (OSError, RuntimeError, subprocess.TimeoutExpired):
            if self.alive:
                self.process.terminate()
        if self.ipc_io is not None:
            try:
                if os.name == "nt":
                    os.close(self.ipc_io)
                else:
                    self.ipc_io.close()
            except OSError:
                pass
        self.ipc_io = None


class StandaloneDualDeckPlayer(tk.Toplevel):
    def __init__(self, parent, track_a, track_b, on_close=None, audio_device="", embed_container=None):
        self.embedded = embed_container is not None
        super().__init__(
            parent,
            **({"use": embed_container.winfo_id()} if self.embedded else {}),
        )
        self.on_close = on_close
        self.track_a = track_a
        self.track_b = track_b
        self.engines = {}
        self.deck_vars = {}
        self.artwork_refs = {}
        self.closed = False
        self.auditions = {}
        self.volume_apply_after = None
        self.pending_mixer_volumes = None
        self.focused_deck = "a"
        self.audio_device = str(audio_device or "")
        self.configure(bg=THEME["body"])
        if not self.embedded:
            self.title("AI DJ Standalone Dual-Deck Player")
            self.geometry("1220x720")
            self.minsize(1160, 720)
            _enable_windows_dark_title_bar(self)
            self.after(100, lambda: _enable_windows_dark_title_bar(self))
            _set_app_icon(self)
            self.protocol("WM_DELETE_WINDOW", self.close)
        container = ttk.Frame(self, padding=0 if self.embedded else 14)
        container.pack(fill="both", expand=True)
        decks = ttk.Frame(container)
        decks.pack(fill="both", expand=True)
        try:
            self._build_deck(decks, "a", track_a)
            self._build_deck(decks, "b", track_b)
        except Exception:
            for engine in self.engines.values():
                engine.close()
            self.destroy()
            raise
        mixer_card = RoundedCard(container, padding=(10, 7), height=84)
        mixer_card.pack(fill="x", pady=(8, 0))
        mixer_card.pack_propagate(False)
        mixer = mixer_card.content
        mixer_row = ttk.Frame(mixer, style="Card.TFrame")
        mixer_row.pack(fill="x")
        mixer_row.configure(height=66)
        mixer_row.pack_propagate(False)
        self.mixer_controls = ttk.Frame(mixer_row, style="Card.TFrame")
        mixer_controls = self.mixer_controls
        mixer_controls.place(relx=0.0, rely=0.0, relwidth=1.0, height=48)
        ttk.Label(mixer_controls, text="A").place(relx=0.5, x=-112, rely=0.56, anchor="e")
        self.crossfader_var = tk.DoubleVar(value=0.5)
        self.crossfader_slider = SegmentedVolumeSlider(
            mixer_controls,
            variable=self.crossfader_var,
            command=self.apply_crossfader,
            width=200,
            height=18,
            from_=0.0,
            to=1.0,
            full_width_accent=True,
        )
        self.crossfader_slider.place(relx=0.5, rely=0.56, anchor="center")
        self.crossfader_slider.bind(
            "<Double-Button-1>",
            lambda _event: self.center_crossfader(),
            add="+",
        )
        ttk.Label(mixer_controls, text="B").place(relx=0.5, x=112, rely=0.56, anchor="w")
        mixer_action_controls = ttk.Frame(mixer_row, style="Card.TFrame")
        mixer_action_controls.place(
            relx=0.5,
            x=148,
            rely=0.42,
            anchor="w",
        )
        ttk.Button(
            mixer_action_controls,
            text="Center",
            command=self.center_crossfader,
        ).pack(side="left")
        ttk.Button(
            mixer_action_controls,
            text="Sync B → A",
            command=self.sync_b_to_a,
        ).pack(side="left", padx=(6, 0))
        ttk.Button(
            mixer_action_controls,
            text="Reset Speeds",
            command=self.reset_deck_speeds,
        ).pack(side="left", padx=(6, 0))
        contour_controls = ttk.Frame(mixer_row, style="Card.TFrame")
        contour_controls.place(relx=0.5, x=-245, rely=0.42, anchor="center")
        ttk.Label(contour_controls, text="Smooth", style="Card.TLabel").pack(side="left", padx=(0, 6))
        self.crossfader_contour_var = tk.DoubleVar(value=0.0)
        self.crossfader_contour_knob = RotaryKnob(
            contour_controls,
            variable=self.crossfader_contour_var,
            command=self.apply_crossfader,
            size=30,
        )
        self.crossfader_contour_knob.pack(side="left")
        ttk.Label(contour_controls, text="Cut", style="Card.TLabel").pack(side="left", padx=(6, 0))
        Tooltip(
            self.crossfader_contour_knob,
            "Crossfader contour: Smooth blends gradually; Cut makes the fade fast and scratch-like. Double-click for maximum cut.",
        )
        self.mixer_status_var = tk.StringVar(value="Mixer · Full-volume crossfader centered")
        mixer_status_pill, _mixer_status_label = create_pill_label(
            mixer_row,
            textvariable=self.mixer_status_var,
            text_color=THEME["muted"],
            font=("Segoe UI", 9),
            padx=8,
            fill=THEME["card"],
            border=THEME["card"],
        )
        mixer_status_pill.place(relx=0.5, rely=0.86, anchor="center")
        self.apply_crossfader()
        self.bind("<Up>", lambda _event: self.step_deck_audition(self.focused_deck, -1))
        self.bind("<Down>", lambda _event: self.step_deck_audition(self.focused_deck, 1))
        self.bind("<space>", lambda _event: self.start_deck_audition(self.focused_deck))
        self.after(250, self._tick)
        self.after_idle(lambda: attach_control_tooltips(self))

    def _build_deck(self, parent, side, track):
        filepath = str(track.get("filepath", ""))
        if not filepath or not os.path.isfile(filepath):
            raise RuntimeError("Dual-deck playback requires two readable local audio files")
        meter_future = prefetch_meter_levels(filepath)
        engine = StandaloneDeckEngine(filepath, 100.0, self.audio_device)
        self.engines[side] = engine
        deck_card = RoundedCard(parent, padding=(12, 12))
        deck_card.pack(side="left", fill="both", expand=True, padx=(0, 4) if side == "a" else (4, 0))
        outer_frame = deck_card.content
        vu_meter = DeckVuMeter(outer_frame, height=130)
        vu_meter.place(relx=1.0, x=-142, y=0, anchor="ne")
        pitch_var = tk.DoubleVar(value=0.0)
        pitch_locked_var = tk.BooleanVar(value=False)
        pitch_text_var = tk.StringVar(value="+0.0%")
        pitch_controls = ttk.Frame(outer_frame, style="Card.TFrame")
        pitch_controls.place(relx=1.0, x=-174, y=8, anchor="ne")
        ttk.Label(
            pitch_controls,
            text="Pitch",
            style="Card.TLabel",
            anchor="center",
        ).pack(pady=(0, 2))
        pitch_slider = SegmentedPitchSlider(
            pitch_controls,
            variable=pitch_var,
            command=lambda value, s=side: self.set_deck_pitch(s, float(value)),
            width=22,
            height=66,
        )
        pitch_slider.pack()
        ttk.Label(
            pitch_controls,
            textvariable=pitch_text_var,
            style="Card.TLabel",
            width=6,
            anchor="center",
        ).pack(pady=(2, 2))
        pitch_lock_button = ttk.Button(
            pitch_controls,
            text="Lock",
            command=lambda s=side: self.toggle_deck_pitch_lock(s),
            width=4,
        )
        pitch_lock_button.pack()
        artwork_ref = load_track_artwork(filepath)
        artwork_label = tk.Label(
            outer_frame,
            image=artwork_ref,
            bg=THEME["card"],
            bd=0,
            highlightthickness=0,
        )
        artwork_label.place(relx=1.0, x=-6, y=0, anchor="ne")
        try:
            embedded_artwork = _embedded_artwork_data(filepath)
        except (OSError, ValueError, TypeError, AttributeError):
            embedded_artwork = None
        if not embedded_artwork:
            def fetch_online_artwork(
                attempt=1,
                track_path=filepath,
                target_side=side,
                target_label=artwork_label,
                title_hint=track.get("title", ""),
                artist_hint=track.get("artist", ""),
            ):
                image = fetch_online_track_artwork(
                    track_path,
                    title_hint=title_hint,
                    artist_hint=artist_hint,
                )
                if image is None:
                    if attempt < 2:
                        try:
                            self.after(
                                3500,
                                lambda: threading.Thread(
                                    target=fetch_online_artwork,
                                    args=(attempt + 1,),
                                    daemon=True,
                                ).start(),
                            )
                        except tk.TclError:
                            pass
                    return

                def apply_online_artwork():
                    if not self.winfo_exists() or not target_label.winfo_exists():
                        return
                    photo = ImageTk.PhotoImage(image)
                    self.artwork_refs[f"{target_side}_online"] = photo
                    target_label.configure(image=photo)

                try:
                    self.after(0, apply_online_artwork)
                except tk.TclError:
                    pass

            threading.Thread(target=fetch_online_artwork, daemon=True).start()
        frame = ttk.Frame(outer_frame, style="Card.TFrame")
        frame.place(
            relx=0.5,
            rely=0.5,
            relwidth=1.0,
            relheight=1.0,
            anchor="center",
        )
        title = track.get("title") or os.path.basename(filepath)
        if track.get("artist"):
            title = f"{track['artist']} — {title}"
        ttk.Label(frame, text=f"Deck {side.upper()} · {title}", style="Section.TLabel").pack(anchor="w")
        stats = f"{float(track.get('bpm', 0) or 0):.1f} BPM  ·  {track.get('key') or 'Key unavailable'}"
        ttk.Label(frame, text=stats, style="Card.TLabel").pack(anchor="w", pady=(3, 8))
        transport = ttk.Frame(frame, style="Card.TFrame")
        transport.pack(fill="x")
        play_var = tk.StringVar(value="Play")
        play_button = ttk.Button(
            transport,
            text="Play",
            command=lambda s=side: self.toggle_deck(s),
            style="Accent.TButton",
            width=5,
        )
        play_button.configure(bg_color=THEME["card"], border_color="#40516A")
        play_button.pack(side="left")
        ttk.Button(transport, text="Restart", command=lambda s=side: self.seek_deck(s, 0.0), width=6).pack(side="left", padx=(5, 0))
        position_var = tk.DoubleVar(value=0.0)
        position_scale = SegmentedVolumeSlider(
            transport,
            variable=position_var,
            command=lambda value, s=side: self.seek_deck(s, float(value)),
            width=104,
            height=18,
            from_=0.0,
            to=max(1.0, float(track.get("duration", 0.0) or 1.0)),
        )
        position_scale.pack(side="left", padx=(10, 0))
        time_var = tk.StringVar(value="0:00")
        speed_var = tk.StringVar(value="1.00×")
        ttk.Label(transport, textvariable=time_var, width=5).pack(side="left", padx=(6, 0))
        mute_button = ctk.CTkButton(
            transport,
            text="",
            image=_ui_control_icon("speaker"),
            command=lambda s=side: self.toggle_deck_mute(s),
            width=28,
            height=28,
            corner_radius=8,
            fg_color="transparent",
            hover_color=THEME["control_hover"],
            border_width=0,
            bg_color=THEME["card"],
        )
        mute_button.pack(side="left", padx=(5, 2))
        volume_var = tk.DoubleVar(value=1.0)
        SegmentedVolumeSlider(
            transport,
            variable=volume_var,
            command=lambda value, s=side: self.set_deck_volume(s, float(value)),
            width=104,
            height=18,
            from_=0.0,
            to=1.0,
        ).pack(side="left")
        volume_text = tk.StringVar(value=f"{int(round(volume_var.get() * 100))}%")
        volume_pill = PillReadout(
            transport,
            textvariable=volume_text,
            width=64,
            height=28,
            fill=THEME["control"],
            font=("Segoe UI", 10, "bold"),
            text_color="#FFFFFF",
        )
        volume_pill.pack(side="left", padx=(5, 0))
        ttk.Label(frame, textvariable=speed_var, style="Card.TLabel").pack(anchor="w", pady=(4, 6))
        audition_row = ttk.Frame(frame, style="Card.TFrame")
        audition_row.pack(fill="x", pady=(0, 6))
        source_var = tk.StringVar(value="Current")
        window_var = tk.StringVar(value="8s")
        ttk.Label(audition_row, text="Audition:").pack(side="left")
        ttk.Combobox(audition_row, textvariable=source_var, values=["Current", "AI", "Existing VDJ"], state="readonly", width=11).pack(side="left", padx=(4, 0))
        ttk.Combobox(audition_row, textvariable=window_var, values=["4s", "6s", "8s"], state="readonly", width=4).pack(side="left", padx=(4, 0))
        ttk.Button(audition_row, text="◀", width=3, command=lambda s=side: self.step_deck_audition(s, -1)).pack(side="left", padx=(6, 0))
        ttk.Button(audition_row, text="Preview", command=lambda s=side: self.start_deck_audition(s)).pack(side="left", padx=(3, 0))
        ttk.Button(audition_row, text="▶", width=3, command=lambda s=side: self.step_deck_audition(s, 1)).pack(side="left", padx=(3, 0))
        ttk.Button(audition_row, text="Stop", command=lambda s=side: self.stop_deck_audition(s)).pack(side="left", padx=(3, 0))
        beat_bar_indicator = BeatBarIndicator(
            outer_frame,
            width=128,
            height=70,
            playback_provider=lambda s=side: self._beat_indicator_playback(s),
            phrase_bars=16,
            compact=True,
        )

        def position_beat_bar_indicator(_event=None):
            pitch_left = pitch_controls.winfo_rootx()
            if pitch_left <= 0:
                target_x = max(0, outer_frame.winfo_width() - 311)
            else:
                target_x = pitch_left - outer_frame.winfo_rootx() - 132
            beat_bar_indicator.place(x=max(0, target_x), y=8)

        outer_frame.bind("<Configure>", position_beat_bar_indicator, add="+")
        outer_frame.after_idle(position_beat_bar_indicator)
        outer_frame.after(100, position_beat_bar_indicator)
        cue_panel = ttk.Frame(frame, style="Card.TFrame")
        cue_panel.pack(fill="both", expand=True, pady=(0, 8))
        cue_panel.rowconfigure(0, weight=1)
        self._populate_deck_cues(cue_panel, side, track)
        self.deck_vars[side] = {
            "track": track, "play_var": play_var, "position_var": position_var,
            "position_scale": position_scale, "time_var": time_var, "speed_var": speed_var,
            "source_var": source_var, "window_var": window_var, "cue_index": 0,
            "volume_var": volume_var, "volume_text": volume_text, "volume_pill": volume_pill,
            "play_button": play_button, "mute_button": mute_button,
            "artwork_ref": artwork_ref,
            "artwork_label": artwork_label,
            "vu_meter": vu_meter,
            "beat_bar_indicator": beat_bar_indicator,
            "cue_panel": cue_panel,
            "pitch_var": pitch_var,
            "pitch_text_var": pitch_text_var,
            "pitch_controls": pitch_controls,
            "pitch_slider": pitch_slider,
            "pitch_locked_var": pitch_locked_var,
            "pitch_lock_button": pitch_lock_button,
            "meter_future": meter_future,
            "meter_levels": None,
            "vu_levels": (0.0, 0.0),
        }
        artwork_label.lift()
        vu_meter.tk.call("raise", vu_meter._w)
        pitch_controls.lift()
        beat_bar_indicator.tk.call("raise", beat_bar_indicator._w)
        frame.bind("<Button-1>", lambda _event, s=side: setattr(self, "focused_deck", s))

    def _beat_indicator_playback(self, side):
        engine = self.engines.get(side)
        state = self.deck_vars.get(side)
        if engine is None or state is None:
            return None
        track = state.get("track")
        return (
            engine.current_position(),
            track.get("bpm", 0.0) if isinstance(track, dict) else 0.0,
            track.get("grid_anchor") if isinstance(track, dict) else None,
            bool(engine.playing),
            engine.speed if engine.playing else 0.0,
        )

    @staticmethod
    def _track_cues(track):
        if not isinstance(track, dict):
            return []
        for key in ("ai_cues", "cues", "existing_cues"):
            cues = track.get(key)
            if isinstance(cues, (list, tuple)) and cues:
                return list(cues)
        return []

    def _populate_deck_cues(self, cue_panel, side, track):
        for child in cue_panel.winfo_children():
            child.destroy()
        cues = sorted(
            self._track_cues(track),
            key=lambda cue: float(cue[0]),
        )
        if not cues:
            ttk.Label(
                cue_panel,
                text="No saved cues. Analyze the track first for instant cue audition.",
                style="Card.TLabel",
            ).grid(row=1, column=0, columnspan=4, sticky="nw")
            return
        for index, cue in enumerate(cues[:12]):
            row = index // 4 + 1
            column = index % 4
            cue_color = cue[2] if len(cue) > 2 else "#30363D"
            button = WaveCueButton(
                cue_panel,
                cue[1],
                cue_color,
                AutoCueApp._format_duration(float(cue[0])),
                command=lambda s=side, p=float(cue[0]): self.play_from_cue(s, p),
                height=48,
            )
            button.grid(row=row, column=column, sticky="nsew", padx=2, pady=2)
        for column in range(4):
            cue_panel.columnconfigure(column, weight=1)

    def update_deck_track(self, side, track):
        state = self.deck_vars.get(side)
        if state is None or not isinstance(track, dict):
            return
        state["track"] = dict(track)
        if side == "a":
            self.track_a = dict(track)
        else:
            self.track_b = dict(track)
        self._populate_deck_cues(state["cue_panel"], side, track)

    def _set_deck_play_ui(self, side, playing):
        state = self.deck_vars.get(side)
        if state is None:
            return
        label = "Pause" if playing else "Play"
        state["play_var"].set(label)
        state["play_button"].configure(text=label)

    def set_deck_volume(self, side, value):
        volume = max(0.0, min(1.0, float(value)))
        state = self.deck_vars.get(side)
        if state is None:
            return
        state["volume_var"].set(volume)
        state["volume_text"].set(f"{int(round(volume * 100))}%")
        self.apply_crossfader()

    def set_deck_pitch(self, side, value):
        pitch = max(-8.0, min(8.0, float(value)))
        state = self.deck_vars.get(side)
        engine = self.engines.get(side)
        if state is None or engine is None:
            return
        speed = 1.0 + pitch / 100.0
        try:
            engine.set_speed(speed)
        except (OSError, RuntimeError) as exc:
            self.mixer_status_var.set(str(exc))
            return
        state["pitch_var"].set(pitch)
        state["pitch_text_var"].set(f"{pitch:+.1f}%")
        state["speed_var"].set(f"{speed:.2f}×")
        self.mixer_status_var.set(
            f"Deck {side.upper()} pitch {pitch:+.1f}%"
        )

    def toggle_deck_pitch_lock(self, side):
        engine = self.engines.get(side)
        state = self.deck_vars.get(side)
        if engine is None or state is None:
            return
        engine.pitch_locked = not engine.pitch_locked
        try:
            engine.command(
                "set_property",
                "audio-pitch-correction",
                engine.pitch_locked,
            )
        except (OSError, RuntimeError) as exc:
            self.mixer_status_var.set(str(exc))
            return
        state["pitch_locked_var"].set(engine.pitch_locked)
        state["pitch_lock_button"].configure(
            text="Locked" if engine.pitch_locked else "Lock",
            fg_color="#2786F3" if engine.pitch_locked else "#2A3442",
            hover_color="#3B94FF" if engine.pitch_locked else "#34465A",
        )
        self.mixer_status_var.set(
            f"Deck {side.upper()} pitch lock "
            f"{'enabled' if engine.pitch_locked else 'disabled'}"
        )

    def toggle_deck_mute(self, side):
        engine = self.engines[side]
        state = self.deck_vars.get(side)
        if state is None:
            return
        engine.muted = not engine.muted
        try:
            engine.command("set_property", "mute", engine.muted)
        except (OSError, RuntimeError) as exc:
            self.mixer_status_var.set(str(exc))
            return
        state["mute_button"].configure(
            image=_ui_control_icon(
                "speaker_muted" if engine.muted else "speaker"
            )
        )
        self.mixer_status_var.set(
            f"Deck {side.upper()} {'muted' if engine.muted else 'unmuted'}"
        )

    def toggle_deck(self, side):
        engine = self.engines[side]
        try:
            if engine.playing:
                engine.pause()
            else:
                engine.play()
            self.mixer_status_var.set(
                f"Deck {side.upper()} {'playing' if engine.playing else 'paused'} · {engine.volume:.0f}%"
            )
        except (OSError, RuntimeError) as exc:
            self.mixer_status_var.set(str(exc))
        self._set_deck_play_ui(side, engine.playing)

    def seek_deck(self, side, position):
        try:
            self.engines[side].seek(position)
            self.deck_vars[side]["position_var"].set(position)
        except (OSError, RuntimeError) as exc:
            self.mixer_status_var.set(str(exc))

    def play_from_cue(self, side, position):
        self.focused_deck = side
        try:
            self.engines[side].seek(position)
            self.engines[side].play()
            self._set_deck_play_ui(side, True)
        except (OSError, RuntimeError) as exc:
            self.mixer_status_var.set(str(exc))

    def _audition_cues_for_deck(self, side):
        state = self.deck_vars[side]
        source = state["source_var"].get()
        track = state["track"]
        if source == "AI":
            cues = track.get("ai_cues", [])
        elif source == "Existing VDJ":
            cues = track.get("existing_cues", [])
        else:
            cues = track.get("cues", [])
        return sorted([tuple(cue) for cue in cues], key=lambda cue: float(cue[0]))

    @staticmethod
    def _nearest_cue(cues, target, index):
        if index < len(cues) and str(cues[index][1]).casefold() == str(target[1]).casefold():
            return cues[index]
        matches = [cue for cue in cues if str(cue[1]).casefold() == str(target[1]).casefold()]
        return min(matches, key=lambda cue: abs(float(cue[0]) - float(target[0]))) if matches else None

    def step_deck_audition(self, side, direction):
        self.focused_deck = side
        cues = self._audition_cues_for_deck(side)
        if not cues:
            self.mixer_status_var.set(f"Deck {side.upper()} has no cues in the selected source")
            return
        state = self.deck_vars[side]
        state["cue_index"] = max(0, min(len(cues) - 1, int(state.get("cue_index", 0)) + int(direction)))
        self._update_deck_audition_text(side, cues[state["cue_index"]], state["cue_index"])
        if side in self.auditions:
            self.start_deck_audition(side)

    def _update_deck_audition_text(self, side, cue, index):
        track = self.deck_vars[side]["track"]
        ai = list(track.get("ai_cues", []))
        existing = list(track.get("existing_cues", []))
        if ai and existing:
            ai_cue = self._nearest_cue(ai, cue, index)
            existing_cue = self._nearest_cue(existing, cue, index)
            if ai_cue and existing_cue:
                delta = float(ai_cue[0]) - float(existing_cue[0])
                self.mixer_status_var.set(
                    f"Deck {side.upper()} · {cue[1]} · AI {StandaloneDualDeckPlayer._time_text(ai_cue[0])} · "
                    f"Existing {StandaloneDualDeckPlayer._time_text(existing_cue[0])} · Δ {delta:+.2f}s"
                )
                return
        self.mixer_status_var.set(f"Deck {side.upper()} · {cue[1]} · {StandaloneDualDeckPlayer._time_text(cue[0])}")

    def start_deck_audition(self, side):
        self.focused_deck = side
        cues = self._audition_cues_for_deck(side)
        if not cues:
            self.mixer_status_var.set(f"Deck {side.upper()} has no cues in the selected source")
            return
        state = self.deck_vars[side]
        index = max(0, min(len(cues) - 1, int(state.get("cue_index", 0))))
        cue = cues[index]
        seconds = float(str(state["window_var"].get()).rstrip("s"))
        duration = float(state["track"].get("duration", 0.0) or 0.0)
        start = max(0.0, float(cue[0]) - seconds / 2.0)
        end = min(duration, float(cue[0]) + seconds / 2.0) if duration > 0 else float(cue[0]) + seconds / 2.0
        try:
            self.engines[side].seek(start)
            self.engines[side].play()
            self._set_deck_play_ui(side, True)
            self.auditions[side] = {
                "start": start,
                "end": end,
                "index": index,
                "seconds": seconds,
                "started_at": time.monotonic(),
            }
            self._update_deck_audition_text(side, cue, index)
        except (OSError, RuntimeError) as exc:
            self.mixer_status_var.set(str(exc))

    def stop_deck_audition(self, side):
        if side not in self.engines:
            return
        try:
            self.engines[side].pause()
            self._set_deck_play_ui(side, False)
            self.mixer_status_var.set(f"Deck {side.upper()} stopped")
        except (OSError, RuntimeError) as exc:
            self.mixer_status_var.set(str(exc))
        self.auditions.pop(side, None)

    def apply_crossfader(self, _value=None):
        x = max(0.0, min(1.0, float(self.crossfader_var.get())))
        state_a = self.deck_vars.get("a")
        state_b = self.deck_vars.get("b")
        deck_a = max(0.0, min(1.0, float(state_a["volume_var"].get()))) if state_a else 1.0
        deck_b = max(0.0, min(1.0, float(state_b["volume_var"].get()))) if state_b else 1.0
        contour = max(0.0, min(1.0, float(self.crossfader_contour_var.get())))
        contour_power = 1.0 + 5.0 * contour
        fade_a = min(1.0, 2.0 * (1.0 - x)) ** contour_power
        fade_b = min(1.0, 2.0 * x) ** contour_power
        left = 100.0 * deck_a * fade_a
        right = 100.0 * deck_b * fade_b
        self.pending_mixer_volumes = (left, right)
        contour_name = "Smooth" if contour < 0.34 else "Cut" if contour > 0.66 else "Blend"
        self.mixer_status_var.set(f"Mixer · A {left:.0f}% · B {right:.0f}% · {contour_name}")
        if self.volume_apply_after is not None:
            try:
                self.after_cancel(self.volume_apply_after)
            except tk.TclError:
                pass
        self.volume_apply_after = self.after(35, self._apply_pending_mixer_volumes)

    def _apply_pending_mixer_volumes(self):
        self.volume_apply_after = None
        pending = self.pending_mixer_volumes
        self.pending_mixer_volumes = None
        if pending is None:
            return
        left, right = pending
        try:
            self.engines["a"].set_volume(left)
            self.engines["b"].set_volume(right)
        except (OSError, RuntimeError) as exc:
            self.mixer_status_var.set(str(exc))

    def center_crossfader(self):
        self.crossfader_var.set(0.5)
        self.apply_crossfader()

    def sync_b_to_a(self):
        bpm_a = float(self.track_a.get("bpm", 0) or 0)
        bpm_b = float(self.track_b.get("bpm", 0) or 0)
        if bpm_a <= 0 or bpm_b <= 0:
            self.mixer_status_var.set("BPM sync unavailable; add BPM tags or use VirtualDJ-analyzed tracks")
            return
        ratio = bpm_a / bpm_b
        if ratio < 0.66:
            ratio *= 2.0
        elif ratio > 1.5:
            ratio /= 2.0
        try:
            self.engines["b"].set_speed(ratio)
            self.deck_vars["b"]["speed_var"].set(f"{ratio:.2f}× · synced to A")
            self.deck_vars["b"]["pitch_var"].set(max(-8.0, min(8.0, (ratio - 1.0) * 100.0)))
            self.deck_vars["b"]["pitch_text_var"].set(
                f"{self.deck_vars['b']['pitch_var'].get():+.1f}%"
            )
            self.mixer_status_var.set(f"Deck B synced to {bpm_a:.1f} BPM ({(ratio - 1.0) * 100:+.1f}%)")
        except (OSError, RuntimeError) as exc:
            self.mixer_status_var.set(str(exc))

    def reset_deck_speeds(self):
        try:
            for side in ("a", "b"):
                self.engines[side].set_speed(1.0)
                self.deck_vars[side]["speed_var"].set("1.00×")
                self.deck_vars[side]["pitch_var"].set(0.0)
                self.deck_vars[side]["pitch_text_var"].set("+0.0%")
            self.mixer_status_var.set("Deck speeds reset")
        except (OSError, RuntimeError) as exc:
            self.mixer_status_var.set(str(exc))

    def _tick(self):
        if self.closed:
            return
        for side in ("a", "b"):
            engine = self.engines.get(side)
            state = self.deck_vars.get(side)
            if not engine or not state:
                continue
            if not engine.alive:
                engine.playing = False
                self._set_deck_play_ui(side, False)
                self.mixer_status_var.set(f"Deck {side.upper()} player stopped unexpectedly")
                continue
            position = min(float(state["track"].get("duration", 0.0) or 1.0), engine.current_position())
            state["position_var"].set(position)
            state["time_var"].set(self._time_text(position))
            meter = state.get("vu_meter")
            if meter is not None:
                if engine.playing and not engine.muted:
                    if state.get("meter_levels") is None:
                        future = state.get("meter_future")
                        if future is not None and future.done():
                            try:
                                state["meter_levels"] = future.result()
                            except Exception:
                                state["meter_levels"] = []
                    meter_levels = state.get("meter_levels") or []
                    if meter_levels:
                        duration = max(0.001, float(state["track"].get("duration", 0.0) or 0.0))
                        center_index = int((position / duration) * (len(meter_levels) - 1))
                        samples = meter_levels[max(0, center_index - 1):center_index + 2]
                        left_target = max(float(sample[0]) for sample in samples)
                        right_target = max(float(sample[1]) for sample in samples)
                        volume = max(
                            0.0,
                            min(1.0, float(state["volume_var"].get())),
                        )
                        previous_left, previous_right = state.get("vu_levels", (0.0, 0.0))
                        left_target *= volume
                        right_target *= volume
                        left_rate = 0.78 if left_target >= previous_left else 0.34
                        right_rate = 0.74 if right_target >= previous_right else 0.32
                        left = previous_left + (left_target - previous_left) * left_rate
                        right = previous_right + (right_target - previous_right) * right_rate
                    else:
                        previous_left, previous_right = state.get("vu_levels", (0.0, 0.0))
                        left = previous_left * 0.72
                        right = previous_right * 0.72
                    state["vu_levels"] = (left, right)
                else:
                    previous_left, previous_right = state.get("vu_levels", (0.0, 0.0))
                    left = previous_left * 0.65
                    right = previous_right * 0.65
                    if left < 0.01:
                        left = 0.0
                    if right < 0.01:
                        right = 0.0
                    state["vu_levels"] = (left, right)
                meter.set_levels(left, right)
            audition = self.auditions.get(side)
            if audition is not None and time.monotonic() - float(audition.get("started_at", time.monotonic())) >= float(audition.get("seconds", audition.get("end", position + 1.0) - audition.get("start", position))):
                self.stop_deck_audition(side)
        self.after(50, self._tick)

    @staticmethod
    def _time_text(seconds):
        seconds = max(0, int(seconds))
        return f"{seconds // 60}:{seconds % 60:02d}"

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.volume_apply_after is not None:
            try:
                self.after_cancel(self.volume_apply_after)
            except tk.TclError:
                pass
            self.volume_apply_after = None
        for engine in self.engines.values():
            engine.close()
        if self.on_close:
            self.on_close()
        self.destroy()


class StemMashupRow(ttk.Frame):
    STEM_LABELS = ("Vocal", "Hi-hat", "Bass", "Instr.", "Kick")

    def __init__(
        self,
        master,
        row_number,
        audio_device="",
        device="cpu",
        select_command=None,
        transport_toggle_command=None,
    ):
        super().__init__(master, style="Card.TFrame", padding=(8, 5))
        self.row_number = row_number
        self.select_command = select_command
        self.transport_toggle_command = transport_toggle_command
        self.waveform_changed_command = None
        self.audio_device = str(audio_device or "")
        self.device = device
        self.master_volume_provider = None
        self.filepath = ""
        self.stem_filepath = ""
        self.duration = 0.0
        self.bpm = 0.0
        self.grid_anchor = None
        self.engines = {}
        self.playing = False
        self.playback_speed = 1.0
        self.separating = False
        self.position = 0.0
        self.meter_levels = []
        self.meter_future = None
        self.stem_waveform_futures = {}
        self.stem_gain_factors = {
            label: 1.0 for label in self.STEM_LABELS
        }
        self._stem_gains_calculated = False
        self.vu_level = 0.0
        self.selected = False
        self.clip_offset = 0.0
        self.clip_width = 0.33
        self.lane_index = row_number - 1
        self.clip_y = (row_number - 1) / 8.0 + 0.006
        self.clip_height = 0.105
        self._clip_drag = None
        self.stem_vars = {}
        self.stem_sliders = {}
        self.stem_mode_var = tk.StringVar(value="All")
        self.keep_loop_alive_var = tk.BooleanVar(value=True)
        self.stay_on_var = tk.BooleanVar(value=False)
        self._reloop_visual_state = True
        self.row_volume_var = tk.DoubleVar(value=1.0)
        self.file_var = tk.StringVar(value="Drop an MP3 or .vdjstems file here")
        self.time_var = tk.StringVar(value="0:00")
        self.status_var = tk.StringVar(value="Empty")
        self.play_var = tk.StringVar(value="▶")
        self.timeline_started = False
        self.timeline_enabled = True
        self.independent_play = False
        self.loop_enabled = False
        self.loop_regions = []
        self.active_loop_index = 0
        self.loop_has_crossed = False
        self.loop_audio_armed = False
        self.stay_on_released_index = None
        self._last_loop_reassert_at = 0.0
        self.transport_position_provider = None
        self.source_start = 0.0
        self.source_end = 1.0
        self.selection_start = None
        self.selection_end = None

        self.configure(width=366)
        self.grid_propagate(False)
        self.columnconfigure(2, weight=1)
        self.columnconfigure(3, weight=0)
        self.row_label = tk.Label(
            self,
            text=f"{row_number:02d}",
            width=3,
            bg=THEME["card"],
            fg=THEME["text"],
            font=("Segoe UI", 10, "bold"),
            cursor="hand2",
        )
        self.row_label.grid(
            row=0,
            column=0,
            rowspan=3,
            sticky="nsw",
            padx=(0, 6),
        )
        self.row_label.bind("<Button-1>", self.select)
        self.row_label.bind("<Double-Button-1>", self.double_click_toggle)
        self.bind("<Double-Button-1>", self.double_click_toggle)
        ttk.Button(
            self,
            text="Load",
            command=self.pick_file,
            width=5,
        ).grid(row=0, column=1, sticky="w")
        ttk.Button(
            self,
            textvariable=self.play_var,
            command=self.toggle_play,
            width=3,
        ).grid(row=0, column=2, sticky="w", padx=(4, 0))
        self.keep_loop_widget = ttk.Button(
            self,
            text="Loop",
            command=self._cycle_loop_mode,
            width=8,
        )
        self.keep_loop_widget.grid(
            row=0,
            column=3,
            sticky="w",
            padx=(4, 0),
        )
        ttk.Button(
            self,
            text="×",
            command=self.clear,
            width=2,
        ).grid(row=0, column=4, sticky="w", padx=(5, 0))
        ttk.Label(
            self,
            text="Vol",
            style="Card.TLabel",
            font=("Segoe UI", 7),
        ).grid(row=0, column=5, sticky="s")
        self.row_volume_slider = SegmentedPitchSlider(
            self,
            variable=self.row_volume_var,
            command=self.set_row_volume,
            width=18,
            height=46,
            from_=0.0,
            to=1.0,
            reset_value=1.0,
            decimal_places=2,
        )
        self.row_volume_slider.grid(
            row=1,
            column=5,
            rowspan=3,
            sticky="ns",
            padx=(2, 0),
            pady=(1, 0),
        )
        self.vu_meter = HorizontalVuMeter(self, width=234, height=16)
        self.vu_meter.grid(
            row=1,
            column=1,
            columnspan=4,
            sticky="ew",
            pady=(2, 0),
            padx=(0, 0),
        )

        stem_frame = ttk.Frame(self, style="Card.TFrame")
        stem_frame.grid(
            row=2,
            column=1,
            columnspan=3,
            sticky="ew",
            padx=(0, 2),
            pady=(2, 0),
        )
        for column, label in enumerate(self.STEM_LABELS):
            ttk.Label(
                stem_frame,
                text=label,
                style="Card.TLabel",
                font=("Segoe UI", 7),
            ).grid(row=0, column=column, padx=2)
            variable = tk.DoubleVar(value=1.0)
            slider = RotaryKnob(
                stem_frame,
                variable=variable,
                command=lambda value, name=label: self.set_stem_volume(name, value),
                size=26,
            )
            slider.grid(row=1, column=column, padx=2)
            slider.set_enabled(False)
            self.stem_vars[label] = variable
            self.stem_sliders[label] = slider
        ttk.Label(
            stem_frame,
            text="Mode",
            style="Card.TLabel",
            font=("Segoe UI", 7),
        ).grid(row=0, column=5, padx=(1, 0), pady=(0, 0))
        stem_mode = ttk.Combobox(
            stem_frame,
            textvariable=self.stem_mode_var,
            values=("All", "Vocal", "Hi-hat", "Bass", "Instr.", "Kick"),
            state="readonly",
            width=8,
        )
        stem_mode.grid(row=1, column=5, padx=(0, 0), pady=(0, 0), ipady=0)
        stem_mode.configure(
            fg_color="#2A3442",
            button_color="#40516A",
            button_hover_color="#586B82",
            text_color="#E6EDF3",
        )
        stem_mode.bind(
            "<<ComboboxSelected>>",
            lambda _event: self.apply_stem_mode(),
        )
        self.stem_mode_combo = stem_mode

        if DND_FILES is not None:
            try:
                self.drop_target_register(DND_FILES)
                self.dnd_bind("<<Drop>>", self.drop_file)
            except tk.TclError:
                pass

    def select(self, _event=None):
        if callable(self.select_command):
            self.select_command(self.row_number - 1)
        return "break"

    def double_click_toggle(self, _event=None):
        self.select()
        if self.filepath:
            self.toggle_play()
            if not self.playing:
                self.set_selected(False)
        return "break"

    def _cycle_loop_mode(self, _event=None):
        if self.keep_loop_alive_var.get() and not self.stay_on_var.get():
            self.keep_loop_alive_var.set(False)
            self.stay_on_var.set(False)
            self.keep_loop_widget.configure(text="Off")
            self.loop_audio_armed = False
            self.loop_enabled = False
            self.loop_has_crossed = False
            self.stay_on_released_index = None
        else:
            self.keep_loop_alive_var.set(True)
            self.stay_on_var.set(False)
            self.keep_loop_widget.configure(text="Loop")
            self.loop_enabled = bool(self.loop_regions)
            self.loop_audio_armed = False
            self.loop_has_crossed = False
            self.stay_on_released_index = None
        if callable(self.waveform_changed_command):
            self.waveform_changed_command()
        return "break"

    def _toggle_stay_on(self, _event=None):
        if self.stay_on_var.get():
            self.loop_audio_armed = False
            self.loop_enabled = False
            if callable(self.waveform_changed_command):
                self.waveform_changed_command()
        else:
            self.loop_audio_armed = False
        return "break"

    def _toggle_keep_loop(self, _event=None):
        self._reloop_visual_state = not self._reloop_visual_state
        self.keep_loop_alive_var.set(self._reloop_visual_state)
        if not self._reloop_visual_state:
            self.loop_audio_armed = False
            self.loop_has_crossed = False
            self.loop_enabled = False
            self.pause()
            transport_position = (
                float(self.transport_position_provider())
                if callable(self.transport_position_provider)
                else None
            )
            if transport_position is not None and self.duration > 0:
                clip_start = self.clip_offset
                clip_end = self.clip_offset + self.clip_width
                clip_span = max(0.001, clip_end - clip_start)
                if clip_start <= transport_position <= clip_end:
                    local_progress = (
                        transport_position - clip_start
                    ) / clip_span
                    self.seek(max(0.0, min(1.0, local_progress)) * self.duration)
            self.loop_enabled = False
        else:
            self.loop_enabled = bool(self.loop_regions)
            self.loop_audio_armed = False
            if self.loop_regions:
                transport_position = (
                    float(self.transport_position_provider())
                    if callable(self.transport_position_provider)
                    else None
                )
                if transport_position is not None:
                    loop_start, loop_end = self.loop_timeline_bounds()
                    if transport_position >= loop_end:
                        self.loop_audio_armed = True
                        loop_index = max(
                            0,
                            min(
                                self.active_loop_index,
                                len(self.loop_regions) - 1,
                            ),
                        )
                        source_start, _source_end = self.loop_regions[loop_index]
                        if self.playing:
                            self.seek(source_start * self.duration)
        if callable(self.waveform_changed_command):
            self.waveform_changed_command()
        return "break"

    def set_selected(self, selected):
        self.selected = bool(selected)
        self.row_label.configure(
            fg="#58A6FF" if self.selected else THEME["text"],
            bg="#183142" if self.selected else THEME["card"],
        )

    def capture_mashup_state(self):
        return {
            "filepath": self.filepath,
            "stem_filepath": self.stem_filepath,
            "duration": self.duration,
            "bpm": self.bpm,
            "grid_anchor": self.grid_anchor,
            "engines": self.engines,
            "playing": self.playing,
            "playback_speed": self.playback_speed,
            "separating": self.separating,
            "position": self.current_position(),
            "meter_levels": self.meter_levels,
            "meter_future": self.meter_future,
            "vu_level": self.vu_level,
            "clip_offset": self.clip_offset,
            "clip_width": self.clip_width,
            "clip_y": self.clip_y,
            "clip_height": self.clip_height,
            "lane_index": self.lane_index,
            "stem_values": {
                key: variable.get()
                for key, variable in self.stem_vars.items()
            },
            "timeline_started": self.timeline_started,
            "timeline_enabled": self.timeline_enabled,
            "independent_play": self.independent_play,
            "keep_loop_alive": self.keep_loop_alive_var.get(),
            "stay_on": self.stay_on_var.get(),
            "row_volume": self.row_volume_var.get(),
            "loop_enabled": self.loop_enabled,
            "loop_regions": list(self.loop_regions),
            "active_loop_index": self.active_loop_index,
            "loop_has_crossed": self.loop_has_crossed,
            "loop_audio_armed": self.loop_audio_armed,
            "source_start": self.source_start,
            "source_end": self.source_end,
            "selection_start": self.selection_start,
            "selection_end": self.selection_end,
            "stem_waveform_futures": self.stem_waveform_futures,
            "stem_mode": self.stem_mode_var.get(),
        }

    def apply_mashup_state(self, state):
        self.filepath = state["filepath"]
        self.stem_filepath = state["stem_filepath"]
        self.duration = float(state["duration"])
        self.bpm = float(state["bpm"])
        self.grid_anchor = state.get("grid_anchor")
        self.engines = state["engines"]
        self.playing = bool(state["playing"])
        self.playback_speed = float(state["playback_speed"])
        self.separating = bool(state["separating"])
        self.position = float(state["position"])
        self.meter_levels = state["meter_levels"]
        self.meter_future = state["meter_future"]
        self.vu_level = float(state["vu_level"])
        self.clip_offset = float(state["clip_offset"])
        self.clip_width = float(state["clip_width"])
        self.clip_y = float(state["clip_y"])
        self.clip_height = float(state["clip_height"])
        self.lane_index = int(state["lane_index"])
        self.timeline_started = bool(state["timeline_started"])
        self.timeline_enabled = bool(state.get("timeline_enabled", True))
        self.independent_play = bool(
            state.get("independent_play", False)
        )
        self.keep_loop_alive_var.set(
            bool(state.get("keep_loop_alive", True))
        )
        self._reloop_visual_state = self.keep_loop_alive_var.get()
        self.stay_on_var.set(bool(state.get("stay_on", False)))
        self.row_volume_var.set(float(state.get("row_volume", 1.0)))
        self.loop_enabled = bool(state.get("loop_enabled", False))
        self.loop_regions = [
            (float(region[0]), float(region[1]))
            for region in state.get("loop_regions", [])
            if isinstance(region, (tuple, list)) and len(region) >= 2
        ]
        self.active_loop_index = int(
            state.get("active_loop_index", 0)
        )
        self.loop_has_crossed = bool(
            state.get("loop_has_crossed", False)
        )
        self.loop_audio_armed = bool(
            state.get("loop_audio_armed", False)
        )
        self.source_start = float(state.get("source_start", 0.0))
        self.source_end = float(state.get("source_end", 1.0))
        self.selection_start = state.get("selection_start")
        self.selection_end = state.get("selection_end")
        self.stem_waveform_futures = state["stem_waveform_futures"]
        self.stem_mode_var.set(state.get("stem_mode", "All"))
        for key, variable in self.stem_vars.items():
            variable.set(float(state["stem_values"].get(key, 1.0)))
        for key, slider in self.stem_sliders.items():
            slider.set_enabled(
                bool(self.stem_filepath)
                or key in self.stem_waveform_futures
            )
        self.file_var.set(
            os.path.basename(self.filepath)
            if self.filepath
            else "Drop an MP3 or .vdjstems file here"
        )
        self.time_var.set(
            f"{AutoCueApp._format_duration(self.position)} / "
            f"{AutoCueApp._format_duration(self.duration)}"
            if self.filepath
            else "0:00"
        )
        self.play_var.set("Ⅱ" if self.playing else "▶")
        self.status_var.set(
            "Playing stems" if self.playing and self.stem_filepath
            else (
                "Playing full mix"
                if self.playing
                else ("Ready" if self.filepath else "Empty")
            )
        )

    def apply_stem_mode(self):
        mode = self.stem_mode_var.get()
        targets = {
            "All": {
                "Vocal": 1.0,
                "Hi-hat": 1.0,
                "Bass": 1.0,
                "Instr.": 1.0,
                "Kick": 1.0,
            },
            "Vocal": {
                "Vocal": 1.0,
                "Hi-hat": 0.0,
                "Bass": 0.0,
                "Instr.": 0.0,
                "Kick": 0.0,
            },
            "Hi-hat": {
                "Vocal": 0.0,
                "Hi-hat": 1.0,
                "Bass": 0.0,
                "Instr.": 0.0,
                "Kick": 0.0,
            },
            "Bass": {
                "Vocal": 0.0,
                "Hi-hat": 0.0,
                "Bass": 1.0,
                "Instr.": 0.0,
                "Kick": 0.0,
            },
            "Instr.": {
                "Vocal": 0.0,
                "Hi-hat": 1.0,
                "Bass": 1.0,
                "Instr.": 1.0,
                "Kick": 1.0,
            },
            "Kick": {
                "Vocal": 0.0,
                "Hi-hat": 0.0,
                "Bass": 0.0,
                "Instr.": 0.0,
                "Kick": 1.0,
            },
        }.get(mode, {})
        for label, value in targets.items():
            self.stem_vars[label].set(value)
            self.set_stem_volume(label, value)
        if callable(self.waveform_changed_command):
            self.waveform_changed_command()

    def toggle_clip_loop(self):
        if (
            self.selection_start is not None
            and self.selection_end is not None
        ):
            low = min(
                self.selection_start,
                self.selection_end,
            )
            high = max(
                self.selection_start,
                self.selection_end,
            )
            low = self._snap_source_fraction(low)
            high = self._snap_source_fraction(high)
            if high <= low and self.bpm > 0 and self.duration > 0:
                high = min(
                    1.0,
                    low + (60.0 / self.bpm) / self.duration,
                )
            region = (max(0.0, low), min(1.0, high))
            if region not in self.loop_regions:
                self.loop_regions.append(region)
                self.loop_regions.sort()
            self.loop_enabled = bool(
                self.loop_regions
                and self.keep_loop_alive_var.get()
            )
            self.active_loop_index = min(
                self.active_loop_index,
                max(0, len(self.loop_regions) - 1),
            )
        self.loop_has_crossed = False
        self.loop_audio_armed = False
        self.selection_start = None
        self.selection_end = None
        self.reapply_engine_transport_settings()
        self.status_var.set(
            f"{len(self.loop_regions)} loop{'s' if len(self.loop_regions) != 1 else ''} armed"
        )

    def _snap_source_fraction(self, fraction):
        if self.bpm <= 0 or self.duration <= 0:
            return max(0.0, min(1.0, float(fraction)))
        beat = 60.0 / float(self.bpm)
        anchor = float(self.grid_anchor or 0.0)
        source_time = max(
            0.0,
            min(
                self.duration,
                float(fraction) * self.duration,
            ),
        )
        snapped = (
            anchor
            + round((source_time - anchor) / beat) * beat
        )
        return max(0.0, min(1.0, snapped / self.duration))

    def remove_loop_region(self, region_index):
        if not 0 <= region_index < len(self.loop_regions):
            return
        self.loop_regions.pop(region_index)
        self.active_loop_index = min(
            self.active_loop_index,
            max(0, len(self.loop_regions) - 1),
        )
        self.loop_has_crossed = False
        self.loop_audio_armed = False
        self.loop_enabled = bool(self.loop_regions)
        if not self.loop_enabled:
            self.source_start = 0.0
            self.source_end = 1.0

    def timeline_bounds(self):
        start = self.clip_offset
        end = self.clip_offset + self.clip_width
        return start, max(start, end)

    def loop_timeline_bounds(self):
        start, end = self.timeline_bounds()
        if self.loop_enabled and self.loop_regions:
            index = max(
                0,
                min(self.active_loop_index, len(self.loop_regions) - 1),
            )
            low, high = self.loop_regions[index]
            end = self.clip_offset + high * self.clip_width
            start = self.clip_offset + low * self.clip_width
            start = max(self.clip_offset, min(start, end))
            end = max(start, min(end, self.clip_offset + self.clip_width))
        return start, max(start, end)

    def select_next_loop(self, timeline_position):
        if not self.loop_regions:
            self.active_loop_index = 0
            self.loop_has_crossed = False
            return
        crossed = [
            (self.clip_offset + source_start * self.clip_width, index)
            for index, (source_start, _source_end) in enumerate(
                self.loop_regions
            )
            if (
                self.clip_offset
                + source_start * self.clip_width
                <= timeline_position
            )
        ]
        self.active_loop_index = (
            max(crossed, key=lambda item: item[0])[1]
            if crossed
            else 0
        )

    def _clip_press(self, event):
        self.select()
        return "break"

    def _clip_drag_move(self, event):
        return

    def _clip_release(self, event):
        return

    def pick_file(self):
        path = filedialog.askopenfilename(
            filetypes=[
                ("Stem files", "*.vdjstems"),
                ("Audio", "*.mp3 *.flac *.wav *.m4a *.aac *.ogg"),
            ]
        )
        if path:
            self.load_file(path)

    def drop_file(self, event):
        try:
            paths = list(self.tk.splitlist(event.data))
        except (tk.TclError, TypeError, ValueError):
            paths = [str(event.data).strip("{}")]
        for path in paths:
            if os.path.isfile(path):
                self.load_file(path)
                break
        return "break"

    @staticmethod
    def _probe_duration(filepath):
        metadata = get_audio_meta(filepath)
        if float(metadata.get("duration", 0.0) or 0.0) > 0:
            return float(metadata["duration"])
        try:
            si = subprocess.STARTUPINFO() if os.name == "nt" else None
            if si:
                si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            result = subprocess.run(
                [
                    _find_ffprobe(),
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    filepath,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
                check=False,
                startupinfo=si,
            )
            return max(0.0, float(result.stdout.strip() or 0.0))
        except (OSError, ValueError, subprocess.SubprocessError):
            return 0.0

    def load_file(self, filepath):
        path = os.path.abspath(os.path.normpath(filepath))
        if not os.path.isfile(path):
            self.status_var.set("File unavailable")
            return
        if not path.lower().endswith(
            (".mp3", ".flac", ".wav", ".m4a", ".aac", ".ogg", ".vdjstems")
        ):
            self.status_var.set("Unsupported file")
            return
        self.close_engines()
        self.filepath = path
        self.stem_filepath = path if path.lower().endswith(".vdjstems") else ""
        metadata_source = path
        if path.lower().endswith(".vdjstems"):
            metadata_source = path[:-len(".vdjstems")]
        metadata = get_audio_meta(metadata_source)
        if path.lower().endswith(".vdjstems") and os.path.isfile(metadata_source):
            vdj_track = read_vdj_section_track(metadata_source)
            if vdj_track:
                if float(vdj_track.get("duration", 0.0) or 0.0) > 0:
                    metadata["duration"] = float(vdj_track["duration"])
                if float(vdj_track.get("bpm", 0.0) or 0.0) > 0:
                    metadata["bpm"] = float(vdj_track["bpm"])
                if vdj_track.get("grid_anchor") is not None:
                    metadata["grid_anchor"] = vdj_track["grid_anchor"]
        self.duration = (
            float(metadata.get("duration", 0.0) or 0.0)
            or self._probe_duration(metadata_source)
        )
        self.bpm = float(metadata.get("bpm", 0.0) or 0.0)
        self.grid_anchor = metadata.get("grid_anchor")
        self.position = 0.0
        self.clip_offset = 0.0
        self.clip_width = 1.0
        self.lane_index = self.row_number - 1
        self.clip_y = (self.row_number - 1) / 8.0 + 0.006
        self.timeline_started = False
        self.timeline_enabled = False
        self.independent_play = False
        self.loop_enabled = False
        self.loop_regions = []
        self.active_loop_index = 0
        self.loop_audio_armed = False
        self.file_var.set(os.path.basename(path))
        self.time_var.set(f"0:00 / {AutoCueApp._format_duration(self.duration)}")
        self.status_var.set("Ready")
        self.play_var.set("▶")
        self.playing = False
        self.independent_play = False
        self.timeline_started = False
        self.loop_regions = []
        self.active_loop_index = 0
        self.loop_enabled = False
        self.loop_audio_armed = False
        self.keep_loop_alive_var.set(True)
        self._reloop_visual_state = True
        self.stay_on_var.set(False)
        self.meter_future = prefetch_meter_levels(path)
        self.stem_waveform_futures = self._prepare_stem_waveforms(path)
        self.stem_gain_factors = {
            label: 1.0 for label in self.STEM_LABELS
        }
        self._stem_gains_calculated = False
        split_ready = bool(self.stem_filepath) or self._existing_vdj_stems()
        for label, slider in self.stem_sliders.items():
            slider.set_enabled(
                split_ready or label in self.stem_waveform_futures
            )
        if not split_ready:
            self.status_var.set("Full mix ready")

    @staticmethod
    def _stem_label_from_name(name):
        text = str(name or "").casefold()
        if "vocal" in text or "voice" in text or "vox" in text:
            return "Vocal"
        if "hihat" in text or "hi-hat" in text or "hat" in text:
            return "Hi-hat"
        if "bass" in text:
            return "Bass"
        if "instrument" in text or "melody" in text or "music" in text or "other" in text:
            return "Instr."
        if "kick" in text or "drum" in text:
            return "Kick"
        return ""

    def _prepare_stem_waveforms(self, path):
        futures = {}
        if path.lower().endswith(".vdjstems"):
            expected = list(self.STEM_LABELS)
            si = subprocess.STARTUPINFO() if os.name == "nt" else None
            if si:
                si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            try:
                probe = subprocess.run(
                    [
                        _find_ffprobe(),
                        "-v",
                        "error",
                        "-select_streams",
                        "a",
                        "-show_entries",
                        "stream=index:stream_tags=title",
                        "-of",
                        "json",
                        path,
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=5,
                    startupinfo=si,
                    check=False,
                )
                streams = json.loads(probe.stdout or "{}").get("streams", [])
            except (OSError, ValueError, json.JSONDecodeError, subprocess.SubprocessError):
                streams = []
            if not streams:
                streams = [
                    {"tags": {"title": label}}
                    for label in expected
                ]
            for audio_index, stream in enumerate(streams[:5]):
                title = str(stream.get("tags", {}).get("title", ""))
                label = self._stem_label_from_name(title)
                if not label:
                    label = expected[audio_index] if audio_index < len(expected) else ""
                if label:
                    futures[label] = prefetch_audio_stream_waveform(
                        path,
                        audio_index,
                    )
        else:
            label = self._stem_label_from_name(
                os.path.basename(path)
            )
            if label:
                future = prefetch_audio_stream_waveform(path, 0)
                futures[label] = future
                if "drum" in os.path.basename(path).casefold():
                    futures["Hi-hat"] = future
        return futures

    def _existing_vdj_stems(self):
        candidate = self.filepath + ".vdjstems"
        if _vdj_stems_are_valid(candidate, self.filepath):
            self.stem_filepath = candidate
            self.stem_waveform_futures = self._prepare_stem_waveforms(
                candidate
            )
            return True
        return False

    def _build_engines(self, split):
        self.close_engines()
        position = self.position
        master_volume = (
            self.master_volume_provider()
            if callable(self.master_volume_provider)
            else 1.0
        )
        row_gain = (
            max(0.0, min(1.0, float(master_volume)))
            * self.row_volume_var.get()
        )
        if split and self.stem_filepath:
            for index in range(5):
                label = self.STEM_LABELS[index]
                engine = StandaloneDeckEngine(
                    self.stem_filepath,
                    volume=float(self.stem_vars[label].get())
                    * row_gain
                    * self.stem_gain_factors.get(label, 1.0)
                    * 100.0,
                    audio_device=self.audio_device,
                    audio_id=index + 1,
                )
                self.engines[label] = engine
        else:
            active_levels = [
                float(self.stem_vars[label].get())
                for label in self.stem_waveform_futures
                if label in self.stem_vars
            ]
            self.engines["mix"] = StandaloneDeckEngine(
                self.filepath,
                volume=max(active_levels, default=1.0) * row_gain * 100.0,
                audio_device=self.audio_device,
            )
        if position > 0:
            for engine in self.engines.values():
                engine.seek(position)
        self.reapply_engine_transport_settings()

    def _activate_stem_engines_safely(self, stem_filepath):
        old_engines = dict(self.engines)
        new_engines = {}
        position = self.current_position()
        master_volume = (
            self.master_volume_provider()
            if callable(self.master_volume_provider)
            else 1.0
        )
        row_gain = (
            max(0.0, min(1.0, float(master_volume)))
            * self.row_volume_var.get()
        )
        try:
            for index, label in enumerate(self.STEM_LABELS):
                engine = StandaloneDeckEngine(
                    stem_filepath,
                    volume=(
                        float(self.stem_vars[label].get())
                        * row_gain
                        * self.stem_gain_factors.get(label, 1.0)
                        * 100.0
                    ),
                    audio_device=self.audio_device,
                    audio_id=index + 1,
                )
                engine.seek(position)
                engine.set_speed(self.playback_speed)
                if self.playing:
                    engine.play()
                new_engines[label] = engine
        except (OSError, RuntimeError):
            for engine in new_engines.values():
                engine.close()
            raise
        self.engines = new_engines
        for engine in old_engines.values():
            engine.close()
        self.stem_filepath = stem_filepath
        self.position = position
        self.reapply_engine_transport_settings()
        self.apply_master_volume()

    def toggle_play(self):
        if callable(self.transport_toggle_command):
            self.transport_toggle_command(self)
            return
        self.toggle_play_direct()

    def toggle_play_direct(self):
        if not self.filepath:
            self.pick_file()
            return
        if self.playing:
            self.pause()
            return
        self.position = self.current_position()
        try:
            if not self.engines:
                self._build_engines(bool(self.stem_filepath))
            if (
                self.loop_enabled
                and self.loop_regions
                and self.loop_audio_armed
                and self.keep_loop_alive_var.get()
            ):
                index = max(
                    0,
                    min(
                        self.active_loop_index,
                        len(self.loop_regions) - 1,
                    ),
                )
                self.seek(
                    self.loop_regions[index][0] * self.duration
                )
            for engine in self.engines.values():
                engine.play()
        except (OSError, RuntimeError) as exc:
            self.status_var.set(str(exc))
            return
        self.playing = True
        self.play_var.set("Ⅱ")
        self.status_var.set("Playing stems" if self.stem_filepath else "Playing full mix")

    def pause(self):
        self.independent_play = False
        self.position = self.current_position()
        for engine in self.engines.values():
            try:
                engine.pause()
            except (OSError, RuntimeError):
                pass
        self.playing = False
        self.play_var.set("▶")
        self.status_var.set("Paused")

    def stop(self):
        self.position = 0.0
        for engine in self.engines.values():
            try:
                engine.pause()
                engine.seek(0.0)
            except (OSError, RuntimeError):
                pass
        self.playing = False
        self.play_var.set("▶")
        self.time_var.set(f"0:00 / {AutoCueApp._format_duration(self.duration)}")

    def _separate_in_background(self):
        if self.separating or self.stem_filepath:
            return
        self.separating = True
        self.status_var.set("Generating 5 stems…")
        source_path = self.filepath

        def separate():
            error = ""
            try:
                with _MASHUP_STEM_SEPARATION_LOCK:
                    export_all_stems(
                        source_path,
                        make_vdj=True,
                        make_mp3=False,
                        device=self.device,
                    )
            except Exception as exc:
                error = str(exc)

            def finish():
                self.separating = False
                if self.winfo_exists():
                    if error:
                        self.status_var.set(f"Stem split failed: {error}")
                        return
                    candidate = source_path + ".vdjstems"
                    if (
                        self.filepath == source_path
                        and _vdj_stems_are_valid(candidate, source_path)
                    ):
                        for slider in self.stem_sliders.values():
                            slider.set_enabled(True)
                        self.stem_waveform_futures = (
                            self._prepare_stem_waveforms(candidate)
                        )
                        self._stem_gains_calculated = False
                        self.stem_gain_factors = {
                            label: 1.0 for label in self.STEM_LABELS
                        }
                        try:
                            self._activate_stem_engines_safely(candidate)
                        except (OSError, RuntimeError) as exc:
                            self.status_var.set(
                                f"Stem playback handoff failed; full mix retained: {exc}"
                            )
                            return
                        self.play_var.set("Ⅱ" if self.playing else "▶")
                        self.status_var.set("5 stems ready")

            try:
                self.after(0, finish)
            except tk.TclError:
                pass

        threading.Thread(target=separate, daemon=True).start()

    def current_position(self):
        if self.engines:
            return min(
                self.duration or 0.0,
                next(iter(self.engines.values())).current_position(),
            )
        return self.position

    def seek_from_waveform(self, event):
        if self.duration <= 0:
            return
        self.seek(float(event.x) * self.duration)

    def seek(self, position):
        self.position = max(0.0, min(self.duration, float(position)))
        for engine in self.engines.values():
            try:
                engine.seek(self.position)
            except (OSError, RuntimeError):
                pass
        self.time_var.set(
            f"{AutoCueApp._format_duration(self.position)} / "
            f"{AutoCueApp._format_duration(self.duration)}"
        )

    def seek_looped_engines(self):
        if (
            not self.loop_enabled
            or not self.loop_regions
            or not self.loop_audio_armed
            or not self.keep_loop_alive_var.get()
            or not self.playing
            or self.duration <= 0
        ):
            return
        loop_index = max(
            0,
            min(
                self.active_loop_index,
                len(self.loop_regions) - 1,
            ),
        )
        source_start, source_end = self.loop_regions[loop_index]
        source_start_time = source_start * self.duration
        source_end_time = source_end * self.duration
        source_position = self.current_position()
        if (
            source_position >= source_end_time - 0.012
            or source_position < source_start_time - 0.012
        ):
            self.seek(source_start_time)

    def refresh_stem_gain_factors(self):
        if self._stem_gains_calculated or not self.stem_waveform_futures:
            return
        levels = {}
        for label, future in self.stem_waveform_futures.items():
            if not future.done():
                return
            try:
                waveform = future.result()
            except Exception:
                continue
            level = float(getattr(waveform, "rms_level", 0.0) or 0.0)
            if level > 0:
                levels[label] = level
        if not levels:
            return
        target = float(np.median(list(levels.values())))
        changed = False
        for label in self.STEM_LABELS:
            factor = max(
                1.0,
                min(
                    2.0,
                    target / levels[label] if label in levels else 1.0,
                ),
            )
            if abs(factor - self.stem_gain_factors.get(label, 1.0)) > 0.001:
                self.stem_gain_factors[label] = factor
                changed = True
        self._stem_gains_calculated = True
        if changed:
            self.apply_master_volume()

    def set_stem_volume(self, label, value):
        engine = self.engines.get(label)
        if engine is None and label in self.stem_waveform_futures:
            engine = self.engines.get("mix")
        if engine is None:
            return
        try:
            master_volume = (
                self.master_volume_provider()
                if callable(self.master_volume_provider)
                else 1.0
            )
            engine.set_volume(
                float(value)
                * max(0.0, min(1.0, master_volume))
                * self.row_volume_var.get()
                * self.stem_gain_factors.get(label, 1.0)
                * 100.0
            )
            if callable(self.waveform_changed_command):
                self.waveform_changed_command()
        except (OSError, RuntimeError) as exc:
            self.status_var.set(str(exc))

    def apply_master_volume(self):
        master_volume = (
            self.master_volume_provider()
            if callable(self.master_volume_provider)
            else 1.0
        )
        master_volume = max(0.0, min(1.0, master_volume))
        for label, variable in self.stem_vars.items():
            engine = self.engines.get(label)
            if engine is not None:
                try:
                    engine.set_volume(
                        float(variable.get())
                        * self.row_volume_var.get()
                        * master_volume
                        * self.stem_gain_factors.get(label, 1.0)
                        * 100.0
                    )
                except (OSError, RuntimeError):
                    pass
        mix_engine = self.engines.get("mix")
        if mix_engine is not None:
            active_levels = [
                float(self.stem_vars[label].get())
                for label in self.stem_waveform_futures
                if label in self.stem_vars
            ]
            level = max(active_levels, default=1.0)
            try:
                mix_engine.set_volume(
                    level
                    * self.row_volume_var.get()
                    * master_volume
                    * 100.0
                )
            except (OSError, RuntimeError):
                pass
        if callable(self.waveform_changed_command):
            self.waveform_changed_command()

    def set_row_volume(self, value):
        self.row_volume_var.set(
            max(0.0, min(1.0, float(value)))
        )
        self.apply_master_volume()

    def reapply_engine_transport_settings(self):
        for engine in self.engines.values():
            try:
                engine.set_speed(self.playback_speed)
            except (OSError, RuntimeError):
                pass

    def sync_to(self, bpm):
        if self.bpm <= 0 or bpm <= 0:
            self.status_var.set("BPM unavailable")
            return False
        ratio = float(bpm) / self.bpm
        if ratio > 1.5:
            ratio /= 2.0
        elif ratio < 0.66:
            ratio *= 2.0
        ratio = max(0.5, min(2.0, ratio))
        self.playback_speed = ratio
        try:
            self.reapply_engine_transport_settings()
        except (OSError, RuntimeError) as exc:
            self.status_var.set(str(exc))
            return False
        self.status_var.set(
            f"Synced {self.bpm:.1f} → {bpm:.1f} BPM"
        )
        return True

    def tick(self):
        if not self.filepath:
            self.vu_meter.set_level(0.0)
            return
        self.refresh_stem_gain_factors()
        position = self.current_position()
        self.seek_looped_engines()
        position = self.current_position()
        if self.playing and self.duration > 0:
            self.time_var.set(
                f"{AutoCueApp._format_duration(position)} / "
                f"{AutoCueApp._format_duration(self.duration)}"
            )
        if self.playing and self.meter_future is None:
            meter_source = self.stem_filepath or self.filepath
            self.meter_future = prefetch_meter_levels(meter_source)
        if (
            self.meter_future is not None
            and self.meter_future.done()
            and not self.meter_levels
        ):
            try:
                self.meter_levels = self.meter_future.result()
            except Exception:
                self.meter_levels = []
        if self.playing and self.meter_levels and self.duration > 0:
            index = min(
                len(self.meter_levels) - 1,
                int(position / self.duration * (len(self.meter_levels) - 1)),
            )
            samples = self.meter_levels[max(0, index - 1):index + 2]
            target = max(
                (max(sample) if isinstance(sample, (tuple, list)) else float(sample))
                for sample in samples
            )
            stem_gain = max(
                (
                    float(variable.get())
                    for variable in self.stem_vars.values()
                ),
                default=1.0,
            )
            master_gain = (
                self.master_volume_provider()
                if callable(self.master_volume_provider)
                else 1.0
            )
            target *= (
                stem_gain
                * max(0.0, min(1.0, float(master_gain)))
                * self.row_volume_var.get()
            )
            self.vu_level += (target - self.vu_level) * 0.68
        elif (
            self.playing
            and self.duration > 0
            and self.stem_waveform_futures
        ):
            target = 0.0
            for label, future in self.stem_waveform_futures.items():
                if not future.done():
                    continue
                try:
                    peaks = future.result()
                except Exception:
                    continue
                if not peaks:
                    continue
                peak_index = min(
                    len(peaks) - 1,
                    int(
                        position
                        / self.duration
                        * (len(peaks) - 1)
                    ),
                )
                sample = peaks[peak_index]
                peak = float(
                    sample[0]
                    if isinstance(sample, (tuple, list))
                    else sample
                )
                target = max(
                    target,
                    peak * float(self.stem_vars[label].get()),
                )
            master_gain = (
                self.master_volume_provider()
                if callable(self.master_volume_provider)
                else 1.0
            )
            target *= max(0.0, min(1.0, float(master_gain)))
            target *= self.row_volume_var.get()
            self.vu_level += (target - self.vu_level) * 0.68
        else:
            self.vu_level *= 0.6
            if self.vu_level < 0.01:
                self.vu_level = 0.0
        self.vu_meter.set_level(self.vu_level)
        if self.playing and self.duration > 0:
            source_position = self.current_position()
            if self.loop_enabled and self.loop_regions:
                loop_index = max(
                    0,
                    min(
                        self.active_loop_index,
                        len(self.loop_regions) - 1,
                    ),
                )
                source_start, source_end = self.loop_regions[loop_index]
            else:
                source_start, source_end = self.source_start, self.source_end
            source_end_time = source_end * self.duration
            source_start_time = source_start * self.duration
            if (
                source_position >= source_end_time - 0.015
                or source_position < source_start_time - 0.015
            ):
                if (
                    self.loop_enabled
                    and self.loop_regions
                    and self.loop_audio_armed
                    and self.keep_loop_alive_var.get()
                ):
                    self.seek(source_start * self.duration)
                    for engine in self.engines.values():
                        try:
                            engine.play()
                        except (OSError, RuntimeError):
                            pass
                elif not (self.loop_enabled and self.loop_regions):
                    self.pause()
        if (
            self.loop_enabled
            and self.loop_regions
            and self.timeline_enabled
            and time.monotonic() - self._last_loop_reassert_at >= 1.0
        ):
            self.reapply_engine_transport_settings()
            self._last_loop_reassert_at = time.monotonic()

    def close_engines(self):
        for engine in list(self.engines.values()):
            engine.close()
        self.engines.clear()

    def clear(self):
        self.playing = False
        self.close_engines()
        self.filepath = ""
        self.stem_filepath = ""
        self.duration = 0.0
        self.bpm = 0.0
        self.grid_anchor = None
        self.playback_speed = 1.0
        self.timeline_started = False
        self.timeline_enabled = True
        self.independent_play = False
        self.position = 0.0
        self.meter_levels = []
        self.meter_future = None
        self.stem_waveform_futures = {}
        self.stem_gain_factors = {
            label: 1.0 for label in self.STEM_LABELS
        }
        self._stem_gains_calculated = False
        self.source_start = 0.0
        self.source_end = 1.0
        self.loop_regions = []
        self.active_loop_index = 0
        self.loop_enabled = False
        self.loop_audio_armed = False
        self.selection_start = None
        self.selection_end = None
        self.file_var.set("Drop an MP3 or .vdjstems file here")
        self.time_var.set("0:00")
        self.status_var.set("Empty")
        self.play_var.set("▶")
        self.row_volume_var.set(1.0)
        self.keep_loop_alive_var.set(True)
        self._reloop_visual_state = True
        self.clip_offset = 0.0
        self.clip_width = 0.33
        self.lane_index = self.row_number - 1
        self.clip_y = (self.row_number - 1) / 8.0 + 0.006
        self.vu_meter.set_level(0.0)
        for variable in self.stem_vars.values():
            variable.set(1.0)
        for slider in self.stem_sliders.values():
            slider.set_enabled(False)

    def destroy(self):
        self.close_engines()
        return super().destroy()


class StemMashupTimeline(tk.Canvas):
    COLORS = (
        "#B97AFF",
        "#F2B84B",
        "#F06A77",
        "#58A6FF",
        "#45D483",
    )

    def __init__(
        self,
        master,
        rows,
        select_command,
        clip_moved_command=None,
        transport_provider=None,
        transport_seek_command=None,
        loop_command=None,
        loop_remove_command=None,
        jump_loop_command=None,
        copy_command=None,
        generate_stems_command=None,
        transport_toggle_command=None,
    ):
        super().__init__(
            master,
            bg="#101721",
            bd=0,
            highlightthickness=0,
            cursor="hand2",
        )
        self.rows = rows
        self.select_command = select_command
        self.clip_moved_command = clip_moved_command
        self.transport_provider = transport_provider
        self.transport_seek_command = transport_seek_command
        self.loop_command = loop_command
        self.loop_remove_command = loop_remove_command
        self.jump_loop_command = jump_loop_command
        self.copy_command = copy_command
        self.generate_stems_command = generate_stems_command
        self.transport_toggle_command = transport_toggle_command
        self.clip_states = {}
        self.drag = None
        self._redraw_after = None
        self._peaks = {}
        self.zoom_level = 1.0
        self.pan = None
        self.marker_x = None
        self.scrubbing = False
        self.horizontal_scrollbar = None
        self.configure(xscrollincrement=1)
        self.bind("<Configure>", lambda _event: self.redraw())
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._drag)
        self.bind("<ButtonRelease-1>", self._release)
        self.bind("<Double-Button-1>", self._double_click_toggle)
        self.bind("<ButtonPress-2>", self._pan_press)
        self.bind("<B2-Motion>", self._pan_drag)
        self.bind("<ButtonRelease-2>", self._pan_release)
        self.bind("<Button-3>", self._context_menu)
        self.bind("<Motion>", self._hover_cursor)
        self.bind("<MouseWheel>", self._zoom)
        self.bind("<Button-4>", lambda _event: self.zoom_by(1.2, 0.0))
        self.bind("<Button-5>", lambda _event: self.zoom_by(1.0 / 1.2, 0.0))
        self.bind("<Control-MouseWheel>", self._zoom)
        self.clip_menu = tk.Menu(
            self,
            tearoff=0,
            bg="#101721",
            fg="#58A6FF",
            activebackground="#183142",
            activeforeground="#79D3F5",
            selectcolor="#58A6FF",
            bd=0,
            relief="flat",
            font=("Segoe UI", 10),
        )

    def set_horizontal_scrollbar(self, scrollbar):
        self.horizontal_scrollbar = scrollbar
        self.configure(xscrollcommand=scrollbar.set)
        self._update_scrollregion()

    def _virtual_width(self):
        return max(
            1.0,
            float(self.winfo_width()) * max(
                0.25,
                min(4.0, self.zoom_level),
            ),
        )

    def _update_scrollregion(self):
        self.configure(
            scrollregion=(
                0,
                0,
                self._virtual_width(),
                max(1, self.winfo_height()),
            )
        )
        if self.horizontal_scrollbar is not None:
            if self.zoom_level > 1.001:
                self.horizontal_scrollbar.grid()
            else:
                self.horizontal_scrollbar.grid_remove()

    def _context_menu(self, event):
        hit = self._hit_clip(
            float(self.canvasx(event.x)),
            float(event.y),
        )
        if hit is None:
            return
        index, row, _x0, _x1 = hit
        self.select_command(index)
        x0, _y0, x1, _y1 = self._clip_box(index, row)
        point = max(
            0.0,
            min(
                1.0,
                (
                    float(self.canvasx(event.x)) - x0
                ) / max(1.0, x1 - x0),
            ),
        )
        loop_index = next(
            (
                loop_number
                for loop_number, (loop_start, loop_end) in enumerate(row.loop_regions)
                if loop_start <= point <= loop_end
            ),
            None,
        )
        if loop_index is not None:
            self.clip_menu.delete(0, "end")
            self.clip_menu.add_command(
                label="Remove Loop Region",
                command=lambda: (
                    self.loop_remove_command(index, loop_index)
                    if callable(self.loop_remove_command)
                    else None
                ),
            )
            if len(row.loop_regions) > 1:
                self.clip_menu.add_separator()
                self.clip_menu.add_command(
                    label="Jump to Previous Loop Cue",
                    command=lambda: (
                        self.jump_loop_command(index, -1)
                        if callable(self.jump_loop_command)
                        else None
                    ),
                )
                self.clip_menu.add_command(
                    label="Jump to Next Loop Cue",
                    command=lambda: (
                        self.jump_loop_command(index, 1)
                        if callable(self.jump_loop_command)
                        else None
                    ),
                )
            try:
                self.clip_menu.tk_popup(event.x_root, event.y_root)
            finally:
                self.clip_menu.grab_release()
            return "break"
        if row.selection_start is None or row.selection_end is not None:
            row.selection_start = point
            row.selection_end = None
            row.status_var.set(
                f"Selection starts at "
                f"{AutoCueApp._format_duration(point * row.duration)}; "
                "right-click the other edge"
            )
            self.redraw()
            return "break"
        row.selection_end = point
        row.status_var.set(
            "Selected "
            f"{AutoCueApp._format_duration(min(row.selection_start, row.selection_end) * row.duration)}"
            " → "
            f"{AutoCueApp._format_duration(max(row.selection_start, row.selection_end) * row.duration)}"
        )
        self.redraw()
        self.clip_menu.delete(0, "end")
        loop_index = next(
            (
                index
                for index, (loop_start, loop_end) in enumerate(row.loop_regions)
                if loop_start <= point <= loop_end
            ),
            None,
        )
        if loop_index is not None:
            self.clip_menu.add_command(
                label="Remove Loop Region",
                command=lambda: (
                    self.loop_remove_command(index, loop_index)
                    if callable(self.loop_remove_command)
                    else None
                ),
            )
            self.clip_menu.add_separator()
        self.clip_menu.add_command(
            label="Add Loop Region",
            command=lambda: (
                self.loop_command(index)
                if callable(self.loop_command)
                else None
            ),
        )
        self.clip_menu.add_separator()
        self.clip_menu.add_command(
            label="Copy Clip to New Overlay",
            command=lambda: (
                self.copy_command(index)
                if callable(self.copy_command)
                else None
            ),
        )
        if len(row.loop_regions) > 1:
            self.clip_menu.add_separator()
            self.clip_menu.add_command(
                label="Jump to Previous Loop Cue",
                command=lambda: (
                    self.jump_loop_command(index, -1)
                    if callable(self.jump_loop_command)
                    else None
                ),
            )
            self.clip_menu.add_command(
                label="Jump to Next Loop Cue",
                command=lambda: (
                    self.jump_loop_command(index, 1)
                    if callable(self.jump_loop_command)
                    else None
                ),
            )
        if not row.stem_filepath:
            self.clip_menu.add_separator()
            self.clip_menu.add_command(
                label="Generate 5 Stems",
                command=lambda: (
                    self.generate_stems_command(index)
                    if callable(self.generate_stems_command)
                    else None
                ),
            )
        try:
            self.clip_menu.tk_popup(event.x_root, event.y_root)
        finally:
            self.clip_menu.grab_release()
        return "break"

    def _zoom(self, event):
        factor = 1.2 if int(getattr(event, "delta", 0) or 0) > 0 else 1.0 / 1.2
        anchor = float(getattr(event, "x", 0) or 0)
        self.zoom_by(factor, anchor)
        return "break"

    def request_redraw(self):
        if self._redraw_after is not None:
            return
        try:
            self._redraw_after = self.after(
                35,
                self._flush_redraw,
            )
        except tk.TclError:
            self._redraw_after = None

    def _flush_redraw(self):
        self._redraw_after = None
        self.redraw()

    def zoom_by(self, factor, anchor_x):
        old_zoom = self.zoom_level
        new_zoom = max(0.25, min(4.0, old_zoom * float(factor)))
        if abs(new_zoom - old_zoom) < 1e-6:
            return
        base_width = max(1.0, self.winfo_width())
        old_virtual_width = max(1.0, base_width * old_zoom)
        visible_anchor = (
            float(self.canvasx(anchor_x, 1)) / old_virtual_width
        )
        self.zoom_level = new_zoom
        self._update_scrollregion()
        new_virtual_width = max(1.0, base_width * new_zoom)
        target_virtual = visible_anchor * new_virtual_width
        fraction = (
            max(0.0, target_virtual - float(anchor_x))
            / max(1.0, base_width * new_zoom)
        )
        self.xview_moveto(fraction)
        self.redraw()

    def _lane_geometry(self, index):
        width = self._virtual_width()
        height = max(1, self.winfo_height())
        lane_height = height / max(1, len(self.rows))
        return 12, index * lane_height, width - 12, (index + 1) * lane_height

    def _clip_box(self, index, row):
        left, _top, right, _bottom = self._lane_geometry(row.lane_index)
        lane_width = max(1.0, right - left)
        canvas_height = max(1.0, self.winfo_height())
        x0 = left + row.clip_offset * lane_width
        x1 = left + (row.clip_offset + row.clip_width) * lane_width
        y0 = row.clip_y * canvas_height
        y1 = y0 + row.clip_height * canvas_height
        return x0, y0, x1, min(canvas_height - 2, y1)

    def _timeline_to_canvas(self, position):
        width = self._virtual_width()
        return 12.0 + max(
            0.0,
            min(1.0, float(position)),
        ) * max(1.0, width - 24.0)

    def _canvas_to_timeline(self, canvas_x):
        width = self._virtual_width()
        return max(
            0.0,
            min(
                1.0,
                (float(canvas_x) - 12.0)
                / max(1.0, width - 24.0),
            ),
        )

    def redraw(self):
        self.delete("all")
        width = self._virtual_width()
        self._update_scrollregion()
        height = max(1, self.winfo_height())
        lane_height = height / max(1, len(self.rows))
        play_position = None
        for index, row in enumerate(self.rows):
            left, top, right, bottom = self._lane_geometry(index)
            scroll_start = float(self.canvasx(0))
            scroll_end = float(self.canvasx(self.winfo_width()))
            full_right = max(left, scroll_end - 12)
            self.create_line(
                scroll_start + 12,
                bottom - 1,
                full_right,
                bottom - 1,
                fill="#263446",
                width=1,
            )
            self.create_text(
                4,
                top + lane_height / 2,
                text=f"{index + 1:02d}",
                fill="#7D8A99",
                font=("Segoe UI", 8, "bold"),
                anchor="w",
            )
            if not row.filepath:
                continue
            x0, y0, x1, y1 = self._clip_box(index, row)
            color = self.COLORS[0]
            self.create_rectangle(
                x0,
                y0,
                x1,
                y1,
                fill=_shade_hex(color, -0.82),
                outline="#58A6FF" if (row.selected or row.playing) else color,
                width=2 if (row.selected or row.playing) else 1,
                tags=("clip", f"clip-{index}"),
            )
            mix_future = prefetch_waveform(row.filepath)
            mix_peaks = []
            if mix_future.done():
                try:
                    mix_peaks = mix_future.result()
                except Exception:
                    mix_peaks = []
            bars = max(1, int(max(1, x1 - x0) / 4))
            band_height = max(1.0, (y1 - y0) / len(self.COLORS))
            has_specific_stems = bool(row.stem_waveform_futures)
            for band_index, band_color in enumerate(self.COLORS):
                label = StemMashupRow.STEM_LABELS[band_index]
                gain = float(row.stem_vars[label].get())
                future = row.stem_waveform_futures.get(label)
                peaks = []
                if future is not None and future.done():
                    try:
                        peaks = future.result()
                    except Exception:
                        peaks = []
                elif not has_specific_stems:
                    peaks = mix_peaks
                center = y0 + band_height * (band_index + 0.5)
                amp = max(1.5, band_height * 0.42)
                self.create_line(
                    x0 + 1,
                    center,
                    x1 - 1,
                    center,
                    fill="#26313F",
                    width=1,
                    tags=("clip", f"clip-{index}"),
                )
                if gain <= 0.001 or not peaks:
                    continue
                source_start_index = 0
                source_end_index = len(peaks)
                if (
                    row.source_start > 0.0
                    or row.source_end < 1.0
                ) and not row.loop_enabled:
                    source_start_index = int(
                        max(0.0, row.source_start) * len(peaks)
                    )
                    source_end_index = int(
                        min(1.0, row.source_end) * len(peaks)
                    )
                source_span = max(
                    1,
                    source_end_index - source_start_index,
                )
                for bar in range(bars):
                    peak_index = min(
                        source_end_index - 1,
                        source_start_index
                        + int(bar * source_span / bars),
                    )
                    value = peaks[peak_index]
                    if future is None and isinstance(value, (tuple, list)):
                        if label == "Vocal":
                            peak = max(float(value[2]), float(value[3]))
                        elif label == "Hi-hat":
                            peak = float(value[3])
                        elif label == "Bass":
                            peak = float(value[1])
                        elif label == "Instr.":
                            peak = max(float(value[2]), float(value[3]) * 0.8)
                        else:
                            peak = max(
                                float(value[1]),
                                float(value[0]) * 0.72,
                            )
                    else:
                        peak = float(
                            value[0]
                            if isinstance(value, (tuple, list))
                            else value
                        )
                    energy = max(0.0, min(1.0, peak * gain))
                    x = x0 + bar * (x1 - x0) / bars
                    self.create_line(
                        x,
                        center - energy * amp,
                        x,
                        center + energy * amp,
                        fill=band_color,
                        width=1,
                        tags=("clip", f"clip-{index}"),
                    )
            for loop_index, (loop_start, loop_end) in enumerate(
                row.loop_regions
            ):
                loop_x0 = x0 + loop_start * (x1 - x0)
                loop_x1 = x0 + loop_end * (x1 - x0)
                self.create_rectangle(
                    loop_x0,
                    y0,
                    loop_x1,
                    y1,
                    outline="#58A6FF",
                    width=2,
                    fill="#183142",
                    stipple="gray25",
                    tags=(
                        "clip",
                        f"clip-{index}",
                        f"loop-{loop_index}",
                        "selection",
                    ),
                )
            if (
                row.selection_start is not None
                and row.selection_end is not None
            ):
                selection_start = min(
                    row.selection_start,
                    row.selection_end,
                )
                selection_end = max(
                    row.selection_start,
                    row.selection_end,
                )
                selection_x0 = x0 + selection_start * (x1 - x0)
                selection_x1 = x0 + selection_end * (x1 - x0)
                self.create_rectangle(
                    selection_x0,
                    y0,
                    selection_x1,
                    y1,
                    outline="#58A6FF",
                    width=2,
                    fill="#2786F3",
                    stipple="gray25",
                    tags=("clip", f"clip-{index}", "selection"),
                )
            elif row.selection_start is not None:
                anchor_x = x0 + row.selection_start * (x1 - x0)
                self.create_line(
                    anchor_x,
                    y0,
                    anchor_x,
                    y1,
                    fill="#58A6FF",
                    width=2,
                    tags=("clip", f"clip-{index}", "selection"),
                )
            self.create_text(
                x0 + 6,
                y0 + 5,
                text=os.path.basename(row.filepath),
                anchor="nw",
                fill="#E8EDF3",
                font=("Segoe UI", 8, "bold"),
                tags=("clip", f"clip-{index}"),
            )
        self.redraw_playhead()

    def redraw_playhead(self):
        self.delete("playhead")
        self.delete("loop_playhead")
        width = self._virtual_width()
        height = max(1, self.winfo_height())
        play_position = None
        transport_active = False
        if callable(self.transport_provider):
            transport = self.transport_provider()
            if transport is not None:
                transport_active = True
                play_position = self._timeline_to_canvas(transport)
                self.marker_x = play_position
                self.create_line(
                    play_position,
                    0,
                    play_position,
                    height,
                    fill="#FFFFFF",
                    width=2,
                    tags="playhead",
                )
        if not transport_active:
            for row in self.rows:
                if row.filepath and row.playing and row.duration > 0:
                    box = self._clip_box(self.rows.index(row), row)
                    lane_position = max(
                        0.0,
                        min(
                            1.0,
                            row.current_position() / row.duration,
                        ),
                    )
                    play_position = box[0] + (
                        lane_position * max(1.0, box[2] - box[0])
                    )
                    self.marker_x = play_position
                    self.create_line(
                        play_position,
                        0,
                        play_position,
                        height,
                        fill="#FFFFFF",
                        width=2,
                        tags="playhead",
                    )
                    break
        for index, row in enumerate(self.rows):
            if (
                not row.filepath
                or not row.loop_enabled
                or not row.keep_loop_alive_var.get()
                or not row.playing
                or row.duration <= 0
                or not row.loop_regions
            ):
                continue
            loop_index = max(
                0,
                min(
                    row.active_loop_index,
                    len(row.loop_regions) - 1,
                ),
            )
            transport_position = (
                self.transport_provider()
                if callable(self.transport_provider)
                else None
            )
            if transport_position is not None:
                for candidate_index, (candidate_start, candidate_end) in enumerate(
                    row.loop_regions
                ):
                    timeline_start = (
                        row.clip_offset
                        + candidate_start * row.clip_width
                    )
                    timeline_end = (
                        row.clip_offset
                        + candidate_end * row.clip_width
                    )
                    if timeline_start <= transport_position < timeline_end:
                        loop_index = candidate_index
                        row.active_loop_index = candidate_index
                        break
            source_start, source_end = row.loop_regions[loop_index]
            x0, y0, x1, y1 = self._clip_box(index, row)
            source_span = max(
                0.001,
                source_end - source_start,
            )
            transport_position = (
                self.transport_provider()
                if callable(self.transport_provider)
                else None
            )
            loop_timeline_start, loop_timeline_end = (
                row.loop_timeline_bounds()
            )
            loop_x0 = self._timeline_to_canvas(loop_timeline_start)
            loop_x1 = self._timeline_to_canvas(loop_timeline_end)
            if getattr(row, "loop_audio_armed", False):
                source_position = (
                    row.current_position() / row.duration
                )
                loop_progress = (
                    (source_position - source_start)
                    / source_span
                )
            else:
                transport_position = (
                    float(transport_position)
                    if transport_position is not None
                    else source_start
                )
                loop_progress = (
                    (transport_position - loop_timeline_start)
                    / max(0.001, loop_timeline_end - loop_timeline_start)
                )
            loop_progress = max(
                0.0,
                min(1.0, loop_progress),
            )
            loop_x = loop_x0 + loop_progress * max(
                1.0,
                loop_x1 - loop_x0,
            )
            self.create_line(
                loop_x,
                y0,
                loop_x,
                y1,
                fill="#58A6FF",
                width=3,
                tags="loop_playhead",
            )
            self.create_polygon(
                loop_x - 4,
                y0,
                loop_x + 4,
                y0,
                loop_x,
                y0 + 7,
                fill="#79D3F5",
                outline="",
                tags="loop_playhead",
            )
        if play_position is not None:
            self.tag_raise("playhead")
        else:
            self.marker_x = None
        self.tag_raise("loop_playhead")

    def _hit_clip(self, x, y):
        for index in range(len(self.rows) - 1, -1, -1):
            row = self.rows[index]
            x0, y0, x1, y1 = self._clip_box(index, row)
            if x0 <= x <= x1 and y0 <= y <= y1:
                return index, row, x0, x1
        return None

    def _double_click_toggle(self, event):
        hit = self._hit_clip(float(self.canvasx(event.x)), float(event.y))
        if hit is None:
            return
        _index, row, _x0, _x1 = hit
        self.select_command(row.row_number - 1)
        if row.filepath and callable(self.transport_toggle_command):
            self.transport_toggle_command(row)
            if not row.playing:
                row.set_selected(False)
        return "break"

    def _hover_cursor(self, event):
        canvas_x = float(self.canvasx(event.x))
        hit = self._hit_clip(canvas_x, float(event.y))
        if hit is None:
            self.configure(cursor="hand2")
            return
        _index, _row, x0, x1 = hit
        if canvas_x <= x0 + 9 or canvas_x >= x1 - 9:
            self.configure(cursor="sb_h_double_arrow")
        else:
            self.configure(cursor="fleur")

    def _press(self, event):
        canvas_x = float(self.canvasx(event.x))
        hit = self._hit_clip(
            canvas_x,
            float(event.y),
        )
        if hit is None:
            if (
                self.marker_x is not None
                and abs(canvas_x - self.marker_x) <= 7
            ):
                self.scrubbing = True
                self.drag = None
                self.seek_marker_from_x(canvas_x)
                self.configure(cursor="sb_h_double_arrow")
                return "break"
            return
        index, row, x0, x1 = hit
        self.select_command(index)
        local_x = max(
            0.0,
            min(
                1.0,
                (canvas_x - x0) / max(1.0, x1 - x0),
            ),
        )
        if (
            self.marker_x is not None
            and abs(canvas_x - self.marker_x) <= 7
        ):
            self.scrubbing = True
            self.drag = None
            self.seek_marker_from_x(canvas_x)
            self.configure(cursor="sb_h_double_arrow")
            return "break"
        if canvas_x <= x0 + 9:
            mode = "left"
            self.configure(cursor="sb_h_double_arrow")
        elif canvas_x >= x1 - 9:
            mode = "right"
            self.configure(cursor="sb_h_double_arrow")
        else:
            mode = "move"
            for loop_index, (loop_start, loop_end) in enumerate(
                row.loop_regions
            ):
                loop_x0 = x0 + (
                    (row.clip_offset + loop_start * row.clip_width - row.clip_offset)
                    / max(0.001, row.clip_width)
                ) * (x1 - x0)
                loop_x1 = x0 + (
                    (row.clip_offset + loop_end * row.clip_width - row.clip_offset)
                    / max(0.001, row.clip_width)
                ) * (x1 - x0)
                if abs(canvas_x - loop_x0) <= 8:
                    mode = "loop_start"
                    loop_start_value = loop_start
                    loop_end_value = loop_end
                    break
                if abs(canvas_x - loop_x1) <= 8:
                    mode = "loop_end"
                    loop_start_value = loop_start
                    loop_end_value = loop_end
                    break
            loop_index = loop_index if str(mode).startswith("loop_") else -1
            self.configure(
                cursor="sb_h_double_arrow"
                if str(mode).startswith("loop_")
                else "fleur"
            )
        self.drag = {
            "index": index,
            "x": canvas_x,
            "offset": row.clip_offset,
            "width": row.clip_width,
            "mode": mode,
        }
        if str(mode).startswith("loop_"):
            self.drag.update({
                "loop_index": loop_index,
                "loop_start": loop_start_value,
                "loop_end": loop_end_value,
            })

    def _drag(self, event):
        if self.scrubbing:
            self.seek_marker_from_x(float(self.canvasx(event.x)))
            return
        if self.drag is None:
            return
        row = self.rows[self.drag["index"]]
        old_box = self._clip_box(self.drag["index"], row)
        lane_width = max(1.0, self._virtual_width() - 24.0)
        canvas_x = float(self.canvasx(event.x))
        delta = (canvas_x - self.drag["x"]) / lane_width
        if str(self.drag["mode"]).startswith("loop_"):
            box = self._clip_box(self.drag["index"], row)
            local = max(
                0.0,
                min(
                    1.0,
                    (canvas_x - box[0])
                    / max(1.0, box[2] - box[0]),
                ),
            )
            loop_index = int(self.drag["loop_index"])
            original_start = float(self.drag["loop_start"])
            original_end = float(self.drag["loop_end"])
            if self.drag["mode"] == "loop_start":
                new_start = row._snap_source_fraction(
                    min(local, original_end - 0.001)
                )
                row.loop_regions[loop_index] = (
                    max(0.0, new_start),
                    original_end,
                )
            elif self.drag["mode"] == "loop_end":
                new_end = row._snap_source_fraction(
                    max(local, original_start + 0.001)
                )
                row.loop_regions[loop_index] = (
                    original_start,
                    min(1.0, new_end),
                )
            else:
                span = max(0.001, original_end - original_start)
                original_box_delta = (
                    canvas_x - self.drag["x"]
                ) / max(1.0, box[2] - box[0])
                new_start = max(
                    0.0,
                    min(
                        1.0 - span,
                        original_start + original_box_delta,
                    ),
                )
                new_start = row._snap_source_fraction(new_start)
                new_end = min(1.0, new_start + span)
                row.loop_regions[loop_index] = (
                    new_start,
                    new_end,
                )
            row.loop_regions.sort()
            row.loop_has_crossed = False
            row.loop_audio_armed = False
            row.loop_enabled = bool(row.loop_regions)
            self.request_redraw()
        elif self.drag["mode"] == "move":
            row.clip_offset = max(
                -2.0,
                min(
                    2.0,
                    self.drag["offset"] + delta,
                ),
            )
            canvas_height = max(1.0, self.winfo_height())
            row.clip_y = max(
                0.0,
                min(
                    1.0 - row.clip_height,
                    float(event.y) / canvas_height
                    - row.clip_height / 2.0,
                ),
            )
            row.lane_index = max(
                0,
                min(
                    len(self.rows) - 1,
                    int(row.clip_y * len(self.rows)),
                ),
            )
            new_box = self._clip_box(self.drag["index"], row)
            self.move(
                f"clip-{self.drag['index']}",
                new_box[0] - old_box[0],
                new_box[1] - old_box[1],
            )
            self.redraw_playhead()
        elif self.drag["mode"] == "right":
            row.clip_width = max(
                0.12,
                min(
                    1.0 - row.clip_offset,
                    self.drag["width"] + delta,
                ),
            )
        else:
            new_offset = max(
                0.0,
                min(
                    self.drag["offset"] + self.drag["width"] - 0.12,
                    self.drag["offset"] + delta,
                ),
            )
            row.clip_width = (
                self.drag["offset"] + self.drag["width"] - new_offset
            )
            row.clip_offset = new_offset
        if self.drag["mode"] != "move":
            self.request_redraw()

    def _release(self, event):
        if self.scrubbing:
            self.scrubbing = False
            self.configure(cursor="hand2")
            return "break"
        canvas_x = float(self.canvasx(event.x))
        if self.drag and str(self.drag["mode"]).startswith("loop_"):
            row = self.rows[self.drag["index"]]
            loop_index = int(self.drag["loop_index"])
            if 0 <= loop_index < len(row.loop_regions):
                row.active_loop_index = loop_index
                row.reapply_engine_transport_settings()
                row.status_var.set(
                    "Loop region adjusted"
                )
            self.drag = None
            self.configure(cursor="hand2")
            self.redraw()
            return "break"
        if self.drag and abs(canvas_x - self.drag["x"]) < 3:
            row = self.rows[self.drag["index"]]
            if row.duration > 0:
                box = self._clip_box(self.drag["index"], row)
                local = max(
                    0.0,
                    min(
                        1.0,
                        (canvas_x - box[0]) / max(1.0, box[2] - box[0]),
                    ),
                )
                row.seek(local * row.duration)
        moved_row = self.rows[self.drag["index"]] if self.drag else None
        moved_index = self.drag["index"] if self.drag else None
        moved_mode = self.drag["mode"] if self.drag else None
        self.drag = None
        if moved_row is not None:
            if moved_mode == "move":
                clip_center = moved_row.clip_y + moved_row.clip_height / 2.0
                nearest_lane = max(
                    0,
                    min(
                        len(self.rows) - 1,
                        int(round(clip_center * len(self.rows) - 0.5)),
                    ),
                )
                lane_size = 1.0 / max(1, len(self.rows))
                moved_row.lane_index = nearest_lane
                moved_row.clip_y = max(
                    0.0,
                    min(
                        1.0 - moved_row.clip_height,
                        nearest_lane * lane_size
                        + (lane_size - moved_row.clip_height) / 2.0,
                    ),
                )
            moved_row.status_var.set(
                f"Lane {moved_row.lane_index + 1:02d} · "
                f"{moved_row.clip_width * 100:.0f}% width"
            )
            if callable(self.clip_moved_command):
                self.clip_moved_command(moved_index, moved_row.lane_index)
            if self._redraw_after is not None:
                try:
                    self.after_cancel(self._redraw_after)
                except tk.TclError:
                    pass
                self._redraw_after = None
            self.redraw()

    def seek_marker_from_x(self, canvas_x):
        normalized = self._canvas_to_timeline(canvas_x)
        if callable(self.transport_seek_command):
            self.transport_seek_command(normalized)
        self.redraw_playhead()

    def _pan_press(self, event):
        if self.zoom_level <= 1.001:
            return
        self.pan = {
            "x": float(event.x),
            "canvas_x": float(self.canvasx(event.x)),
        }
        self.configure(cursor="fleur")

    def _pan_drag(self, event):
        if self.pan is None or self.zoom_level <= 1.001:
            return
        virtual_width = max(1.0, self._virtual_width())
        desired_left = self.pan["canvas_x"] - float(event.x)
        self.xview_moveto(
            max(
                0.0,
                min(
                    1.0,
                    desired_left / virtual_width,
                ),
            )
        )

    def _pan_release(self, _event=None):
        self.pan = None
        self.configure(cursor="hand2")


class StemMashupPage(ttk.Frame):
    def __init__(self, master, audio_device="", device="cpu"):
        super().__init__(master, style="TFrame", padding=(0, 8, 0, 0))
        self.audio_device = audio_device
        self.device = device
        self.rows = []
        self.selected_row = None
        self.closed = False
        self.transport_playing = False
        self.transport_position = 0.0
        self.transport_started_at = 0.0
        self.transport_duration = 0.0
        self.transport_visible = True
        self.recording = False
        self.record_process = None
        self._last_full_timeline_redraw = 0.0
        self._loop_transport_row = None
        self._loop_transport_start = 0.0
        self._loop_transport_end = 1.0
        self._loop_transport_cycle_started_at = 0.0
        self.master_volume_var = tk.DoubleVar(value=1.0)
        self.master_volume_text_var = tk.StringVar(value="100%")
        self.mashup_output_dir_var = tk.StringVar(
            value=os.path.join(
                os.path.expanduser("~"),
                "AI DJ Auto-Cue",
                "Mashups",
            )
        )
        header = ttk.Frame(self, style="TFrame")
        header.pack(fill="x", pady=(0, 6))
        ttk.Label(
            header,
            text="8-Track Stem Mashup",
            style="Page.TLabel",
        ).pack(side="left")
        volume_frame = ttk.Frame(header, style="TFrame")
        volume_frame.pack(side="left", padx=(16, 6))
        ttk.Label(volume_frame, text="Volume", style="Muted.TLabel").pack(
            side="left",
            padx=(0, 4),
        )
        SegmentedVolumeSlider(
            volume_frame,
            variable=self.master_volume_var,
            command=self.set_master_volume,
            width=96,
            height=18,
        ).pack(side="left")
        ttk.Label(
            volume_frame,
            textvariable=self.master_volume_text_var,
            style="Muted.TLabel",
            width=4,
        ).pack(side="left", padx=(4, 0))
        ttk.Button(
            header,
            text="Play All",
            command=self.play_all,
            style="Accent.TButton",
        ).pack(side="left", padx=(16, 0))
        ttk.Button(
            header,
            text="Pause All",
            command=self.pause_all,
        ).pack(side="left", padx=(6, 0))
        ttk.Button(
            header,
            text="Stop All",
            command=self.stop_all,
        ).pack(side="left", padx=(6, 0))
        ttk.Button(
            header,
            text="Sync Selected",
            command=self.sync_selected,
        ).pack(side="left", padx=(12, 0))
        ttk.Button(
            header,
            text="Sync All",
            command=self.sync_all,
        ).pack(side="left", padx=(6, 0))
        self.master_status_var = tk.StringVar(
            value="Drop MP3 or VirtualDJ .vdjstems files into any row"
        )
        ttk.Label(
            header,
            textvariable=self.master_status_var,
            style="Muted.TLabel",
        ).pack(side="left", padx=(16, 0))
        ttk.Button(
            header,
            text="Add Files",
            command=self.pick_files,
        ).pack(side="right")
        ttk.Button(
            header,
            text="Save To",
            command=self.pick_mashup_output_dir,
        ).pack(side="right", padx=(0, 6))
        self.record_button = ttk.Button(
            header,
            text="Record MP3",
            command=self.record_mashup,
            style="Accent.TButton",
        )
        self.record_button.pack(side="right", padx=(0, 6))
        ttk.Button(
            header,
            text="Restart Marker",
            command=self.restart_marker,
        ).pack(side="left", padx=(12, 0))
        workspace = ttk.Frame(self, style="TFrame")
        workspace.pack(fill="both", expand=True)
        workspace.columnconfigure(0, minsize=366)
        workspace.columnconfigure(1, weight=1)
        workspace.rowconfigure(0, weight=1)
        rows_frame = ttk.Frame(workspace, style="TFrame")
        rows_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        rows_frame.rowconfigure(tuple(range(8)), weight=1, uniform="mashup_rack")
        for row_number in range(1, 9):
            row = StemMashupRow(
                rows_frame,
                row_number,
                audio_device=audio_device,
                device=device,
                select_command=self.select_row,
                transport_toggle_command=self.toggle_row_transport,
            )
            row.master_volume_provider = lambda: self.master_volume_var.get()
            row.transport_position_provider = lambda: self.transport_position
            row.grid(
                row=row_number - 1,
                column=0,
                sticky="nsew",
                pady=(0, 4),
            )
            self.rows.append(row)
        timeline_shell = ttk.Frame(workspace, style="TFrame")
        timeline_shell.grid(row=0, column=1, sticky="nsew")
        timeline_shell.columnconfigure(0, weight=1)
        timeline_shell.rowconfigure(0, weight=1)
        self.timeline = StemMashupTimeline(
            timeline_shell,
            self.rows,
            self.select_row,
            clip_moved_command=self.move_clip_to_lane,
            transport_provider=self.transport_progress,
            loop_command=self.toggle_timeline_loop,
            loop_remove_command=self.remove_timeline_loop,
            jump_loop_command=self.jump_timeline_loop,
            copy_command=self.copy_timeline_clip,
            generate_stems_command=self.generate_stems_for_clip,
            transport_seek_command=self.seek_mashup_transport,
            transport_toggle_command=self.toggle_row_transport,
        )
        self.timeline.grid(row=0, column=0, sticky="nsew")
        self.timeline_scrollbar = ttk.Scrollbar(
            timeline_shell,
            orient="horizontal",
            command=self.timeline.xview,
        )
        self.timeline_scrollbar.grid(row=1, column=0, sticky="ew")
        self.timeline_scrollbar.grid_remove()
        self.timeline.set_horizontal_scrollbar(self.timeline_scrollbar)
        for row in self.rows:
            row.waveform_changed_command = self.timeline.redraw
        if DND_FILES is not None:
            try:
                self.drop_target_register(DND_FILES)
                self.dnd_bind("<<Drop>>", self.drop_files)
            except tk.TclError:
                pass
        self.after(50, self._tick)

    def toggle_row_transport(self, row):
        self.select_row(self.rows.index(row))
        loaded_duration = max(
            (
                candidate.duration
                for candidate in self.rows
                if candidate.filepath and candidate.duration > 0
            ),
            default=0.0,
        )
        if not row.filepath:
            row.pick_file()
            return
        resume_from_disabled = not row.timeline_enabled
        actual_playing = any(
            engine.alive and engine.playing
            for engine in row.engines.values()
        )
        if self.transport_playing and actual_playing:
            row.pause()
            for engine in row.engines.values():
                try:
                    engine.command("set_property", "pause", True)
                except (OSError, RuntimeError):
                    pass
            row.timeline_started = True
            row.timeline_enabled = False
            self.master_status_var.set(
                f"Paused row {row.row_number:02d}; "
                "the mashup marker continues"
            )
            return
        clip_start, clip_end = row.timeline_bounds()
        other_rows_playing = any(
            candidate is not row
            and candidate.playing
            for candidate in self.rows
        )
        if not other_rows_playing:
            for candidate in self.rows:
                if candidate is row or not candidate.filepath:
                    continue
                candidate.timeline_enabled = False
                candidate.timeline_started = False
                candidate.independent_play = False
                if candidate.playing:
                    candidate.pause()
        if self.transport_playing and other_rows_playing and not row.playing:
            row.timeline_enabled = True
            row.timeline_started = True
            row.independent_play = True
            row.toggle_play_direct()
            if (
                row.keep_loop_alive_var.get()
                and row.loop_enabled
                and row.loop_regions
            ):
                loop_index = max(
                    0,
                    min(
                        row.active_loop_index,
                        len(row.loop_regions) - 1,
                    ),
                )
                source_start, _source_end = row.loop_regions[loop_index]
                row.loop_audio_armed = True
                row.seek(source_start * row.duration)
            else:
                clip_start, clip_end = row.timeline_bounds()
                clip_span = max(0.001, clip_end - clip_start)
                if clip_start <= self.transport_position <= clip_end:
                    local_progress = (
                        self.transport_position - clip_start
                    ) / clip_span
                else:
                    local_progress = 0.0
                row.seek(max(0.0, min(1.0, local_progress)) * row.duration)
            self.master_status_var.set(
                f"Playing row {row.row_number:02d} independently; "
                "the mashup marker stays in place"
            )
            return
        if (
            not self.transport_visible
            or self.transport_position < clip_start
            or self.transport_position > clip_end
            or (resume_from_disabled and not row.loop_enabled)
        ):
            if not self.transport_visible:
                self.transport_position = clip_start
        self.transport_duration = max(
            loaded_duration,
            row.duration,
        )
        if self.transport_duration <= 0:
            self.master_status_var.set(
                "Track duration unavailable"
            )
            return
        self.transport_visible = True
        self.transport_playing = True
        row.timeline_enabled = True
        row.independent_play = False
        self.transport_started_at = (
            time.monotonic()
            - self.transport_position * self.transport_duration
        )
        self.align_clip_to_transport(row)
        if (
            resume_from_disabled
            and row.loop_enabled
            and row.loop_regions
        ):
            loop_index = max(
                0,
                min(
                    row.active_loop_index,
                    len(row.loop_regions) - 1,
                ),
            )
            loop_source_start, _loop_source_end = row.loop_regions[loop_index]
            row.seek(loop_source_start * row.duration)
        actual_playing = any(
            engine.alive and engine.playing
            for engine in row.engines.values()
        )
        if not row.playing or not actual_playing:
            row.playing = False
            row.play_var.set("▶")
            self.transport_playing = False
            self.master_status_var.set(
                f"Playback failed for row {row.row_number:02d}: "
                f"{row.status_var.get()}"
            )
            return
        self.master_status_var.set(
            f"Playing mashup from "
            f"{AutoCueApp._format_duration(self.transport_position * self.transport_duration)}"
        )

    def pick_files(self):
        paths = filedialog.askopenfilenames(
            filetypes=[
                ("Mixable files", "*.mp3 *.flac *.wav *.m4a *.aac *.ogg *.vdjstems"),
            ]
        )
        if paths:
            self.load_files(paths)

    def drop_files(self, event):
        try:
            paths = list(self.tk.splitlist(event.data))
        except (tk.TclError, TypeError, ValueError):
            paths = [str(event.data).strip("{}")]
        self.load_files(paths)
        return "break"

    def load_files(self, paths):
        targets = iter(str(path) for path in paths if os.path.isfile(str(path)))
        loaded = 0
        for row in self.rows:
            if row.filepath:
                continue
            try:
                path = next(targets)
            except StopIteration:
                break
            row.load_file(path)
            loaded += 1
        self.master_status_var.set(
            f"Loaded {loaded} file{'s' if loaded != 1 else ''}"
            if loaded
            else "All 8 rows are full or the dropped item was not a local file"
        )

    def select_row(self, index):
        self.selected_row = index
        for row_index, row in enumerate(self.rows):
            row.set_selected(row_index == index)
        self.master_status_var.set(
            f"Selected row {index + 1:02d}; click Sync Selected to match it"
        )

    def toggle_timeline_loop(self, index):
        if not 0 <= index < len(self.rows):
            return
        row = self.rows[index]
        if not row.filepath:
            self.master_status_var.set("Load a clip before enabling loop")
            return
        previous_loop_index = row.active_loop_index
        row.toggle_clip_loop()
        row.select_next_loop(self.transport_position)
        if (
            row.active_loop_index != previous_loop_index
            and row.playing
            and row.loop_regions
        ):
            source_start, source_end = row.loop_regions[row.active_loop_index]
            loop_start = row.clip_offset + source_start * row.clip_width
            loop_end = row.clip_offset + source_end * row.clip_width
            if loop_start <= self.transport_position < loop_end:
                row.seek(source_start * row.duration)
        loop_start, loop_end = row.loop_timeline_bounds()
        row.loop_has_crossed = self.transport_position >= loop_start
        row.loop_audio_armed = (
            row.keep_loop_alive_var.get()
            and self.transport_playing
            and row.playing
            and self.transport_position >= loop_end
        )
        if row.loop_audio_armed:
            self.arm_loop_transport(row)
        row.reapply_engine_transport_settings()
        self.master_status_var.set(
            f"Row {row.row_number:02d}: "
            f"{len(row.loop_regions)} loop"
            f"{'s' if len(row.loop_regions) != 1 else ''} armed"
        )

    def remove_timeline_loop(self, index, loop_index):
        if not 0 <= index < len(self.rows):
            return
        row = self.rows[index]
        row.remove_loop_region(loop_index)
        if self._loop_transport_row is row:
            self._loop_transport_row = None
        row.select_next_loop(self.transport_position)
        row.reapply_engine_transport_settings()
        self.align_clip_to_transport(row)
        self.master_status_var.set(
            f"Removed loop {loop_index + 1} from row "
            f"{row.row_number:02d}; "
            f"{len(row.loop_regions)} remaining"
        )

    def jump_timeline_loop(self, index, direction):
        if not 0 <= index < len(self.rows):
            return
        row = self.rows[index]
        if len(row.loop_regions) < 2:
            return
        cue_starts = sorted(
            (
                row.clip_offset + source_start * row.clip_width,
                loop_index,
            )
            for loop_index, (source_start, _source_end)
            in enumerate(row.loop_regions)
        )
        current = self.transport_position
        if direction < 0:
            candidates = [
                cue for cue in cue_starts
                if cue[0] < current - 0.0001
            ]
            target_position, loop_index = (
                candidates[-1] if candidates else cue_starts[-1]
            )
        else:
            candidates = [
                cue for cue in cue_starts
                if cue[0] > current + 0.0001
            ]
            target_position, loop_index = (
                candidates[0] if candidates else cue_starts[0]
            )
        row.active_loop_index = loop_index
        row.loop_audio_armed = False
        self.seek_mashup_transport(target_position)
        self.timeline.redraw()
        self.master_status_var.set(
            f"Marker moved to loop cue {loop_index + 1} on row "
            f"{row.row_number:02d}"
        )

    def copy_timeline_clip(self, index):
        if not 0 <= index < len(self.rows):
            return
        source = self.rows[index]
        if not source.filepath:
            self.master_status_var.set("Select a loaded clip to copy")
            return
        target = next(
            (
                row
                for row in self.rows
                if row is not source and not row.filepath
            ),
            None,
        )
        if target is None:
            self.master_status_var.set(
                "All 8 rows are occupied; remove a clip first"
            )
            return
        state = source.capture_mashup_state()
        state["engines"] = {}
        state["playing"] = False
        state["position"] = 0.0
        state["timeline_started"] = False
        if (
            source.selection_start is not None
            and source.selection_end is not None
        ):
            state["source_start"] = min(
                source.selection_start,
                source.selection_end,
            )
            state["source_end"] = max(
                source.selection_start,
                source.selection_end,
            )
        state["selection_start"] = None
        state["selection_end"] = None
        state["clip_width"] = max(
            0.16,
            state["clip_width"]
            * (state["source_end"] - state["source_start"])
        )
        state["clip_offset"] = min(
            1.0 - state["clip_width"],
            state["clip_offset"] + max(0.08, state["clip_width"] * 0.3),
        )
        state["lane_index"] = target.row_number - 1
        state["clip_y"] = (
            state["lane_index"] / len(self.rows)
            + 0.006
        )
        target.apply_mashup_state(state)
        target.stem_mode_var.set(source.stem_mode_var.get())
        source.selection_start = None
        source.selection_end = None
        target.loop_regions = []
        target.loop_enabled = False
        target.loop_has_crossed = False
        self.select_row(target.row_number - 1)
        self.timeline.redraw()
        self.master_status_var.set(
            f"Copied clip to row {target.row_number:02d}; "
            "drag it to the desired mashup position"
        )

    def generate_stems_for_clip(self, index):
        if not 0 <= index < len(self.rows):
            return
        row = self.rows[index]
        if not row.filepath or row.stem_filepath:
            self.master_status_var.set(
                "This row already has stems or has no track"
            )
            return
        row._separate_in_background()
        self.master_status_var.set(
            f"Generating 5 stems for row {row.row_number:02d}"
        )

    def move_clip_to_lane(self, source_index, lane_index):
        source_index = max(0, min(len(self.rows) - 1, int(source_index)))
        lane_index = max(0, min(len(self.rows) - 1, int(lane_index)))
        if source_index == lane_index:
            self.select_row(source_index)
            row = self.rows[source_index]
            self.align_clip_to_transport(row)
            timeline_duration = max(
                self.transport_duration,
                *(item.duration for item in self.rows),
                0.0,
            )
            self.master_status_var.set(
                f"Row {lane_index + 1:02d} clip moved to "
                f"{AutoCueApp._format_duration(row.clip_offset * timeline_duration)}"
            )
            return
        source = self.rows[source_index]
        destination = self.rows[lane_index]
        source_state = source.capture_mashup_state()
        destination_state = destination.capture_mashup_state()
        source_state["lane_index"] = lane_index
        destination_state["lane_index"] = source_index
        if not destination_state["filepath"]:
            destination_state["clip_y"] = source_index / 8.0 + 0.006
            destination_state["clip_offset"] = 0.0
            destination_state["clip_width"] = 0.33
        destination.apply_mashup_state(source_state)
        source.apply_mashup_state(destination_state)
        self.select_row(lane_index)
        self.align_clip_to_transport(destination)
        timeline_duration = max(
            self.transport_duration,
            *(item.duration for item in self.rows),
            0.0,
        )
        timeline_seconds = destination.clip_offset * timeline_duration
        self.master_status_var.set(
            f"Moved clip from row {source_index + 1:02d} "
            f"to active row {lane_index + 1:02d} at "
            f"{AutoCueApp._format_duration(timeline_seconds)}"
        )

    def align_clip_to_transport(self, row):
        if (
            not self.transport_playing
            or self.transport_duration <= 0
            or not row.filepath
            or not row.timeline_enabled
        ):
            return
        if (
            row.loop_enabled
            and row.loop_audio_armed
            and row.loop_regions
        ):
            has_playing_engine = any(
                engine.alive and engine.playing
                for engine in row.engines.values()
            )
            if not row.playing or not has_playing_engine:
                row.toggle_play_direct()
            return
        clip_start, clip_end = row.timeline_bounds()
        use_loop_source = False
        if (
            row.loop_enabled
            and row.selection_start is not None
            and row.selection_end is not None
        ):
            loop_start, loop_end = row.loop_timeline_bounds()
            if self.transport_position >= loop_start:
                use_loop_source = True
                local_progress = (
                    (
                        self.transport_position - loop_start
                    )
                    % max(0.001, loop_end - loop_start)
                ) / max(0.001, loop_end - loop_start)
            else:
                local_progress = (
                    self.transport_position - clip_start
                ) / max(0.001, clip_end - clip_start)
        else:
            local_progress = (
                self.transport_position - clip_start
            ) / max(0.001, clip_end - clip_start)
        if local_progress < 0.0:
            if row.playing:
                row.pause()
            row.timeline_started = False
            return
        if local_progress >= 1.0:
            if row.playing:
                row.pause()
            row.timeline_started = True
            return
        row.timeline_started = True
        has_live_engine = any(
            engine.alive and engine.playing
            for engine in row.engines.values()
        )
        if row.playing and not has_live_engine:
            row.playing = False
            row.play_var.set("▶")
        if not row.playing or not has_live_engine:
            row.toggle_play_direct()
        if use_loop_source:
            loop_index = max(
                0,
                min(
                    row.active_loop_index,
                    len(row.loop_regions) - 1,
                ),
            )
            source_start, source_end = row.loop_regions[loop_index]
            source_progress = (
                source_start
                + max(0.0, min(1.0, local_progress))
                * (source_end - source_start)
            )
        else:
            source_progress = max(0.0, min(1.0, local_progress))
        row.seek(source_progress * row.duration)

    def arm_loop_transport(self, row):
        if (
            not row.loop_enabled
            or not row.loop_regions
            or not row.keep_loop_alive_var.get()
            or not row.playing
            or self.transport_duration <= 0
        ):
            return
        loop_start, loop_end = row.loop_timeline_bounds()
        timeline_span = max(0.001, loop_end - loop_start)
        if loop_end <= loop_start:
            return
        self._loop_transport_row = row
        self._loop_transport_start = loop_start
        self._loop_transport_end = loop_end
        self._loop_transport_cycle_started_at = time.monotonic()
        self.transport_position = loop_start
        row.loop_audio_armed = True
        loop_index = max(
            0,
            min(
                row.active_loop_index,
                len(row.loop_regions) - 1,
            ),
        )
        source_start, _source_end = row.loop_regions[loop_index]
        row.seek(source_start * row.duration)

    def transport_progress(self):
        if (
            self.transport_playing
            and self.transport_duration > 0
        ):
            self.transport_position = min(
                1.0,
                max(
                    0.0,
                    (
                        time.monotonic()
                        - self.transport_started_at
                    )
                    / self.transport_duration,
                ),
            )
        if not self.transport_visible:
            self.transport_position = 0.0
        return self.transport_position

    def seek_mashup_transport(self, normalized):
        self.transport_visible = True
        self.transport_position = max(
            0.0,
            min(1.0, float(normalized)),
        )
        self._loop_transport_row = None
        if self.transport_playing and self.transport_duration > 0:
            self.transport_started_at = (
                time.monotonic()
                - self.transport_position * self.transport_duration
            )
        for row in self.rows:
            if not row.filepath:
                continue
            if not row.timeline_enabled:
                row.timeline_started = False
                continue
            row.select_next_loop(self.transport_position)
            clip_start, clip_end = row.timeline_bounds()
            inside = clip_start <= self.transport_position <= clip_end
            row.timeline_started = inside
            if row.loop_enabled and row.loop_regions:
                if not row.keep_loop_alive_var.get():
                    row.loop_audio_armed = False
                else:
                    loop_start, loop_end = row.loop_timeline_bounds()
                    row.loop_audio_armed = (
                        row.playing
                        and self.transport_position >= loop_end
                    )
                    if (
                        row.loop_audio_armed
                        and row.playing
                        and row.loop_regions
                    ):
                        pass
            if inside:
                self.align_clip_to_transport(row)
            elif row.playing:
                row.pause()
        self.master_status_var.set(
            "Marker "
            f"{AutoCueApp._format_duration(self.transport_position * self.transport_duration)}"
        )

    def align_looped_row_to_transport(self, row):
        if (
            not row.loop_enabled
            or not row.loop_regions
            or not row.loop_audio_armed
            or row.duration <= 0
        ):
            return
        loop_index = max(
            0,
            min(
                row.active_loop_index,
                len(row.loop_regions) - 1,
            ),
        )
        source_start, source_end = row.loop_regions[loop_index]
        timeline_start, timeline_end = row.loop_timeline_bounds()
        timeline_span = max(0.001, timeline_end - timeline_start)
        if self.transport_position < timeline_end:
            return
        loop_progress = (
            (self.transport_position - timeline_start)
            % timeline_span
        ) / timeline_span
        target = (
            source_start
            + max(0.0, min(1.0, loop_progress))
            * (source_end - source_start)
        ) * row.duration
        current = row.current_position()
        if abs(current - target) > 0.025:
            row.seek(target)

    def set_master_volume(self, value):
        volume = max(0.0, min(1.0, float(value)))
        self.master_volume_var.set(volume)
        self.master_volume_text_var.set(f"{int(round(volume * 100))}%")
        for row in self.rows:
            row.apply_master_volume()

    def restart_marker(self):
        self.transport_playing = False
        self.transport_position = 0.0
        self.transport_started_at = 0.0
        self.transport_visible = True
        for row in self.rows:
            if row.playing:
                row.pause()
            row.timeline_started = False
            row.seek(0.0)
        self.master_status_var.set("Marker returned to the timeline left edge")

    def record_mashup(self):
        loaded = [row for row in self.rows if row.filepath]
        if not loaded:
            self.master_status_var.set(
                "Load at least one clip before recording"
            )
            return
        folder = self.mashup_output_dir_var.get().strip()
        if not folder:
            self.pick_mashup_output_dir()
            folder = self.mashup_output_dir_var.get().strip()
        if not folder:
            return
        os.makedirs(folder, exist_ok=True)
        output_path = os.path.join(
            folder,
            f"AI_DJ_Mashup_{time.strftime('%Y%m%d_%H%M%S')}.mp3",
        )
        self.record_button.configure(state="disabled")
        self.recording = True
        self.play_all()
        self.master_status_var.set(
            "Rendering arranged clips to 320 kbps MP3…"
        )

        def render():
            error = ""
            try:
                self._render_mashup_mp3(loaded, output_path)
            except Exception as exc:
                error = str(exc)

            def finish():
                stopped_by_user = not self.recording
                self.recording = False
                self.record_process = None
                self.record_button.configure(state="normal")
                self.master_status_var.set(
                    f"Recording stopped: {output_path}"
                    if stopped_by_user
                    else (
                        f"Record failed: {error}"
                        if error
                        else f"Recorded: {output_path}"
                    )
                )

            try:
                self.after(0, finish)
            except tk.TclError:
                pass

        threading.Thread(target=render, daemon=True).start()

    def _render_mashup_mp3(self, rows, output_path):
        timeline_duration = max(
            (float(row.duration) for row in rows if row.duration > 0),
            default=0.0,
        )
        if timeline_duration <= 0:
            raise RuntimeError("Loaded clips have no readable duration")
        command = [FFMPEG_BIN, "-y", "-v", "error"]
        for row in rows:
            command.extend(["-i", row.filepath if not row.stem_filepath else row.stem_filepath])
        filters = []
        output_labels = []
        master_volume = max(
            0.0,
            min(1.0, float(self.master_volume_var.get())),
        )
        for input_index, row in enumerate(rows):
            delay_ms = max(
                0,
                round(row.clip_offset * timeline_duration * 1000.0),
            )
            clip_duration = max(
                0.1,
                min(
                    float(row.duration)
                    * max(0.001, row.source_end - row.source_start),
                    row.clip_width * timeline_duration,
                ),
            )
            source_start = (
                max(0.0, row.source_start) * float(row.duration)
            )
            if row.stem_filepath:
                streams = StemMashupRow.STEM_LABELS
            elif row.stem_waveform_futures:
                streams = ("mix",)
            else:
                streams = ("mix",)
            for stream_index, stream_name in enumerate(streams):
                if stream_name == "mix":
                    active_gains = [
                        float(row.stem_vars[label].get())
                        for label in row.stem_waveform_futures
                        if label in row.stem_vars
                    ]
                    gain = (
                        max(active_gains, default=1.0)
                        * row.row_volume_var.get()
                        * master_volume
                    )
                    ffmpeg_stream = 0
                else:
                    gain = (
                        float(row.stem_vars[stream_name].get())
                        * row.row_volume_var.get()
                        * master_volume
                    )
                    ffmpeg_stream = stream_index
                if gain <= 0.001:
                    continue
                label = f"clip_{input_index}_{stream_index}"
                filters.append(
                    f"[{input_index}:a:{ffmpeg_stream}]"
                    f"atrim=start={source_start:.3f}:"
                    f"duration={clip_duration:.3f},"
                    "asetpts=N/SR/TB,"
                    f"adelay={delay_ms}:all=1,"
                    f"volume={gain:.5f}"
                    f"[{label}]"
                )
                output_labels.append(f"[{label}]")
        if not output_labels:
            raise RuntimeError("All loaded stems are muted")
        filters.append(
            "".join(output_labels)
            + f"amix=inputs={len(output_labels)}:"
            "duration=longest:normalize=0,"
            "alimiter=limit=0.95[outmix]"
        )
        si = subprocess.STARTUPINFO() if os.name == "nt" else None
        if si:
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        command.extend(
            [
                "-filter_complex",
                ";".join(filters),
                "-map",
                "[outmix]",
                "-c:a",
                "libmp3lame",
                "-b:a",
                "320k",
                output_path,
            ]
        )
        process = subprocess.Popen(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            startupinfo=si,
        )
        self.record_process = process
        _stdout, stderr = process.communicate()
        self.record_process = None
        if process.returncode != 0 and self.recording:
            raise RuntimeError(
                stderr.decode("utf-8", errors="replace").strip()
                or f"FFmpeg exited with code {process.returncode}"
            )

    def pick_mashup_output_dir(self):
        folder = filedialog.askdirectory(
            title="Save Mashup Recording",
            initialdir=self.mashup_output_dir_var.get()
            if os.path.isdir(self.mashup_output_dir_var.get())
            else None,
        )
        if folder:
            self.mashup_output_dir_var.set(os.path.abspath(folder))
            self.master_status_var.set(
                f"Recording folder: {folder}"
            )

    def sync_selected(self):
        if self.selected_row is None:
            self.master_status_var.set("Select a numbered row first")
            return
        selected = self.rows[self.selected_row]
        if not selected.filepath or selected.bpm <= 0:
            self.master_status_var.set(
                "Selected row needs a tagged BPM"
            )
            return
        references = [
            row
            for index, row in enumerate(self.rows)
            if index != self.selected_row
            and row.filepath
            and row.bpm > 0
            and row.playing
        ]
        if not references:
            references = [
                row
                for index, row in enumerate(self.rows)
                if index != self.selected_row
                and row.filepath
                and row.bpm > 0
            ]
        if not references:
            self.master_status_var.set(
                "Load another BPM-tagged row to sync against"
            )
            return
        target = references[0]
        selected.sync_to(target.bpm)
        self.master_status_var.set(
            f"Row {selected.row_number:02d} synced to row {target.row_number:02d}"
        )

    def sync_all(self):
        candidates = [
            row for row in self.rows if row.filepath and row.bpm > 0
        ]
        if not candidates:
            self.master_status_var.set("No BPM-tagged tracks loaded")
            return
        master = (
            self.rows[self.selected_row]
            if self.selected_row is not None
            and self.rows[self.selected_row] in candidates
            else next((row for row in candidates if row.playing), candidates[0])
        )
        synced = 0
        for row in candidates:
            if row is master:
                continue
            if row.sync_to(master.bpm):
                synced += 1
        self.master_status_var.set(
            f"Synced {synced} row{'s' if synced != 1 else ''} to "
            f"{master.bpm:.1f} BPM"
        )

    def play_all(self):
        loaded = [row for row in self.rows if row.filepath]
        if not loaded:
            self.transport_playing = False
            self.transport_visible = False
            self.master_status_var.set("Load at least one clip before Play All")
            return
        for row in loaded:
            if (
                abs(row.clip_width - 0.33) < 0.01
                and abs(row.clip_offset) < 0.001
            ):
                row.clip_width = 1.0
        earliest_clip_start = min(
            row.timeline_bounds()[0] for row in loaded
        )
        self.transport_position = earliest_clip_start
        self.transport_duration = max(
            (row.duration for row in loaded),
            default=0.0,
        )
        self.transport_started_at = (
            time.monotonic()
            - self.transport_position * self.transport_duration
        )
        self.transport_playing = bool(loaded and self.transport_duration > 0)
        self.transport_visible = bool(loaded)
        for row in loaded:
            row.timeline_enabled = True
            row.timeline_started = False
            row.independent_play = False
            row.position = 0.0
            for engine in list(row.engines.values()):
                try:
                    engine.pause()
                    engine.seek(0.0)
                except (OSError, RuntimeError):
                    pass
            row.playing = False
            row.play_var.set("▶")
        for row in loaded:
            clip_start, _clip_end = row.timeline_bounds()
            if clip_start <= self.transport_position + 0.0001:
                row.timeline_started = True
                row.toggle_play_direct()
                if self.transport_duration > 0:
                    self.align_clip_to_transport(row)
        eligible = [
            row
            for row in loaded
            if row.timeline_bounds()[0]
            <= self.transport_position + 0.0001
        ]
        if eligible and not any(
            engine.alive and engine.playing
            for row in eligible
            for engine in row.engines.values()
        ):
            self.transport_playing = False
            self.master_status_var.set(
                "Playback did not start: check the selected audio output"
            )
            return
        if not eligible:
            self.transport_playing = False
            self.master_status_var.set(
                "No clip starts at the current marker; drag a clip left or move marker"
            )
            return
        self.master_status_var.set(
            f"Starting {len(loaded)} mashup row{'s' if len(loaded) != 1 else ''}"
        )

    def pause_all(self):
        self.transport_playing = False
        self._loop_transport_row = None
        for row in self.rows:
            row.timeline_enabled = False
            if row.playing:
                row.pause()
        self.master_status_var.set("Mashup paused")

    def stop_all(self):
        self.transport_playing = False
        self._loop_transport_row = None
        for row in self.rows:
            row.timeline_enabled = False
            row.pause()
            row.timeline_started = False
        self.master_status_var.set(
            "Mashup stopped; marker held at current timeline position"
        )
        if self.recording:
            self.recording = False
            process = self.record_process
            if process is not None and process.poll() is None:
                process.terminate()

    def _tick(self):
        if self.closed:
            return
        any_audio_playing = False
        for row in self.rows:
            row.tick()
            actual_playing = any(
                engine.alive and engine.playing
                for engine in row.engines.values()
            )
            if (
                row.loop_enabled
                and row.loop_regions
                and row.timeline_enabled
                and row.keep_loop_alive_var.get()
                and row.loop_audio_armed
                and row.engines
                and not actual_playing
            ):
                row.reapply_engine_transport_settings()
                for engine in row.engines.values():
                    try:
                        engine.play()
                    except (OSError, RuntimeError):
                        pass
                actual_playing = any(
                    engine.alive and engine.playing
                    for engine in row.engines.values()
                )
            if row.playing != actual_playing:
                row.playing = actual_playing
                row.play_var.set("Ⅱ" if actual_playing else "▶")
            any_audio_playing = any_audio_playing or actual_playing
        if any_audio_playing and not self.transport_playing:
            self.transport_duration = max(
                (
                    row.duration
                    for row in self.rows
                    if row.filepath and row.duration > 0
                ),
                default=max(1.0, self.transport_duration),
            )
            self.transport_started_at = (
                time.monotonic()
                - self.transport_position * self.transport_duration
            )
            self.transport_playing = True
            self.transport_visible = True
        if self.transport_visible:
            for row in self.rows:
                if not row.filepath or not row.playing:
                    continue
                inside_clip = (
                    row.timeline_bounds()[0]
                    <= self.transport_position
                    <= row.timeline_bounds()[1]
                )
                if not inside_clip and not row.independent_play:
                    if not row.loop_enabled:
                        row.pause()
        if self.transport_playing and self.transport_duration > 0:
            loop_row = self._loop_transport_row
            if loop_row is not None and (
                not loop_row.loop_enabled
                or not loop_row.loop_regions
                or not loop_row.keep_loop_alive_var.get()
                or not loop_row.playing
            ):
                self._loop_transport_row = None
            elapsed = time.monotonic() - self.transport_started_at
            self.transport_position = min(
                1.0,
                elapsed / self.transport_duration,
            )
            for loop_row in self.rows:
                if (
                    not loop_row.filepath
                    or not loop_row.loop_enabled
                    or not loop_row.loop_regions
                    or not loop_row.keep_loop_alive_var.get()
                    or not loop_row.timeline_enabled
                    or not loop_row.playing
                ):
                    continue
                previous_loop_index = loop_row.active_loop_index
                loop_row.select_next_loop(self.transport_position)
                active_index = loop_row.active_loop_index
                source_start, source_end = loop_row.loop_regions[active_index]
                loop_start = (
                    loop_row.clip_offset
                    + source_start * loop_row.clip_width
                )
                loop_end = (
                    loop_row.clip_offset
                    + source_end * loop_row.clip_width
                )
                if active_index != previous_loop_index:
                    loop_row.seek(source_start * loop_row.duration)
                    loop_row.loop_audio_armed = False
                    loop_row.loop_has_crossed = False
                released_in_stay_on = (
                    loop_row.stay_on_var.get()
                    and active_index == loop_row.stay_on_released_index
                )
                if (
                    self.transport_position >= loop_end
                    and not released_in_stay_on
                ):
                    if not loop_row.loop_audio_armed:
                        loop_row.loop_audio_armed = True
                        loop_row.seek(source_start * loop_row.duration)
                        if (
                            loop_row.stay_on_var.get()
                            and active_index != loop_row.stay_on_released_index
                        ):
                            loop_row.stay_on_var.set(False)
                            loop_row.keep_loop_alive_var.set(True)
                            loop_row.keep_loop_widget.configure(
                                text="Reloop"
                            )
                            loop_row.stay_on_released_index = None
                else:
                    loop_row.loop_audio_armed = False
            for row in self.rows:
                clip_start, clip_end = row.timeline_bounds()
                if (
                    row.filepath
                    and row.timeline_enabled
                    and not row.timeline_started
                    and self.transport_position >= clip_start
                ):
                    row.timeline_started = True
                    has_live_engine = any(
                        engine.alive and engine.playing
                        for engine in row.engines.values()
                    )
                    if row.playing and not has_live_engine:
                        row.playing = False
                        row.play_var.set("▶")
                    if not row.playing or not has_live_engine:
                        row.toggle_play_direct()
                    self.align_clip_to_transport(row)
                if (
                    row.filepath
                    and row.timeline_started
                    and self.transport_position >= clip_end
                    and row.playing
                    and not row.loop_enabled
                ):
                    row.pause()
            if self.transport_position >= 1.0:
                self.transport_playing = False
                self.master_status_var.set("Mashup playback complete")
        if hasattr(self, "timeline"):
            self.timeline.redraw_playhead()
            now = time.monotonic()
            if (
                self.timeline.drag is None
                and now - self._last_full_timeline_redraw >= 0.5
            ):
                self.timeline.redraw()
                self._last_full_timeline_redraw = now
        try:
            self.after(50, self._tick)
        except tk.TclError:
            pass

    def destroy(self):
        self.closed = True
        self.stop_all()
        for row in self.rows:
            row.close_engines()
        return super().destroy()


def make_treeview_sortable(tree, columns, numeric_columns=None, id_column=0):
    numeric_columns = set(numeric_columns or ())
    directions = {}

    def sort_by(column):
        reverse = not directions.get(column, False)
        directions[column] = reverse
        rows = [(tree.set(item_id, column), item_id) for item_id in tree.get_children("")]
        if column in numeric_columns:
            def number(value):
                text = str(value).strip()
                if column == "duration" and ":" in text:
                    try:
                        minutes, seconds = text.split(":", 1)
                        return float(minutes) * 60.0 + float(seconds)
                    except ValueError:
                        return 0.0
                match = re.search(r"[-+]?\d+(?:\.\d+)?", text)
                return float(match.group(0)) if match else 0.0
            rows.sort(key=lambda row: number(row[0]), reverse=reverse)
        else:
            rows.sort(key=lambda row: str(row[0]).casefold(), reverse=reverse)
        for index, (_value, item_id) in enumerate(rows):
            tree.move(item_id, "", index)
        for other in columns:
            marker = " ↓" if directions[column] else " ↑"
            label = tree.heading(other, "text").rstrip(" ↑↓")
            tree.heading(other, text=label + (marker if other == column else ""))

    for column in columns:
        tree.heading(column, command=lambda name=column: sort_by(name))


def add_treeview_scrollbars(parent, tree):
    vertical = ttk.Scrollbar(parent, orient="vertical", command=tree.yview)
    horizontal = ttk.Scrollbar(parent, orient="horizontal", command=tree.xview)
    tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
    return vertical, horizontal


def make_toolbar_responsive(frame, min_width=None):
    state = {"ready": False, "wrapped": False, "busy": False, "layouts": []}

    def capture():
        if state["ready"]:
            return
        for child in frame.winfo_children():
            try:
                info = child.pack_info()
            except tk.TclError:
                continue
            state["layouts"].append((child, {
                "side": info.get("side", "left"), "fill": info.get("fill", "none"),
                "expand": info.get("expand", False), "padx": info.get("padx", 0),
                "pady": info.get("pady", 0), "anchor": info.get("anchor", ""),
            }))
        state["ready"] = bool(state["layouts"])
        reflow()

    def restore():
        if state["busy"] or not state["wrapped"]:
            return
        state["busy"] = True
        for child, _options in state["layouts"]:
            child.grid_forget()
        for child, options in state["layouts"]:
            child.pack(**options)
        state["wrapped"] = False
        state["busy"] = False

    def wrap():
        if state["busy"] or state["wrapped"]:
            return
        state["busy"] = True
        for child, _options in state["layouts"]:
            child.pack_forget()
        width = max(240, frame.winfo_width() - 12)
        row = column = used = 0
        for child, _options in state["layouts"]:
            requested = max(child.winfo_reqwidth(), 24)
            if column and used + requested + 4 > width:
                row += 1
                column = 0
                used = 0
            child.grid(row=row, column=column, sticky="w", padx=(0, 6), pady=2)
            used += requested + 4
            column += 1
        state["wrapped"] = True
        state["busy"] = False

    def required_width():
        return 18 + sum(child.winfo_reqwidth() + 6 for child, _options in state["layouts"])

    def reflow(_event=None):
        if not state["ready"] or state["busy"]:
            return
        threshold = max(min_width or 0, required_width())
        if frame.winfo_width() + 1 < threshold:
            wrap()
        else:
            restore()

    frame.bind("<Configure>", reflow, add="+")
    frame.after_idle(capture)
    return state


class Tooltip:
    enabled = True

    def __init__(self, widget, text, delay=450):
        self.widget = widget
        self.text = text
        self.delay = delay
        self.after_id = None
        self.window = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")
        setattr(widget, "_autocue_tooltip", self)

    def _schedule(self, _event=None):
        self._cancel()
        if self.enabled:
            self.after_id = self.widget.after(self.delay, self._show)

    def _show(self):
        if not self.enabled or self.window is not None or not self.widget.winfo_exists():
            return
        x = self.widget.winfo_rootx() + 12
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        window = tk.Toplevel(self.widget)
        window.wm_overrideredirect(True)
        window.wm_geometry(f"+{x}+{y}")
        window.attributes("-topmost", True)
        label = tk.Label(
            window, text=self.text, justify="left", wraplength=360,
            bg="#202632", fg="#F0F6FC", relief="solid", borderwidth=1,
            font=("Segoe UI", 9), padx=9, pady=6,
        )
        label.pack()
        self.window = window

    def _hide(self, _event=None):
        self._cancel()
        if self.window is not None:
            self.window.destroy()
            self.window = None

    def _cancel(self):
        if self.after_id is not None:
            try:
                self.widget.after_cancel(self.after_id)
            except tk.TclError:
                pass
            self.after_id = None


def attach_control_tooltips(container):
    if not getattr(container, "winfo_exists", None) or not container.winfo_exists():
        return
    for child in container.winfo_children():
        if not hasattr(child, "_autocue_tooltip"):
            try:
                text = str(child.cget("text")).strip()
            except (tk.TclError, AttributeError, ValueError):
                text = ""
            if isinstance(child, (ctk.CTkSwitch,)):
                tooltip_text = f"Enable or disable {text or 'this option'}."
            elif isinstance(child, (ctk.CTkCheckBox,)):
                tooltip_text = f"Enable or disable {text or 'this option'}."
            elif isinstance(child, (ctk.CTkRadioButton,)):
                tooltip_text = f"Select {text or 'this option'}."
            elif isinstance(child, (ctk.CTkButton,)):
                if text:
                    clean_text = text.replace("\n", " · ")
                    tooltip_text = f"Activate {clean_text}."
                else:
                    color = str(child.cget("fg_color"))
                    tooltip_text = f"Choose color {color}."
            else:
                tooltip_text = ""
            if tooltip_text:
                Tooltip(child, tooltip_text)
        attach_control_tooltips(child)


class AutoCueApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI DJ Auto-Cue — VirtualDJ, Serato & rekordbox")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.geometry("1920x1080")
        self.root.minsize(980, 740)
        self.root.configure(bg=THEME["window"])
        _enable_windows_dark_title_bar(self.root)
        self.root.after(120, lambda: _enable_windows_dark_title_bar(self.root))
        _set_app_icon(self.root)
        self.root.option_add("*TCombobox*Listbox.background", "#151B23")
        self.root.option_add("*TCombobox*Listbox.foreground", "#E8EDF3")
        self.root.option_add("*TCombobox*Listbox.selectBackground", "#1F6FEB")
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#FFFFFF")
        self.root.option_add("*TCombobox*Listbox.font", "Segoe UI 10")
        self.stop_event = threading.Event()
        self.cfg = load_config()
        self.tooltips_enabled_var = tk.BooleanVar(value=bool(self.cfg.get("tooltips_enabled", True)))
        Tooltip.enabled = self.tooltips_enabled_var.get()
        self.ui_scale = detect_ui_scale(root)
        self.main_geometry_after = None
        self.section_overlay = None
        self.section_overlays = []
        self.cue_editor_players_building = False
        self.overlay_tracks = []
        self.preview_engine = None
        self.preview_cue_index = None
        self.player_rekordbox_tracks = {}
        self.auto_turbo_inflight = set()
        self.training_mode_var = None
        self.training_scopes = []
        self.training_process = None
        self.stem_queue = []
        self.job_state = load_job_state()
        self.job_state.setdefault("change_history", [])
        self.job_state["change_cursor"] = max(0, min(int(self.job_state.get("change_cursor", len(self.job_state["change_history"]))), len(self.job_state["change_history"])))
        self.pending_review = {}
        self.results_lock = threading.Lock()
        self._reported_data_errors = set()
        self.vdj_health_checking = False
        self.vdj_health_after_id = None

        st = ttk.Style()
        st.theme_use("clam")
        body_bg = THEME["body"]
        panel_bg = THEME["card"]
        control_bg = THEME["control"]
        border = THEME["border"]
        text = THEME["text"]
        muted = THEME["muted"]
        accent = THEME["accent"]
        st.configure("TFrame", background=body_bg)
        st.configure("Card.TFrame", background=panel_bg)
        st.configure("TLabel", background=panel_bg, foreground=text, font=("Segoe UI", round(11 * self.ui_scale)))
        st.configure("Card.TLabel", background=panel_bg, foreground=muted)
        st.configure("H.TLabel", background=body_bg, foreground="#58A6FF", font=("Segoe UI", round(19 * self.ui_scale), "bold"))
        st.configure("Section.TLabel", background=panel_bg, foreground=text, font=("Segoe UI", round(11 * self.ui_scale), "bold"))
        st.configure("Page.TLabel", background=body_bg, foreground=text, font=("Segoe UI", round(11 * self.ui_scale), "bold"))
        st.configure("PageMuted.TLabel", background=body_bg, foreground=muted, font=("Segoe UI", round(9 * self.ui_scale)))
        st.configure("Badge.TLabel", background="#183142", foreground="#79D3F5", font=("Segoe UI", round(9 * self.ui_scale), "bold"), padding=(8, 3))
        st.configure("Muted.TLabel", background=body_bg, foreground=muted, font=("Segoe UI", round(9 * self.ui_scale)))
        st.configure("TCheckbutton", background=panel_bg, foreground=text, indicatorcolor="#223040", indicatorforeground="#FFFFFF", padding=(1, 2), font=("Segoe UI", round(11 * self.ui_scale)))
        st.map("TCheckbutton", indicatorcolor=[("selected", accent), ("active", "#315C86")], foreground=[("disabled", "#637080")])
        st.configure("TRadiobutton", background=panel_bg, foreground=text, indicatorcolor="#223040", indicatorforeground="#FFFFFF", padding=(1, 2), font=("Segoe UI", round(11 * self.ui_scale)))
        st.map("TRadiobutton", indicatorcolor=[("selected", accent), ("active", "#315C86")])
        st.configure(
            "Treeview",
            background=THEME["entry"],
            fieldbackground=THEME["entry"],
            foreground=text,
            bordercolor=border,
            lightcolor=THEME["entry"],
            darkcolor=THEME["entry"],
            rowheight=26,
            font=("Segoe UI", round(10 * self.ui_scale)),
        )
        st.map(
            "Treeview",
            background=[("selected", "#2F5F93")],
            foreground=[("selected", "#FFFFFF")],
        )
        st.configure(
            "Treeview.Heading",
            background=THEME["control"],
            foreground=text,
            bordercolor=THEME["border"],
            relief="flat",
            padding=(8, 6),
            font=("Segoe UI", round(10 * self.ui_scale), "bold"),
        )
        st.map(
            "Treeview.Heading",
            background=[("active", THEME["control_hover"]), ("pressed", THEME["card_alt"])],
            foreground=[("active", "#FFFFFF")],
        )
        st.configure("TEntry", fieldbackground=control_bg, foreground=text, borderwidth=1, relief="flat", bordercolor=border, lightcolor=control_bg, darkcolor=control_bg, insertcolor=text, padding=8)
        st.map("TEntry", fieldbackground=[("focus", THEME["control_hover"]), ("disabled", "#10161D")], foreground=[("disabled", "#637080")])
        st.configure("TCombobox", fieldbackground=control_bg, background=control_bg, foreground=text, arrowcolor="#B5C3D1", borderwidth=1, relief="flat", bordercolor=border, lightcolor=control_bg, darkcolor=control_bg, padding=7)
        st.map("TCombobox", fieldbackground=[("readonly", control_bg), ("focus", THEME["control_hover"]), ("disabled", "#10161D")], foreground=[("readonly", text), ("disabled", "#637080")], background=[("readonly", control_bg)])
        st.configure("TSpinbox", fieldbackground=control_bg, background=control_bg, foreground=text, arrowcolor="#B5C3D1", borderwidth=1, relief="flat", bordercolor=border, lightcolor=control_bg, darkcolor=control_bg, padding=6, font=("Segoe UI", round(10 * self.ui_scale)))
        st.map("TSpinbox", fieldbackground=[("focus", THEME["control_hover"]), ("disabled", "#10161D")], foreground=[("disabled", "#637080")])
        st.configure("TButton", relief="flat", background=THEME["control"], foreground=text, borderwidth=1, bordercolor=border, lightcolor=THEME["control"], darkcolor=THEME["control"], padding=(11, 6), font=("Segoe UI", round(10 * self.ui_scale), "bold"))
        st.map("TButton", background=[("active", THEME["control_hover"]), ("pressed", "#1F5FBF"), ("disabled", "#171E26")], foreground=[("disabled", "#65717E")])
        st.configure("Accent.TButton", relief="flat", background="#2786F3", foreground="#FFFFFF", borderwidth=0, bordercolor="#2786F3", lightcolor="#2786F3", darkcolor="#2786F3", padding=(15, 8), font=("Segoe UI", round(10 * self.ui_scale), "bold"))
        st.map("Accent.TButton", background=[("active", "#3B94FF"), ("pressed", "#1E66C2")])
        st.configure("Danger.TButton", relief="flat", background="#C53B55", foreground="#FFFFFF", borderwidth=0, bordercolor="#C53B55", lightcolor="#C53B55", darkcolor="#C53B55", padding=(14, 8), font=("Segoe UI", round(10 * self.ui_scale), "bold"))
        st.map("Danger.TButton", background=[("active", "#DA4B66"), ("pressed", "#9D2941"), ("disabled", "#3B2028")], foreground=[("disabled", "#8D7A80")])
        st.configure("TNotebook", background=body_bg, borderwidth=0, relief="flat", bordercolor=body_bg, lightcolor=body_bg, darkcolor=body_bg, tabmargins=(0, 0, 0, 6))
        st.configure("TNotebook.Tab", background=body_bg, foreground=muted, borderwidth=0, relief="flat", bordercolor=body_bg, lightcolor=body_bg, darkcolor=body_bg, padding=(26, 9), font=("Segoe UI", round(11 * self.ui_scale), "bold"))
        st.map("TNotebook.Tab", background=[("selected", body_bg), ("active", body_bg)], foreground=[("selected", THEME["accent"]), ("active", text)], bordercolor=[("selected", body_bg)], lightcolor=[("selected", body_bg)], darkcolor=[("selected", body_bg)])
        st.configure("TScrollbar", troughcolor=panel_bg, background="#334155", bordercolor=panel_bg, arrowcolor=muted)
        st.map("TScrollbar", background=[("active", "#475569")])
        st.configure("Card.TSeparator", background=border)
        st.configure(
            "Horizontal.TProgressbar",
            troughcolor="#1D2732",
            background=accent,
            bordercolor=body_bg,
            lightcolor="#60A5FA",
            darkcolor="#2563EB",
            thickness=7,
        )

        main = ttk.Frame(root, padding=(18, 14, 18, 14))
        main.pack(fill="both", expand=True)
        header = ttk.Frame(main)
        header.pack(fill="x", pady=(0, 0))
        self.header_divider_canvas = tk.Canvas(
            main,
            bg=body_bg,
            height=1,
            bd=0,
            highlightthickness=0,
        )
        self.header_divider_canvas.pack(fill="x")
        self.header_divider_canvas.bind(
            "<Configure>",
            lambda event: (
                self.header_divider_canvas.delete("all"),
                self.header_divider_canvas.create_line(
                    0, 0, max(1, event.width), 0,
                    fill="#40516A", width=1,
                ),
            ),
        )
        ttk.Label(header, text="AI DJ Auto-Cue Generator", style="H.TLabel").pack(side="left")
        ctk.CTkLabel(
            header,
            text=f"● {COMPUTE_LABEL}",
            corner_radius=12,
            fg_color="#163244",
            text_color="#79D3F5",
            font=("Segoe UI", round(9 * self.ui_scale), "bold"),
            padx=10,
            pady=3,
        ).pack(side="left", padx=(14, 0))
        target_pills = ttk.Frame(header, style="TFrame")
        target_pills_row = ttk.Frame(target_pills, style="TFrame")
        target_pills_row.pack(side="top", anchor="e")
        logo_path = os.path.join(
            getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__))),
            "assets",
            "powered-by-ixoye.png",
        )
        try:
            with Image.open(logo_path) as logo_image:
                logo_image = logo_image.convert("RGBA").resize(
                    (120, 68),
                    Image.Resampling.LANCZOS,
                )
                self.header_logo_ref = ImageTk.PhotoImage(logo_image)
            tk.Label(
                header,
                image=self.header_logo_ref,
                bg=body_bg,
                bd=0,
                highlightthickness=0,
            ).pack(side="right", padx=(14, 0))
        except (OSError, ValueError, tk.TclError):
            self.header_logo_ref = None
        target_pills.pack(side="right", padx=(0, 0))
        shortcut_pill = ctk.CTkLabel(
            target_pills_row,
            text="Tab shortcuts",
            corner_radius=12,
            fg_color=THEME["control"],
            text_color=THEME["text"],
            font=("Segoe UI", round(9 * self.ui_scale), "bold"),
            padx=9,
            pady=3,
        )
        shortcut_pill.pack(side="left", padx=(0, 5))
        Tooltip(
            shortcut_pill,
            "Tab shortcuts: Ctrl+1 Cue Generator · Ctrl+2 Results · Ctrl+3 Cue Editor · Ctrl+4 Stem Drop · Ctrl+5 Stem Mashup · Ctrl+6 Transition · Ctrl+7 Training · Ctrl+8 Diagnostics",
        )
        self.tooltips_switch = ctk.CTkSwitch(
            target_pills_row,
            text="Tooltips",
            variable=self.tooltips_enabled_var,
            command=self._toggle_tooltips,
            width=86,
            height=22,
            fg_color=THEME["entry"],
            progress_color=THEME["accent"],
            button_color="#D8E3EE",
            button_hover_color="#FFFFFF",
            text_color=THEME["text"],
            font=("Segoe UI", 10, "bold"),
            bg_color=THEME["body"],
        )
        self.tooltips_switch.pack(side="left", padx=(0, 5))
        Tooltip(self.tooltips_switch, "Show or hide explanatory tooltips for buttons and toggles.")
        for text_value in ("VirtualDJ", "Serato DJ Pro", "rekordbox"):
            ctk.CTkLabel(
                target_pills_row,
                text=text_value,
                corner_radius=12,
                fg_color="#1C2534",
                text_color="#9DB6D1",
                font=("Segoe UI", round(9 * self.ui_scale), "bold"),
                padx=8,
                pady=2,
            ).pack(side="left", padx=(0, 5))

        self.status_var = tk.StringVar(value="Ready")
        self.log_autoscroll_var = tk.BooleanVar(value=True)
        self.action_bar = RoundedCard(main, padding=(8, 4), height=48)
        self.log_panel = RoundedCard(main, title="Console Output", padding=(10, 5), border_width=0)
        self.notebook = ttk.Notebook(main)
        self.notebook.configure(height=555)
        self.notebook.pack(side="top", fill="x", expand=False)
        self.action_bar.pack(side="top", fill="x", pady=(0, 0))
        self.action_bar.pack_propagate(False)
        self.log_panel.pack(side="top", fill="both", expand=True, pady=(8, 0))
        self.cue_tab = ttk.Frame(self.notebook, style="Card.TFrame")
        self.overlay_tab = ttk.Frame(self.notebook, style="TFrame", padding=8)
        self.stems_tab = ttk.Frame(self.notebook, style="TFrame", padding=(0, 14))
        self.stem_mashup_tab = ttk.Frame(self.notebook, style="TFrame", padding=14)
        self.results_tab = ttk.Frame(self.notebook, style="TFrame", padding=(0, 14))
        self.diagnostics_tab = ttk.Frame(self.notebook, style="TFrame", padding=(0, 14))
        self.transition_tab = ttk.Frame(self.notebook, style="TFrame", padding=14)
        self.training_tab = ttk.Frame(self.notebook, style="TFrame", padding=(0, 14))
        self.notebook.add(self.cue_tab, text="Cue Generator")
        self.notebook.add(self.results_tab, text="Results & Review")
        self.notebook.add(self.overlay_tab, text="Cue Editor")
        self.notebook.add(self.stems_tab, text="Local Stem Drop")
        self.notebook.add(self.stem_mashup_tab, text="Stems Mashup")
        self.notebook.add(self.transition_tab, text="Transition Assistant")
        self.notebook.add(self.training_tab, text="     Training & Fine-Tune")
        self.notebook.add(self.diagnostics_tab, text="Diagnostics")
        self.active_tab_canvas = tk.Canvas(
            self.notebook,
            bg=body_bg,
            bd=0,
            highlightthickness=0,
        )
        self.tab_divider_canvas = tk.Canvas(
            self.notebook,
            bg=body_bg,
            height=1,
            bd=0,
            highlightthickness=0,
        )
        self.cue_body = ttk.Frame(self.cue_tab, style="TFrame", padding=(0, 8, 0, 6))
        self.cue_body.pack(fill="both", expand=True)
        workflow_card = RoundedCard(self.cue_body, title="Source & Inference", padding=(10, 5))
        workflow_card.pack(fill="x", pady=(0, 8))
        workflow_row = ttk.Frame(workflow_card.content, style="Card.TFrame")
        workflow_row.pack(fill="x")
        ttk.Label(workflow_row, text="Workflow preset:").pack(side="left", padx=(0, 6))
        self.workflow_preset_var = tk.StringVar(value=str(self.cfg.get("selected_workflow_preset", "Turbo Review")))
        self.workflow_preset_box = ttk.Combobox(workflow_row, textvariable=self.workflow_preset_var, state="readonly", width=24)
        self.workflow_preset_box.pack(side="left", padx=(0, 6))
        ttk.Button(workflow_row, text="Apply", command=self.apply_workflow_preset).pack(side="left", padx=(0, 4))
        ttk.Button(workflow_row, text="Save As…", command=self.save_workflow_preset).pack(side="left", padx=(0, 4))
        ttk.Button(workflow_row, text="Delete", command=self.delete_workflow_preset).pack(side="left")
        self.refresh_workflow_presets()

        preset_row = RoundedCard(self.cue_body, title="Input & Model Settings", padding=(10, 5))
        preset_row.pack(fill="x", pady=(0, 8))

        input_top_row = ttk.Frame(preset_row.content, style="Card.TFrame")
        input_top_row.pack(fill="x", pady=(4, 1))
        path_row = ttk.Frame(input_top_row, style="Card.TFrame")
        path_row.pack(side="left", fill="x", expand=True, padx=(0, 10))
        ttk.Label(path_row, text="Track / Folder").pack(side="left", padx=(0, 6))
        self.path_var = tk.StringVar()
        ttk.Entry(path_row, textvariable=self.path_var).pack(side="left", fill="x", expand=True, padx=(0, 8))
        ttk.Button(
            path_row,
            text="Folder",
            image=_ui_control_icon("folder"),
            compound="left",
            command=self.pick_folder,
        ).pack(side="left", padx=2)
        ttk.Button(
            path_row,
            text="File",
            image=_ui_control_icon("file"),
            compound="left",
            command=self.pick_file,
        ).pack(side="left")

        watch_header = ttk.Frame(workflow_card.content, style="Card.TFrame")
        watch_header.pack(fill="x", pady=(4, 0))
        self.watch_enabled_var = tk.BooleanVar(value=bool(self.cfg.get("watch_enabled", False)))
        self.watch_enabled_check = ttk.Checkbutton(watch_header, text="Watch DJ libraries", variable=self.watch_enabled_var, command=self.toggle_watch_libraries)
        self.watch_enabled_check.pack(side="left")
        Tooltip(
            self.watch_enabled_check,
            "Poll the saved DJ library folders for new or changed audio, then enqueue those files for cue processing.",
        )
        self.watch_auto_process_var = tk.BooleanVar(value=bool(self.cfg.get("watch_auto_process", True)))
        self.watch_auto_process_check = ttk.Checkbutton(watch_header, text="Auto-process queue", variable=self.watch_auto_process_var, command=self.save_watch_settings)
        self.watch_auto_process_check.pack(side="left", padx=(10, 0))
        Tooltip(
            self.watch_auto_process_check,
            "Automatically process the next queued file when the library watcher adds work; otherwise files wait in the queue.",
        )
        ttk.Label(watch_header, text="Poll:").pack(side="left", padx=(12, 4))
        self.watch_interval_var = tk.StringVar(value=str(max(3, int(self.cfg.get("watch_interval", 10)))))
        ttk.Combobox(watch_header, textvariable=self.watch_interval_var, values=["3", "5", "10", "30", "60"], state="readonly", width=4).pack(side="left")
        ttk.Label(watch_header, text="sec").pack(side="left", padx=(2, 0))
        controls_row = ttk.Frame(watch_header, style="Card.TFrame")
        controls_row.pack(side="right")
        watched_folders = self.cfg.get("watched_libraries", [])
        self.watch_library_count_var = tk.StringVar(value=f"Watched DJ libraries: {len(watched_folders) if isinstance(watched_folders, list) else 0}")
        ttk.Label(controls_row, textvariable=self.watch_library_count_var, style="Card.TLabel").pack(side="left", padx=(0, 10))
        ttk.Button(controls_row, text="Remove", command=self.remove_watched_library).pack(side="left", padx=(0, 6))
        ttk.Button(controls_row, text="Add Folder", command=self.add_watched_library).pack(side="left", padx=(0, 6))
        self.watch_queue = []
        self.watch_queue_keys = set()
        self.watch_processing_path = None
        self.watch_stop_event = threading.Event()
        self.watch_thread = None
        self.watch_queue_var = tk.StringVar(value="Watch queue: 0")
        ttk.Label(controls_row, textvariable=self.watch_queue_var, style="Badge.TLabel").pack(side="left", padx=(0, 6))
        ttk.Button(controls_row, text="Process Queue", command=self.process_next_watched).pack(side="left", padx=(0, 6))
        ttk.Button(controls_row, text="Clear Queue", command=self.clear_watch_queue).pack(side="left")
        self.watch_body = ttk.Frame(workflow_card.content, style="Card.TFrame")
        self.watch_body.pack(fill="x", pady=(4, 0))
        self.watch_listbox = tk.Listbox(self.watch_body, height=1, bg="#1E2838", fg="#C9D1D9", selectmode="browse", relief="flat", highlightthickness=0, borderwidth=0)
        self.watch_listbox.pack(side="left", fill="x", expand=True)
        self.refresh_watched_library_list()

        hf = preset_row
        hf_row_1 = ttk.Frame(input_top_row, style="Card.TFrame")
        hf_row_1.pack(side="left")
        ttk.Label(hf_row_1, text="Hugging Face Token (optional)").pack(side="left", padx=(0, 6))
        self.hf_var = tk.StringVar(value=self.cfg.get("hf_token", ""))
        ttk.Entry(hf_row_1, textvariable=self.hf_var, show="*").pack(side="left", fill="x", expand=True, padx=(0, 8))
        ttk.Button(hf_row_1, text="Save Token", command=self.on_save_token).pack(side="left", padx=(0, 4))
        ttk.Button(hf_row_1, text="Customize Cues", command=self.open_cue_editor).pack(side="left")
        hf_row_2 = ttk.Frame(hf.content, style="Card.TFrame")
        hf_row_2.pack(fill="x", pady=(4, 0))
        ttk.Label(hf_row_2, text="Confidence").pack(side="left", padx=(0, 4))
        self.conf_var = tk.StringVar(value=self.cfg.get("confidence", "turbo"))
        self.cue_template_var = tk.StringVar(value=str(self.cfg.get("cue_template", "Open Format")))
        conf_cb = ttk.Combobox(hf_row_2, textvariable=self.conf_var, values=["strict", "balanced", "fast", "turbo"], state="readonly", width=9)
        conf_cb.pack(side="left", padx=(0, 8))
        ttk.Label(hf_row_2, text="Max Min (0=off)").pack(side="left", padx=(0, 6))
        self.max_min_var = tk.StringVar(value=str(self.cfg.get("max_minutes", 10)))
        RoundedSpinbox(hf_row_2, from_=0, to=1440, increment=1, textvariable=self.max_min_var, width=5).pack(side="left", padx=(0, 8))

        ttk.Label(hf_row_2, text=f"Batch (rec {RECOMMENDED_BATCH})").pack(side="left", padx=(0, 6))
        self.batch_var = tk.StringVar(value=str(self.cfg.get("batch_size", RECOMMENDED_BATCH)))
        RoundedSpinbox(hf_row_2, from_=1, to=64, increment=1, textvariable=self.batch_var, width=4).pack(side="left", padx=(0, 8))

        workers_rec = 1 if ACCELERATED_BACKEND else RECOMMENDED_WORKERS
        ttk.Label(hf_row_2, text=f"Workers (rec {workers_rec})").pack(side="left", padx=(0, 6))
        initial_workers = 1 if ACCELERATED_BACKEND else self.cfg.get("num_workers", RECOMMENDED_WORKERS)
        self.workers_var = tk.StringVar(value=str(initial_workers))
        self.workers_entry = RoundedSpinbox(
            hf_row_2, from_=1, to=32, increment=1, textvariable=self.workers_var,
            state="disabled" if ACCELERATED_BACKEND else "normal", width=4,
        )
        self.workers_entry.pack(side="left")

        self.overlay_var = tk.BooleanVar(value=True)
        self.overlay_auto_turbo_var = tk.BooleanVar(value=bool(self.cfg.get("vdj_auto_turbo", False)))
        self.overlay_topmost_var = tk.BooleanVar(value=bool(self.cfg.get("vdj_topmost", True)))
        self.overlay_snap_cues_var = tk.BooleanVar(value=bool(self.cfg.get("vdj_snap_cue_edits", False)))
        self.overlay_beat_marks_var = tk.BooleanVar(value=bool(self.cfg.get("vdj_beat_marks", True)))
        self.ovr_var = tk.BooleanVar(value=False)

        mf = RoundedCard(self.cue_body, title="Cue & Section Preview", padding=(10, 8))
        mf.pack(fill="both", expand=True, pady=(0, 8))
        color_row = ttk.Frame(mf.content, style="Card.TFrame")
        color_row.pack(fill="x")
        ttk.Label(color_row, text="Cue Colors").pack(side="left", padx=(0, 6))
        self.color_mode_var = tk.StringVar(value=self.cfg.get("color_mode", "section"))
        ttk.Radiobutton(
            color_row, text="By section (same label = same color)", variable=self.color_mode_var,
            value="section", command=self.refresh_preview_bar
        ).pack(side="left", padx=(0, 10))
        ttk.Radiobutton(
            color_row, text="By pad slot (each cue differs)", variable=self.color_mode_var,
            value="slot", command=self.refresh_preview_bar
        ).pack(side="left")
        preview_transport = ttk.Frame(color_row, style="Card.TFrame")
        preview_transport.pack(side="right")
        RoundedButton(
            preview_transport, text="◀ Prev Cue", width=8, height=28,
            font=("Segoe UI", 9, "bold"),
            command=lambda: self.control_preview_playback("prev"),
        ).pack(side="left", padx=(0, 4))
        RoundedButton(
            preview_transport, text="▶ Play / ⏸ Pause", width=13, height=28,
            font=("Segoe UI", 9, "bold"),
            command=lambda: self.control_preview_playback("play_pause"),
            style="Accent.TButton",
        ).pack(side="left", padx=(0, 4))
        RoundedButton(
            preview_transport, text="■ Stop", width=6, height=28,
            font=("Segoe UI", 9, "bold"),
            command=lambda: self.control_preview_playback("stop"),
        ).pack(side="left", padx=(0, 4))
        RoundedButton(
            preview_transport, text="Next Cue ▶", width=8, height=28,
            font=("Segoe UI", 9, "bold"),
            command=lambda: self.control_preview_playback("next"),
        ).pack(side="left")

        cue_library_row = ttk.Frame(mf.content, style="Card.TFrame")
        cue_library_row.pack(fill="x", pady=(6, 0))
        ttk.Label(cue_library_row, text="Cue Library", style="Card.TLabel").pack(side="left", padx=(0, 8))
        self.cue_library_swatches_row = cue_library_row
        self.cue_library_swatches = {}
        self.refresh_cue_library_swatches()

        self.preview_frame = ttk.Frame(mf.content, style="Card.TFrame")
        self.preview_frame.pack(fill="both", expand=True, pady=(8, 0))
        self.preview_waveform = CueWaveformPreview(
            self.preview_frame, height=46, bg=THEME["card"],
            position_provider=self._preview_overlay_position,
        )
        self.preview_waveform.pack(fill="both", expand=True, pady=(0, 8))
        self.preview_bar = CuePreviewBar(
            self.preview_frame, on_click=self.preview_cue_clicked,
            click_with_index=True,
            height=72, bg=THEME["card"],
        )
        self.preview_bar.pack(fill="x", expand=True)
        self.overlay_preview_bar = None
        self.preview_track = None
        self.refresh_preview_bar()

        overlay_panel = RoundedCard(self.overlay_tab, title="Cue Editor & Standalone Player Settings")
        overlay_panel.pack(fill="x", pady=(0, 8))
        self.cue_editor_settings_card = overlay_panel
        overlay_row = ttk.Frame(overlay_panel.content, style="Card.TFrame")
        overlay_row.pack(fill="x", pady=(0, 2))
        ttk.Checkbutton(
            overlay_row, text="Auto Turbo on uncued load",
            variable=self.overlay_auto_turbo_var, command=self.save_overlay_display_settings,
        ).pack(side="left", padx=(12, 0))
        self.cue_editor_players_unlocked_var = tk.BooleanVar(
            value=bool(self.cfg.get("cue_editor_players_unlocked", False))
        )
        ttk.Checkbutton(
            overlay_row,
            text="Pop Out Players",
            variable=self.cue_editor_players_unlocked_var,
            command=self.toggle_cue_editor_player_lock,
        ).pack(side="left", padx=(12, 0))
        ttk.Checkbutton(
            overlay_row, text="Cue Editor always on top", variable=self.overlay_topmost_var,
            command=self.save_overlay_display_settings,
        ).pack(side="left", padx=(12, 0))
        ttk.Checkbutton(
            overlay_row, text="Overwrite existing cues / stems",
            variable=self.ovr_var,
        ).pack(side="left", padx=(12, 0))
        self.vdj_connection_var = tk.StringVar(value="VirtualDJ safety: checking…")
        ttk.Button(overlay_row, text="Test", command=self.refresh_vdj_connection_status).pack(side="right", padx=(0, 8))
        self.vdj_connection_label = ttk.Label(overlay_row, textvariable=self.vdj_connection_var, style="Badge.TLabel")
        self.vdj_connection_label.pack(side="right", padx=(0, 8))
        Tooltip(
            self.vdj_connection_label,
            "Connected live mode writes cues through VDJScript and blocks direct database.xml writes. Offline mode permits atomic database exports when VirtualDJ is closed. Review mode can stage results while VirtualDJ is open.",
        )
        os1 = ttk.Frame(overlay_panel.content, style="Card.TFrame")
        os1.pack(fill="x", pady=1)
        self.vdj_overlay_sync_var = tk.BooleanVar(value=bool(self.cfg.get("vdj_sync_overlay", False)))
        ttk.Label(os1, text="Deck Controls", style="Section.TLabel").pack(side="left", padx=(0, 12))
        ttk.Checkbutton(os1, text="Sync VirtualDJ decks", variable=self.vdj_overlay_sync_var, command=lambda: self.save_overlay_connection_settings()).pack(side="left")
        ttk.Label(os1, text="Decks:").pack(side="left", padx=(10, 4))
        self.overlay_decks_var = tk.StringVar(value=str(max(1, min(4, int(self.cfg.get("vdj_deck_count", 2))))))
        overlay_decks = ttk.Combobox(os1, textvariable=self.overlay_decks_var, values=["1", "2", "3", "4"], state="readonly", width=3)
        overlay_decks.pack(side="left")
        overlay_decks.bind("<<ComboboxSelected>>", lambda _e: self.save_overlay_connection_settings())
        ttk.Label(os1, text="Layout:").pack(side="left", padx=(10, 4))
        self.overlay_layout_var = tk.StringVar(value=self.cfg.get("vdj_layout", "Stacked"))
        overlay_layout = ttk.Combobox(os1, textvariable=self.overlay_layout_var, values=["Stacked", "Side by side"], state="readonly", width=11)
        overlay_layout.pack(side="left")
        overlay_layout.bind("<<ComboboxSelected>>", lambda _e: self.save_overlay_connection_settings())
        ttk.Label(os1, text="Port:").pack(side="left", padx=(10, 4))
        self.overlay_port_var = tk.StringVar(value=str(self.cfg.get("vdj_port", 80)))
        ttk.Entry(os1, textvariable=self.overlay_port_var, width=5).pack(side="left")
        ttk.Label(os1, text="Bearer:").pack(side="left", padx=(10, 4))
        self.overlay_bearer_var = tk.StringVar(value=str(self.cfg.get("vdj_bearer", "")))
        ttk.Entry(os1, textvariable=self.overlay_bearer_var, show="*", width=13).pack(side="left")
        ttk.Button(os1, text="Apply", command=self.save_overlay_connection_settings).pack(side="left", padx=(6, 0))

        os2 = ttk.Frame(overlay_panel.content, style="Card.TFrame")
        os2.pack(fill="x", pady=(8, 2))
        ttk.Label(os2, text="Zoom deck:").pack(side="left", padx=(0, 4))
        self.overlay_zoom_deck_var = tk.StringVar(value="1")
        self.overlay_zoom_deck_box = ttk.Combobox(
            os2,
            textvariable=self.overlay_zoom_deck_var,
            values=[str(i) for i in range(1, int(self.overlay_decks_var.get()) + 1)],
            state="readonly",
            width=3,
        )
        self.overlay_zoom_deck_box.pack(side="left")
        self.overlay_zoom_deck_box.bind("<<ComboboxSelected>>", lambda _e: self.load_overlay_zoom())
        self.overlay_zoom_deck_box.configure(postcommand=self.refresh_overlay_zoom_decks)
        levels = self.cfg.get("vdj_zoom_levels", {})
        if not isinstance(levels, dict):
            levels = {}
        self.overlay_zoom_var = tk.DoubleVar(
            value=max(1.0, min(8.0, float(levels.get("1", 1.0))))
        )
        SegmentedVolumeSlider(
            os2,
            variable=self.overlay_zoom_var,
            command=self.save_overlay_zoom,
            width=104,
            height=18,
            from_=1.0,
            to=8.0,
        ).pack(side="left", padx=(8, 2))
        self.overlay_zoom_text_var = tk.StringVar(
            value=f"{self.overlay_zoom_var.get():.2f}"
        )
        zoom_entry = ttk.Entry(
            os2, textvariable=self.overlay_zoom_text_var, width=5
        )
        zoom_entry.pack(side="left")
        zoom_entry.bind("<Return>", self.commit_overlay_zoom_text)
        zoom_entry.bind("<FocusOut>", self.commit_overlay_zoom_text)
        ttk.Label(os2, text="x").pack(side="left", padx=(2, 10))
        ttk.Label(os2, text="Opacity:").pack(side="left")
        opacity_levels = self.cfg.get("vdj_opacity_levels", {})
        if not isinstance(opacity_levels, dict):
            opacity_levels = {}
        self.overlay_opacity_var = tk.DoubleVar(value=max(55.0, min(100.0, float(opacity_levels.get("1", self.cfg.get("vdj_opacity", 100.0))))))
        self.overlay_opacity_slider = SegmentedVolumeSlider(
            os2,
            variable=self.overlay_opacity_var,
            command=self.save_overlay_opacity,
            width=104,
            height=18,
            from_=55,
            to=100,
        )
        self.overlay_opacity_slider.pack(side="left", padx=(4, 2))
        self.overlay_opacity_label_var = tk.StringVar(value=f"{int(self.overlay_opacity_var.get())}%")
        self.overlay_opacity_label = PillReadout(
            os2,
            textvariable=self.overlay_opacity_label_var,
            width=56,
            height=25,
            fill=THEME["control"],
            text_color="#FFFFFF",
            font=("Segoe UI", 10, "bold"),
        )
        self.overlay_opacity_label.pack(side="left")
        ttk.Label(os2, text="FPS:").pack(side="left", padx=(12, 4))
        self.overlay_fps_var = tk.StringVar(value=str(self.cfg.get("vdj_fps", 60)))
        overlay_fps = ttk.Combobox(os2, textvariable=self.overlay_fps_var, values=["30", "60"], state="readonly", width=4)
        overlay_fps.pack(side="left")
        overlay_fps.bind("<<ComboboxSelected>>", lambda _e: self.save_overlay_display_settings())
        ttk.Label(os2, text="Active poll:").pack(side="left", padx=(10, 4))
        self.overlay_poll_hz_var = tk.StringVar(value=str(max(30, min(60, int(self.cfg.get("vdj_poll_hz", 60))))))
        overlay_poll = ttk.Combobox(os2, textvariable=self.overlay_poll_hz_var, values=["30", "45", "60"], state="readonly", width=4)
        overlay_poll.pack(side="left")
        overlay_poll.bind("<<ComboboxSelected>>", lambda _e: self.save_overlay_display_settings())
        ttk.Label(os2, text="Waveform:").pack(side="left", padx=(10, 4))
        self.overlay_waveform_style_var = tk.StringVar(value=self.cfg.get("vdj_waveform_style", "Centered"))
        overlay_waveform_style = ttk.Combobox(os2, textvariable=self.overlay_waveform_style_var, values=["Centered", "Flat bottom", "Modern", "Beats"], state="readonly", width=10)
        overlay_waveform_style.pack(side="left")
        overlay_waveform_style.bind("<<ComboboxSelected>>", lambda _e: self.save_overlay_display_settings())
        ttk.Label(os2, text="Readability:").pack(side="left", padx=(10, 4))
        self.overlay_readability_var = tk.StringVar(value=self.cfg.get("vdj_readability_mode", "Standard"))
        overlay_readability = ttk.Combobox(os2, textvariable=self.overlay_readability_var, values=["Standard", "High Readability", "DJ Booth"], state="readonly", width=15)
        overlay_readability.pack(side="left")
        overlay_readability.bind("<<ComboboxSelected>>", lambda _e: self.save_overlay_display_settings())
        ttk.Label(os2, text="Beat width:").pack(side="left", padx=(10, 4))
        self.overlay_beat_weight_var = tk.StringVar(value=str(max(1, min(3, int(self.cfg.get("vdj_beat_line_weight", 1))))))
        overlay_beat_weight = ttk.Combobox(os2, textvariable=self.overlay_beat_weight_var, values=["1", "2", "3"], state="readonly", width=3)
        overlay_beat_weight.pack(side="left")
        overlay_beat_weight.bind("<<ComboboxSelected>>", lambda _e: self.save_overlay_display_settings())
        os3 = ttk.Frame(overlay_panel.content, style="Card.TFrame")
        os3.pack(fill="x", pady=(2, 2))
        ttk.Label(os3, text="Visual scale:").pack(side="left")
        scale_levels = self.cfg.get("vdj_scale_levels", {})
        if not isinstance(scale_levels, dict):
            scale_levels = {}
        self.overlay_scale_var = tk.DoubleVar(value=max(0.6, min(1.4, float(scale_levels.get("1", 1.0)))))
        SegmentedVolumeSlider(
            os3,
            variable=self.overlay_scale_var,
            command=self.save_overlay_scale,
            width=104,
            height=18,
            from_=0.6,
            to=1.4,
        ).pack(side="left", padx=(5, 2))
        self.overlay_scale_text_var = tk.StringVar(value=f"{self.overlay_scale_var.get():.2f}")
        scale_entry = ttk.Entry(os3, textvariable=self.overlay_scale_text_var, width=4)
        scale_entry.pack(side="left")
        scale_entry.bind("<Return>", self.commit_overlay_scale_text)
        scale_entry.bind("<FocusOut>", self.commit_overlay_scale_text)
        ttk.Label(os3, text="x").pack(side="left", padx=(2, 8))
        self.overlay_link_deck_scales_var = tk.BooleanVar(value=bool(self.cfg.get("vdj_link_deck_scales", False)))
        ttk.Checkbutton(
            os3, text="Link zoom, scale & opacity",
            variable=self.overlay_link_deck_scales_var,
            command=self.toggle_linked_deck_scales,
        ).pack(side="left", padx=(0, 10))
        ttk.Label(os3, text="Cue Editor track:").pack(side="left", padx=(0, 6))
        self.overlay_track_var = tk.StringVar()
        self.overlay_track_combo = ttk.Combobox(os3, textvariable=self.overlay_track_var, state="readonly")
        self.overlay_track_combo.pack(side="left", fill="x", expand=True)
        self.overlay_track_combo.bind("<<ComboboxSelected>>", self.select_overlay_track)

        player_row = ttk.Frame(overlay_panel.content, style="Card.TFrame")
        player_row.pack(fill="x", pady=(0, 2))
        player_controls = ttk.Frame(player_row, style="Card.TFrame")
        player_controls.pack(side="left", fill="x")
        self.cfg["vdj_player_mode"] = False
        self.overlay_player_mode_var = tk.BooleanVar(value=False)
        self.standalone_popout_check = ttk.Checkbutton(
            player_controls, text="Pop Out Standalone Player",
            variable=self.overlay_player_mode_var, command=self.toggle_standalone_player_popout,
        )
        self.standalone_popout_check.pack(side="left", padx=(0, 8))
        ttk.Button(player_controls, text="Open Cue Player", command=self.open_selected_cue_player, style="Accent.TButton").pack(side="left")
        ttk.Button(
            player_controls,
            text="File",
            image=_ui_control_icon("file"),
            compound="left",
            command=self.pick_file,
        ).pack(side="left", padx=(8, 0))
        ttk.Checkbutton(
            player_controls,
            text="Snap cue edits to beat grid",
            variable=self.overlay_snap_cues_var,
            command=self.save_overlay_display_settings,
        ).pack(side="left", padx=(12, 0))
        ttk.Checkbutton(
            player_controls,
            text="Beat marks",
            variable=self.overlay_beat_marks_var,
            command=self.save_overlay_display_settings,
        ).pack(side="left", padx=(12, 0))
        self.master_muted = bool(self.cfg.get("vdj_player_muted", False))
        configured_audio_device = str(self.cfg.get("vdj_audio_device", ""))
        configured_audio_label = _audio_output_label() if not configured_audio_device else configured_audio_device
        self.audio_output_device_var = tk.StringVar(value=configured_audio_label)
        self.audio_output_device_map = {configured_audio_label: configured_audio_device}
        self.audio_output_combo = ttk.Combobox(
            player_controls,
            textvariable=self.audio_output_device_var,
            values=[configured_audio_label],
            state="readonly",
            width=24,
            postcommand=self.refresh_audio_output_devices,
        )
        self.audio_output_combo.pack(side="left", padx=(12, 0))
        self.audio_output_combo.bind("<<ComboboxSelected>>", self.select_audio_output_device)
        Tooltip(self.audio_output_combo, "Select the mpv audio output device used by Cue Player and Dual Deck.")
        self.master_mute_btn = RoundedButton(
            player_controls,
            text="",
            image=_ui_control_icon("speaker_muted" if self.master_muted else "speaker"),
            command=self.toggle_master_mute,
            width=1,
            height=28,
        )
        self.master_mute_btn.pack(side="left", padx=(6, 0))
        Tooltip(self.master_mute_btn, "Mute or unmute Cue Player audio.")
        volume_label = ttk.Label(player_controls, text="Volume:")
        volume_label.pack(side="left", padx=(6, 4))
        self.player_volume_var = tk.DoubleVar(value=max(0.0, min(1.0, float(self.cfg.get("vdj_player_volume", 0.85)))))
        self.player_volume_label_var = tk.StringVar(value=f"{int(round(self.player_volume_var.get() * 100))}%")
        self.player_volume_label = PillReadout(
            player_controls,
            textvariable=self.player_volume_label_var,
            width=56,
            height=25,
            fill=THEME["control"],
            text_color="#FFFFFF",
            font=("Segoe UI", 10, "bold"),
        )
        self.master_volume_slider = SegmentedVolumeSlider(
            player_controls,
            variable=self.player_volume_var,
            command=self.save_player_volume,
            width=104,
            height=18,
            from_=0.0,
            to=1.0,
        )
        self.master_volume_slider.pack(side="left", padx=(0, 3))
        self.player_volume_label.pack(side="left")

        self.cue_editor_player_workspace = ttk.Frame(self.overlay_tab, style="TFrame")
        self.cue_editor_player_workspace.pack(fill="both", expand=True, pady=(0, 0))
        self.cue_editor_player_workspace.rowconfigure(0, weight=1)
        self.cue_editor_player_workspace.rowconfigure(2, weight=1)
        self.cue_editor_player_workspace.columnconfigure(0, weight=1)

        self.standalone_player_card = RoundedCard(
            self.cue_editor_player_workspace,
            title="Standalone Cue Player",
            padding=(8, 6),
            border_color="#315F96",
        )
        self.standalone_player_container = tk.Frame(
            self.standalone_player_card.content,
            bg=THEME["body"],
            height=220,
            container=True,
        )
        self.standalone_player_container.pack(fill="both", expand=True)
        self.standalone_player_card.grid(row=0, column=0, sticky="nsew")

        self.cue_editor_player_sash = tk.Frame(
            self.cue_editor_player_workspace,
            bg=THEME["body"],
            height=8,
            cursor="sb_v_double_arrow",
        )
        self.cue_editor_player_sash.grid(row=1, column=0, sticky="ew")
        self.cue_editor_player_sash.bind(
            "<ButtonPress-1>", self._start_cue_editor_player_resize
        )
        self.cue_editor_player_sash.bind(
            "<B1-Motion>", self._resize_cue_editor_players
        )

        self.live_player_card = RoundedCard(
            self.cue_editor_player_workspace,
            title="VirtualDJ Live Cue Player",
            padding=(8, 6),
            border_color="#315F96",
        )
        self.live_player_container = tk.Frame(
            self.live_player_card.content,
            bg=THEME["body"],
            height=220,
            container=True,
        )
        self.live_player_container.pack(fill="both", expand=True)
        self.live_player_card.grid(row=2, column=0, sticky="nsew")

        self.training_tab.columnconfigure(0, weight=1)
        self.training_mode_var = tk.BooleanVar(value=False)
        training_mode_card = RoundedCard(
            self.training_tab,
            title=None,
            padding=(8, 5),
        )
        training_mode_card.grid(row=0, column=0, sticky="ew", pady=(2, 8))
        ttk.Checkbutton(
            training_mode_card.content,
            text="Training mode — use only selected corrected VirtualDJ tracks",
            variable=self.training_mode_var,
            command=self.toggle_training_mode,
        ).pack(anchor="w")
        training_pick = RoundedCard(self.training_tab)
        training_pick.grid(row=1, column=0, sticky="ew", pady=(8, 8))
        ttk.Button(training_pick.content, text="Training Folder", command=self.pick_training_folder).pack(side="left")
        ttk.Button(training_pick.content, text="Training Files", command=self.pick_training_files).pack(side="left", padx=(6, 0))
        ttk.Button(training_pick.content, text="Clear", command=self.clear_training_scope).pack(side="left", padx=(6, 0))
        ttk.Label(training_pick.content, text="Training genre:").pack(side="left", padx=(10, 4))
        self.training_genre_var = tk.StringVar(value="Auto-detect")
        self.training_genre_box = ttk.Combobox(
            training_pick.content, textvariable=self.training_genre_var,
            values=["Auto-detect"] + GENRE_FAMILIES[1:], state="disabled", width=22,
        )
        self.training_genre_box.pack(side="left")
        self.training_scope_var = tk.StringVar(value="No training scope selected")
        ttk.Label(training_pick.content, textvariable=self.training_scope_var).pack(side="left", padx=(10, 0))

        self.vdj_var = tk.BooleanVar(value=True)
        self.ser_var = tk.BooleanVar(value=True)
        self.rbx_var = tk.BooleanVar(value=False)
        self.stems_var = tk.BooleanVar(value=bool(self.cfg.get("export_stems", False)))
        self.mp3_stems_var = tk.BooleanVar(value=bool(self.cfg.get("export_mp3_stems", False)))
        export_card = RoundedCard(self.cue_body, title="Export & Stems")
        export_card.pack(fill="x", pady=(0, 0))
        export_row = ttk.Frame(export_card.content, style="Card.TFrame")
        export_row.pack(fill="x")
        ttk.Checkbutton(export_row, text="VirtualDJ database.xml", variable=self.vdj_var).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(export_row, text="Serato DJ Pro embedded tags", variable=self.ser_var).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(export_row, text="rekordbox XML", variable=self.rbx_var).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(export_row, text="VirtualDJ 5-Stem files (.vdjstems)", variable=self.stems_var).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(export_row, text="4-Stem 320 kbps MP3s", variable=self.mp3_stems_var).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(export_row, text="Overwrite existing cues / stems", variable=self.ovr_var).pack(side="left", padx=(0, 12))
        self.review_before_write_var = tk.BooleanVar(value=bool(self.cfg.get("review_before_write", False)))
        self.review_mode_check = ttk.Checkbutton(
            export_row, text="Review generated cues before writing",
            variable=self.review_before_write_var,
        )
        self.review_mode_check.pack(side="right")
        Tooltip(
            self.review_mode_check,
            "Stages generated cues in Results & Review before writing VirtualDJ, Serato, or rekordbox outputs. Stems still export during processing.",
        )

        ttk.Label(self.results_tab, text="Analysis Results & Approval Queue", style="Page.TLabel").pack(anchor="w", pady=(0, 4))
        self.result_summary_var = tk.StringVar(value="0 tracks")
        results_controls_card = RoundedCard(self.results_tab, padding=(10, 6))
        results_controls_card.pack(fill="x", pady=(0, 8))
        summary_row = ttk.Frame(results_controls_card.content, style="Card.TFrame")
        summary_row.pack(fill="x", pady=(0, 6))
        ttk.Label(summary_row, textvariable=self.result_summary_var, style="Badge.TLabel").pack(side="left")
        self.result_filter_var = tk.StringVar(value="All results")
        filter_box = ttk.Combobox(summary_row, textvariable=self.result_filter_var, values=["All results", "Pending", "Applied", "Failed / Errors", "Skipped"], state="readonly", width=16)
        filter_box.pack(side="right")
        filter_box.bind("<<ComboboxSelected>>", lambda _event: self.refresh_results_view())
        self.result_search_var = tk.StringVar()
        self.result_search_entry = ttk.Entry(summary_row, textvariable=self.result_search_var, width=26)
        self.result_search_entry.pack(side="right", padx=(0, 8))
        self.result_search_entry.bind("<KeyRelease>", lambda _event: self.refresh_results_view())
        ttk.Label(summary_row, text="Search:", style="Card.TLabel").pack(side="right", padx=(0, 5))
        results_toolbar = ttk.Frame(results_controls_card.content, style="Card.TFrame")
        results_toolbar.pack(fill="x")
        ttk.Button(results_toolbar, text="Approve Selected", command=self.approve_selected_results).pack(side="left")
        ttk.Button(results_toolbar, text="Approve All", command=self.approve_all_results, style="Accent.TButton").pack(side="left", padx=(6, 0))
        ttk.Button(results_toolbar, text="Skip Selected", command=self.skip_selected_results).pack(side="left", padx=(6, 0))
        ttk.Button(results_toolbar, text="Retry Failed", command=self.retry_failed_results).pack(side="left", padx=(6, 0))
        ttk.Button(results_toolbar, text="Resume Job", command=self.resume_last_job).pack(side="left", padx=(6, 0))
        ttk.Button(results_toolbar, text="Clear Results", command=self.clear_result_history).pack(side="left", padx=(6, 0))
        ttk.Button(results_toolbar, text="Open in Overlay", command=self.open_result_in_overlay).pack(side="left", padx=(6, 0))
        ttk.Button(results_toolbar, text="Backups", command=self.show_backup_history).pack(side="right", padx=(6, 0))
        self.redo_btn = ttk.Button(results_toolbar, text="Redo", command=self.redo_last_write)
        self.redo_btn.pack(side="right")
        self.undo_btn = ttk.Button(results_toolbar, text="Undo", command=self.undo_last_write)
        self.undo_btn.pack(side="right")
        columns = ("track", "status", "duration", "cues", "profile", "confidence", "health", "elapsed", "outputs")
        results_table_card = RoundedCard(self.results_tab, padding=(6, 6))
        results_table_card.pack(fill="both", expand=True)
        results_table = ttk.Frame(results_table_card.content, style="Card.TFrame")
        results_table.pack(fill="both", expand=True)
        results_table.rowconfigure(0, weight=1)
        results_table.columnconfigure(0, weight=1)
        self.results_tree = ttk.Treeview(results_table, columns=columns, show="headings", selectmode="extended", height=11)
        for column, heading, width in (
            ("track", "Track", 235), ("status", "Status", 90), ("duration", "Duration", 65), ("cues", "Cues", 45),
            ("profile", "Profile", 70), ("confidence", "Confidence", 95), ("health", "Health", 75), ("elapsed", "Time", 60), ("outputs", "Outputs", 190),
        ):
            self.results_tree.heading(column, text=heading)
            self.results_tree.column(column, width=width, anchor="w", stretch=column == "track")
        self.results_tree.grid(row=0, column=0, sticky="nsew")
        results_v, results_h = add_treeview_scrollbars(results_table, self.results_tree)
        results_v.grid(row=0, column=1, sticky="ns")
        results_h.grid(row=1, column=0, sticky="ew")
        make_treeview_sortable(self.results_tree, columns, numeric_columns={"duration", "cues", "confidence", "elapsed"})
        self.results_tree.tag_configure("row-applied", background="#13301D", foreground="#D2F4D8")
        self.results_tree.tag_configure("row-pending", background="#382B0A", foreground="#FDE68A")
        self.results_tree.tag_configure("row-error", background="#3B1117", foreground="#FECACA")
        self.results_tree.tag_configure("row-skipped", background="#22262D", foreground="#A7ADB7")
        self.results_tree.bind("<Double-1>", self.open_result_in_overlay)
        self.results_tree.bind("<<TreeviewSelect>>", self.show_result_details)
        detail_panel = RoundedCard(self.results_tab, padding=(10, 7))
        detail_panel.pack(fill="x", pady=(8, 0))
        detail_top = ttk.Frame(detail_panel.content, style="Card.TFrame")
        detail_top.pack(fill="x")
        self.result_detail_var = tk.StringVar(value="Select a track to see cue and output details.")
        ttk.Label(detail_top, textvariable=self.result_detail_var, style="Section.TLabel").pack(side="left", fill="x", expand=True)
        ttk.Button(detail_top, text="Open Folder", command=self.open_result_folder).pack(side="right", padx=(6, 0))
        ttk.Button(detail_top, text="Copy Errors", command=self.copy_result_errors).pack(side="right")
        self.result_detail_text = tk.Text(
            detail_panel.content, height=4, bg="#0D1117", fg="#A5D6FF", bd=0, relief="flat",
            font=("Cascadia Mono", 8), padx=8, pady=6, wrap="word",
        )
        self.result_detail_text.pack(fill="x", pady=(6, 0))
        self.result_detail_text.config(state="disabled")
        result_hint = ttk.Frame(detail_panel.content, style="Card.TFrame")
        result_hint.pack(fill="x", pady=(6, 0))
        result_help_label = ttk.Label(
            result_hint,
            text="Pending cues are not written until approved. Double-click to inspect; amber cues are below 65% confidence. ‘est.’ is a spectral estimate, and — means the model did not expose probabilities.",
            style="Card.TLabel",
        )
        result_help_label.pack(anchor="w")
        Tooltip(
            result_help_label,
            "Confidence is genuine TurboCueNet probability or a labeled spectral estimate. Amber means below 65%; manual cues are treated as verified. Health separately checks spacing, slots, labels, grid, and missing sections.",
        )

        ttk.Label(self.diagnostics_tab, text="System Diagnostics", style="Page.TLabel").pack(anchor="w", pady=(0, 4))
        diagnostics_controls_card = RoundedCard(self.diagnostics_tab, padding=(10, 6))
        diagnostics_controls_card.pack(fill="x", pady=(0, 8))
        diagnostics_toolbar = ttk.Frame(diagnostics_controls_card.content, style="Card.TFrame")
        diagnostics_toolbar.pack(fill="x")
        self.diagnostics_run_btn = ttk.Button(diagnostics_toolbar, text="Run Diagnostics", command=self.run_diagnostics, style="Accent.TButton")
        self.diagnostics_run_btn.pack(side="left")
        ttk.Button(diagnostics_toolbar, text="Copy Report", command=self.copy_diagnostic_report).pack(side="left", padx=(6, 0))
        ttk.Button(diagnostics_toolbar, text="Export Report…", command=self.export_diagnostic_report).pack(side="left", padx=(6, 0))
        ttk.Button(diagnostics_toolbar, text="Clear Caches", command=self.clear_caches).pack(side="left", padx=(12, 0))
        self.diagnostics_status_var = tk.StringVar(value="Diagnostics have not run")
        ttk.Label(diagnostics_toolbar, textvariable=self.diagnostics_status_var, style="Badge.TLabel").pack(side="right")
        diagnostics_columns = ("check", "status", "details")
        diagnostics_report_card = RoundedCard(self.diagnostics_tab, padding=(6, 6))
        diagnostics_report_card.pack(fill="both", expand=True)
        diagnostics_table = ttk.Frame(diagnostics_report_card.content, style="Card.TFrame")
        diagnostics_table.pack(fill="both", expand=True)
        diagnostics_table.rowconfigure(0, weight=1)
        diagnostics_table.columnconfigure(0, weight=1)
        self.diagnostics_tree = ttk.Treeview(diagnostics_table, columns=diagnostics_columns, show="headings", height=11)
        for column, heading, width in (("check", "Check", 180), ("status", "Status", 80), ("details", "Details", 650)):
            self.diagnostics_tree.heading(column, text=heading)
            self.diagnostics_tree.column(column, width=width, stretch=column == "details")
        self.diagnostics_tree.tag_configure("pass", foreground="#7EE787")
        self.diagnostics_tree.tag_configure("warn", foreground="#F2CC60")
        self.diagnostics_tree.tag_configure("fail", foreground="#FF7B72")
        self.diagnostics_tree.grid(row=0, column=0, sticky="nsew")
        diagnostics_v, diagnostics_h = add_treeview_scrollbars(diagnostics_table, self.diagnostics_tree)
        diagnostics_v.grid(row=0, column=1, sticky="ns")
        diagnostics_h.grid(row=1, column=0, sticky="ew")
        make_treeview_sortable(self.diagnostics_tree, diagnostics_columns)
        ttk.Label(
            diagnostics_report_card.content,
            text="Reports contain software/path information for troubleshooting. Credentials, bearer tokens, and HF tokens are never included.",
            style="Card.TLabel",
        ).pack(anchor="w", pady=(6, 0))
        self.diagnostics_results = []

        ttk.Label(self.transition_tab, text="Two-Track Transition Assistant", style="Page.TLabel").pack(anchor="w", pady=(0, 4))
        transition_header = ttk.Frame(self.transition_tab, style="TFrame")
        transition_header.pack(fill="x", pady=(0, 8))
        transition_header.columnconfigure(0, weight=1, uniform="transition_header")
        transition_header.columnconfigure(1, weight=1, uniform="transition_header")
        transition_header.rowconfigure(0, weight=1)
        transition_source = RoundedCard(
            transition_header,
            title="Transition Tracks",
            padding=(10, 8),
            height=150,
        )
        transition_source.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        transition_source.grid_propagate(False)
        self.transition_score_var = tk.StringVar(value="Load two tracks to compare BPM, key, phrase, and cue compatibility")
        self.transition_detail_var = tk.StringVar(value="VirtualDJ mode uses linked Decks 1 + 2. Local tracks appear in the embedded Dual-Deck workspace below.")
        self.transition_recommendation_var = tk.StringVar(value="Analyze the pair to reveal the best cue-to-cue transition.")
        transition_report = RoundedCard(
            transition_header,
            title="Transition Analysis",
            padding=(10, 8),
            height=150,
        )
        transition_report.grid(row=0, column=1, sticky="nsew", padx=(4, 0))
        transition_report.pack_propagate(False)
        ttk.Label(
            transition_report.content,
            textvariable=self.transition_score_var,
            style="Badge.TLabel",
        ).pack(anchor="w", fill="x", pady=(0, 6))
        self.transition_report_detail_label = ttk.Label(
            transition_report.content,
            textvariable=self.transition_detail_var,
            style="Card.TLabel",
            wraplength=700,
            justify="left",
        )
        self.transition_report_detail_label.pack(anchor="w", fill="x")
        self.transition_report_detail_label.bind(
            "<Configure>",
            lambda event: self.transition_report_detail_label.configure(
                wraplength=max(120, event.width - 4)
            ),
        )
        self.transition_recommendation_label = ttk.Label(
            transition_report.content,
            textvariable=self.transition_recommendation_var,
            style="Card.TLabel",
            wraplength=700,
            justify="left",
        )
        self.transition_recommendation_label.pack(anchor="w", fill="x", pady=(6, 0))
        self.transition_recommendation_label.bind(
            "<Configure>",
            lambda event: self.transition_recommendation_label.configure(
                wraplength=max(120, event.width - 4)
            ),
        )
        self.transition_a_var = tk.StringVar()
        self.transition_b_var = tk.StringVar()
        self.transition_live_var = tk.BooleanVar(value=True)
        transition_source_content = transition_source.content
        ttk.Checkbutton(
            transition_source_content, text="Use VirtualDJ Decks 1 + 2 when connected",
            variable=self.transition_live_var, command=self.refresh_transition_tracks,
        ).grid(row=0, column=0, columnspan=5, sticky="w", pady=(0, 6))
        ttk.Label(transition_source_content, text="Track A:").grid(row=1, column=0, sticky="w", padx=(0, 6))
        ttk.Entry(transition_source_content, textvariable=self.transition_a_var).grid(row=1, column=1, sticky="ew", padx=(0, 4))
        ttk.Button(transition_source_content, text="Browse", command=lambda: self.pick_transition_track("a")).grid(row=1, column=2)
        ttk.Button(transition_source_content, text="Open A", command=lambda: self.open_transition_track("a")).grid(row=1, column=3, padx=(6, 0))
        ttk.Label(transition_source_content, text="Track B:").grid(row=2, column=0, sticky="w", padx=(0, 6), pady=(6, 0))
        ttk.Entry(transition_source_content, textvariable=self.transition_b_var).grid(row=2, column=1, sticky="ew", padx=(0, 4), pady=(6, 0))
        ttk.Button(transition_source_content, text="Browse", command=lambda: self.pick_transition_track("b")).grid(row=2, column=2, pady=(6, 0))
        ttk.Button(transition_source_content, text="Open B", command=lambda: self.open_transition_track("b")).grid(row=2, column=3, padx=(6, 0), pady=(6, 0))
        transition_source_content.columnconfigure(1, weight=1)
        ttk.Button(transition_source_content, text="Analyze Transition", command=self.analyze_transition_pair, style="Accent.TButton").grid(row=1, column=4, rowspan=2, sticky="ns", padx=(12, 0), pady=(0, 0))

        transition_columns = ("out", "in", "score", "recommendation")
        transition_table = ttk.Frame(self.transition_tab, style="Card.TFrame")
        transition_table.pack(fill="x")
        transition_table.rowconfigure(0, weight=1)
        transition_table.columnconfigure(0, weight=1)
        self.transition_tree = ttk.Treeview(transition_table, columns=transition_columns, show="headings", height=5)
        for column, heading, width in (("out", "Mix out", 180), ("in", "Mix in", 180), ("score", "Score", 70), ("recommendation", "Recommendation", 400)):
            self.transition_tree.heading(column, text=heading)
            self.transition_tree.column(column, width=width, stretch=column == "recommendation")
        self.transition_tree.grid(row=0, column=0, sticky="nsew")
        transition_v, transition_h = add_treeview_scrollbars(transition_table, self.transition_tree)
        transition_v.grid(row=0, column=1, sticky="ns")
        transition_h.grid(row=1, column=0, sticky="ew")
        make_treeview_sortable(self.transition_tree, transition_columns, numeric_columns={"score"})
        transition_table.pack_forget()
        transition_waveforms = RoundedCard(self.transition_tab, padding=(10, 8))
        transition_waveforms.pack(fill="x", pady=(0, 8))
        waveform_toolbar = ttk.Frame(transition_waveforms.content, style="Card.TFrame")
        waveform_toolbar.pack(fill="x", padx=(0, 2), pady=(0, 4))
        ttk.Label(waveform_toolbar, text="Waveform:").pack(side="right", padx=(0, 6))
        self.transition_waveform_style_var = tk.StringVar(value="Modern")
        waveform_style = ttk.Combobox(
            waveform_toolbar,
            textvariable=self.transition_waveform_style_var,
            values=("Modern", "Centered", "Flat bottom", "Beats"),
            state="readonly",
            width=12,
        )
        waveform_style.pack(side="right")
        waveform_style.bind("<<ComboboxSelected>>", self._set_transition_waveform_style)
        for side, label in (("a", "Deck A Waveform"), ("b", "Deck B Waveform")):
            row = ttk.Frame(transition_waveforms.content, style="Card.TFrame")
            row.pack(fill="x", pady=(0, 5))
            ttk.Label(
                row,
                text=label,
                style="Section.TLabel",
                width=18,
            ).pack(side="left", padx=(0, 8))
            waveform = CueWaveformPreview(
                row,
                height=64,
                bg=THEME["card"],
                position_provider=lambda side=side: self._transition_waveform_position(side),
                highlight_sections=True,
                match_cue_colors=True,
            )
            waveform.pack(side="left", fill="x", expand=True)
            setattr(self, f"transition_waveform_{side}", waveform)
        self.transition_dual_deck_host = tk.Frame(
            self.transition_tab,
            bg=THEME["body"],
            container=True,
        )
        self.transition_dual_deck_host.pack(fill="both", expand=True, pady=(0, 0))
        self.transition_tracks = {}
        self.dual_deck_player = None

        stem_drop_card = RoundedCard(
            self.stems_tab,
            title="Drop Authorized Local Audio Files",
            padding=(8, 5),
        )
        stem_drop_card.pack(fill="x")
        destination_row = ttk.Frame(stem_drop_card.content, style="Card.TFrame")
        destination_row.pack(fill="x", pady=(0, 6))
        ttk.Label(destination_row, text="Save stems to:").pack(side="left", padx=(0, 6))
        self.stem_output_dir_var = tk.StringVar(value=self.cfg.get("stem_output_dir", ""))
        ttk.Entry(destination_row, textvariable=self.stem_output_dir_var).pack(side="left", fill="x", expand=True, padx=(0, 6))
        ttk.Button(destination_row, text="Choose Folder", command=self.pick_stem_output_dir).pack(side="left")
        stem_format_row = ttk.Frame(stem_drop_card.content, style="Card.TFrame")
        stem_format_row.pack(fill="x", pady=(0, 6))
        ttk.Checkbutton(stem_format_row, text="VirtualDJ 5-Stem (.vdjstems)", variable=self.stems_var).pack(side="left", padx=(0, 16))
        ttk.Checkbutton(stem_format_row, text="4-Stem 320 kbps MP3", variable=self.mp3_stems_var).pack(side="left", padx=(0, 16))
        ttk.Checkbutton(stem_format_row, text="Overwrite existing", variable=self.ovr_var).pack(side="left")
        self.stem_drop_target = tk.Frame(stem_drop_card.content, bg="#0D1117", highlightbackground="#30363D", highlightthickness=1, padx=10, pady=8)
        self.stem_drop_target.pack(fill="x")
        tk.Label(
            self.stem_drop_target,
            text="Drop one or more local audio files here\nOnline-library items are supported only when the DJ app exposes a readable local file.",
            bg="#0D1117", fg="#8B949E", font=("Segoe UI", 9), justify="left",
        ).pack(side="left", anchor="w")
        self.stem_queue_var = tk.StringVar(value="No files queued")
        tk.Label(self.stem_drop_target, textvariable=self.stem_queue_var, bg="#0D1117", fg="#58A6FF", font=("Segoe UI", 9, "bold")).pack(side="right", anchor="e")
        stem_actions = ttk.Frame(stem_drop_card.content, style="Card.TFrame")
        stem_actions.pack(fill="x", pady=(6, 0))
        ttk.Button(stem_actions, text="Add Files", command=self.pick_stem_files).pack(side="left")
        ttk.Button(stem_actions, text="Clear Queue", command=self.clear_stem_queue).pack(side="left", padx=(6, 0))
        self.stem_mashup_page = StemMashupPage(
            self.stem_mashup_tab,
            audio_device=self.cfg.get("vdj_audio_device", ""),
            device=COMPUTE_DEVICE,
        )
        self.stem_mashup_page.pack(fill="both", expand=True)

        training_action_card = RoundedCard(
            self.training_tab,
            title=None,
            padding=(8, 5),
        )
        training_action_card.grid(row=2, column=0, sticky="ew", pady=(0, 0))
        self.trainbtn = ttk.Button(
            training_action_card.content,
            text="Fine-tune Turbo from corrected VDJ cues",
            command=self.fine_tune_from_vdj,
            style="Accent.TButton",
        )
        self.trainbtn.pack(anchor="w")

        self.action_row = ttk.Frame(self.action_bar.content, style="Card.TFrame")
        self.action_row.pack(fill="x", pady=(3, 0))
        self.action_row.columnconfigure(2, weight=1)
        self.sbtn = ttk.Button(self.action_row, text="▶  Start AI Cue Scan", command=self.start, style="Accent.TButton")
        self.sbtn.grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.xbtn = ttk.Button(self.action_row, text="■  Stop", command=self.request_stop, state="disabled", style="Danger.TButton", width=10)
        self.xbtn.grid(row=0, column=1, sticky="w")
        Tooltip(self.sbtn, "Start the selected scan/export workflow. Shortcut: Ctrl+Enter")
        Tooltip(self.xbtn, "Request a safe stop and finish/flush the active track. Shortcut: Esc")
        self.prog = ttk.Progressbar(self.action_row, mode="determinate", length=500)
        self.prog.grid(row=0, column=2, sticky="ew", padx=(10, 8))
        self.action_status_label = ttk.Label(self.action_row, textvariable=self.status_var, style="Badge.TLabel")
        self.action_status_label.grid(row=0, column=3, sticky="e")

        log_header = ttk.Frame(self.log_panel.content, style="Card.TFrame")
        log_header.pack(fill="x", pady=(0, 4))
        ttk.Checkbutton(log_header, text="Auto-scroll", variable=self.log_autoscroll_var, style="TCheckbutton").pack(side="right", padx=(8, 0))
        ttk.Button(log_header, text="Copy Log", command=self.copy_log).pack(side="right")
        ttk.Button(log_header, text="Clear", command=self.clear_log).pack(side="right", padx=(0, 6))
        log_body = ttk.Frame(self.log_panel.content, style="Card.TFrame")
        log_body.pack(fill="both", expand=True)
        self.logbox = tk.Text(
            log_body, height=2, bg=THEME["window"], fg="#A5D6FF",
            font=("Cascadia Mono", 9), relief="flat", bd=0, padx=10, pady=8,
            insertbackground="#E6EDF3", selectbackground="#1F6FEB", wrap="none",
        )
        self.logbox.grid(row=0, column=0, sticky="nsew")
        log_vertical = ttk.Scrollbar(log_body, orient="vertical", command=self.logbox.yview)
        log_horizontal = ttk.Scrollbar(log_body, orient="horizontal", command=self.logbox.xview)
        self.logbox.configure(yscrollcommand=log_vertical.set, xscrollcommand=log_horizontal.set)
        log_vertical.grid(row=0, column=1, sticky="ns")
        log_horizontal.grid(row=1, column=0, sticky="ew")
        log_body.rowconfigure(0, weight=1)
        log_body.columnconfigure(0, weight=1)
        set_data_issue_callback(self._handle_data_issue)
        self.overlay_sync_container = os1
        self.overlay_display_containers = (os2, os3, player_row)
        for toolbar in (
            workflow_row, watch_header, hf_row_2,
            overlay_row, os1, os2, os3,
            training_pick, results_toolbar, diagnostics_toolbar,
            destination_row, stem_format_row, stem_actions, log_header,
        ):
            make_toolbar_responsive(toolbar)
        self.root.after(0, self._apply_dependency_states)
        self.root.after(0, self.refresh_results_view)
        self.root.after(0, self._refresh_history_buttons)
        self.root.after(0, self._recover_interrupted_job)
        self.root.after(250, self.refresh_vdj_connection_status)
        if getattr(sys, "frozen", False):
            self.root.after(900, self.run_startup_self_test)
        self.main_layout_ready = False
        self.notebook.bind("<<NotebookTabChanged>>", self._remember_notebook_tab)
        self.notebook.bind("<<NotebookTabChanged>>", self._refresh_active_notebook_tab, add="+")
        self.notebook.bind("<Configure>", self._refresh_active_notebook_tab, add="+")
        self.root.after(50, self._refresh_active_notebook_tab)
        self.root.bind("<Configure>", self._schedule_main_geometry_save)
        self.root.bind(
            "<Configure>",
            lambda _event: self.root.after_idle(self._dock_cue_editor_players),
            add="+",
        )
        for index in range(8):
            self.root.bind(f"<Control-Key-{index + 1}>", lambda _event, tab_index=index: self.select_main_tab(tab_index))
        self.root.bind("<Control-Return>", self.keyboard_start_scan)
        self.root.bind("<Escape>", self.keyboard_stop_scan)
        self.root.bind("<Control-f>", self.focus_result_filter)
        self.root.bind("<Control-Shift-Left>", lambda _event: self.keyboard_step_cue(-1))
        self.root.bind("<Control-Shift-Right>", lambda _event: self.keyboard_step_cue(1))
        self.root.after(150, self._restore_main_layout)
        self.start_watch_thread()
        self._vdj_external_drag_started_at = None
        self._vdj_external_drag_last_poll = 0.0
        self._vdj_external_drag_queue_count = 0
        self.root.after(250, self._poll_virtualdj_browser_drag)
        if DND_FILES is not None:
            try:
                drop_types = [DND_FILES]
                if DND_TEXT and DND_TEXT not in drop_types:
                    drop_types.append(DND_TEXT)
                if DND_ALL and DND_ALL not in drop_types:
                    drop_types.append(DND_ALL)
                self.root.drop_target_register(*drop_types)
                self.root.dnd_bind("<<Drop>>", self.handle_root_file_drop)
                self.stems_tab.drop_target_register(*drop_types)
                self.stems_tab.dnd_bind("<<Drop>>", self.handle_stem_file_drop)
                self.stem_drop_target.drop_target_register(*drop_types)
                self.stem_drop_target.dnd_bind("<<Drop>>", self.handle_stem_file_drop)
            except tk.TclError:
                pass
        self.root.after_idle(lambda: attach_control_tooltips(self.root))

    def select_main_tab(self, index):
        tabs = self.notebook.tabs()
        if 0 <= index < len(tabs):
            self.notebook.select(tabs[index])
            return "break"

    def keyboard_start_scan(self, _event=None):
        if str(self.sbtn["state"]) != "disabled":
            self.start()
        return "break"

    def keyboard_stop_scan(self, _event=None):
        if str(self.sbtn["state"]) == "disabled":
            self.request_stop()
            return "break"
        return None

    def focus_result_filter(self, _event=None):
        self.notebook.select(self.results_tab)
        self.root.after(20, lambda: (self.result_search_entry.focus_set(), self.result_search_entry.selection_range(0, "end")))
        return "break"

    def keyboard_step_cue(self, direction):
        active = self._active_section_overlays()
        if active:
            active[0][1].step_audition_cue(direction)
            active[0][1].lift()
            return "break"
        if self.dual_deck_player is not None and self.dual_deck_player.winfo_exists():
            self.dual_deck_player.step_deck_audition(self.dual_deck_player.focused_deck, direction)
            self.dual_deck_player.lift()
            return "break"
        self.status_var.set("Open a cue player or Cue Editor before stepping cues")
        return "break"

    def _restore_main_layout(self):
        screen_w = max(320, self.root.winfo_screenwidth())
        screen_h = max(240, self.root.winfo_screenheight())
        available_w = max(1, screen_w - 20)
        available_h = max(1, screen_h - 60)
        self.root.minsize(
            min(980, max(320, available_w)),
            min(720, max(240, available_h)),
        )
        try:
            if os.name == "nt":
                self.root.state("zoomed")
            else:
                self.root.attributes("-zoomed", True)
        except tk.TclError:
            width = min(available_w, max(1, round(1920 * self.ui_scale)))
            height = min(available_h, max(1, round(1080 * self.ui_scale)))
            x = max(0, (screen_w - width) // 2)
            y = max(0, (screen_h - height) // 2)
            self.root.geometry(f"{width}x{height}+{x}+{y}")
        target = next((tab for tab in self.notebook.tabs() if self.notebook.tab(tab, "text") == "Cue Generator"), None)
        if target is not None:
            self.notebook.select(target)
        self.main_layout_ready = True

    def _schedule_main_geometry_save(self, _event=None):
        if not getattr(self, "main_layout_ready", False):
            return
        if self.main_geometry_after is not None:
            try:
                self.root.after_cancel(self.main_geometry_after)
            except tk.TclError:
                pass
        self.main_geometry_after = self.root.after(450, self._save_main_geometry)

    def _save_main_geometry(self):
        self.main_geometry_after = None
        if not self.root.winfo_exists():
            return
        self.cfg["ui_main_geometry"] = self.root.geometry()
        save_config(self.cfg)

    def _toggle_tooltips(self):
        Tooltip.enabled = bool(self.tooltips_enabled_var.get())
        self.cfg["tooltips_enabled"] = Tooltip.enabled
        save_config(self.cfg, immediate=True)
        if not Tooltip.enabled:
            def hide_open(container):
                tooltip = getattr(container, "_autocue_tooltip", None)
                if tooltip is not None:
                    tooltip._hide()
                for child in container.winfo_children():
                    hide_open(child)
            hide_open(self.root)

    def _remember_notebook_tab(self, _event=None):
        if not getattr(self, "main_layout_ready", False):
            return
        current = self.notebook.select()
        if current:
            self.cfg["ui_last_tab"] = self.notebook.tab(current, "text")
            save_config(self.cfg)

    def _refresh_active_notebook_tab(self, _event=None):
        if not hasattr(self, "active_tab_canvas") or not self.notebook.winfo_exists():
            return
        selected = self.notebook.select()
        if not selected:
            return
        selected_name = str(self.notebook.tab(selected, "text")).strip()
        hide_workflow_footer = selected_name in (
            "Cue Editor",
            "Stems Mashup",
            "Transition Assistant",
        )
        if hide_workflow_footer:
            self.notebook.pack_configure(fill="both", expand=True)
            self.overlay_var.set(True)
            self.action_bar.pack_forget()
            self.log_panel.pack_forget()
            if selected_name == "Cue Editor":
                self.root.after_idle(self._ensure_cue_editor_players)
                self.root.after_idle(self._show_cue_editor_popouts)
            elif selected_name == "Transition Assistant":
                self.root.after_idle(self.refresh_transition_tracks)
                self.root.after_idle(self._hide_cue_editor_popouts)
                self.root.after(
                    50,
                    lambda: self.open_dual_deck_player(
                        embedded=True, quiet=True
                    ),
                )
            else:
                self.root.after_idle(self._hide_cue_editor_popouts)
        else:
            self.root.after_idle(self._hide_cue_editor_popouts)
            self.root.after(150, self._hide_cue_editor_popouts)
            tab_height = 555
            if selected_name in ("Local Stem Drop", "Training & Fine-Tune"):
                try:
                    selected_widget = self.notebook.nametowidget(selected)
                    requested_height = int(selected_widget.winfo_reqheight())
                    tab_height = max(170, min(555, requested_height + 24))
                except (tk.TclError, TypeError, ValueError, AttributeError, KeyError):
                    tab_height = 220
            self.notebook.configure(height=tab_height)
            self.notebook.pack_configure(fill="x", expand=False)
            if selected_name == "Local Stem Drop":
                self.sbtn.config(text="▶  Start AI Stem Extraction", command=self.start_stem_queue)
                Tooltip(self.sbtn, "Extract stems from queued local audio files. No cue scan or cue export is performed.")
                self.action_bar.pack_configure(pady=(0, 0))
            elif selected_name == "Training & Fine-Tune":
                training = bool(getattr(self, "training_mode_var", None) and self.training_mode_var.get())
                self.sbtn.config(
                    text="▶  Train Turbo from selected cues" if training else "▶  Start AI Cue Scan",
                    command=self.start,
                )
                Tooltip(self.sbtn, "Fine-tune TurboCueNet from corrected VirtualDJ cues, or run the selected cue scan.")
                self.action_bar.pack_configure(pady=(0, 0))
            else:
                self.action_bar.pack_configure(pady=(0, 0))
                training = bool(getattr(self, "training_mode_var", None) and self.training_mode_var.get())
                self.sbtn.config(
                    text="▶  Train Turbo from selected cues" if training else "▶  Start AI Cue Scan",
                    command=self.start,
                )
                Tooltip(self.sbtn, "Start the selected scan/export workflow. Shortcut: Ctrl+Enter")

            # Ensure shared action-row frame and widgets always return to canonical layout.
            if hasattr(self, "action_row"):
                row_manager = self.action_row.winfo_manager()
                if row_manager == "pack":
                    self.action_row.pack_forget()
                elif row_manager == "grid":
                    self.action_row.grid_forget()
                elif row_manager == "place":
                    self.action_row.place_forget()
                self.action_row.pack(fill="x", pady=(3, 0))
            for widget in (self.sbtn, self.xbtn, self.prog, self.action_status_label):
                manager = widget.winfo_manager()
                if manager == "pack":
                    widget.pack_forget()
                elif manager == "grid":
                    widget.grid_forget()
                elif manager == "place":
                    widget.place_forget()
            self.action_row.columnconfigure(2, weight=1)
            self.sbtn.grid(row=0, column=0, sticky="w", padx=(0, 8))
            self.xbtn.grid(row=0, column=1, sticky="w")
            self.prog.grid(row=0, column=2, sticky="ew", padx=(10, 8))
            self.action_status_label.grid(row=0, column=3, sticky="e")

            hide_action_bar = selected_name in ("Results & Review", "Diagnostics")
            if hide_action_bar:
                if self.action_bar.winfo_manager():
                    self.action_bar.pack_forget()
            elif not self.action_bar.winfo_manager():
                action_bar_pady = (0, 0)
                pack_options = {"side": "top", "fill": "x", "expand": False, "pady": action_bar_pady}
                if self.log_panel.winfo_manager():
                    pack_options["before"] = self.log_panel
                self.action_bar.pack(**pack_options)
            else:
                self.action_bar.pack_configure(side="top", fill="x", expand=False, pady=(0, 0))
            if not self.log_panel.winfo_manager():
                self.log_panel.pack(
                    side="top",
                    fill="both",
                    expand=True,
                    pady=(8, 0),
                )
            else:
                self.log_panel.pack_configure(side="top", fill="both", expand=True, pady=(8, 0))
            if self.action_bar.winfo_manager() and self.log_panel.winfo_manager():
                self.action_bar.pack_configure(
                    side="top",
                    fill="x",
                    expand=False,
                    pady=(0, 0),
                    before=self.log_panel,
                )
                self.log_panel.pack_configure(
                    side="top",
                    fill="both",
                    expand=True,
                    pady=(8, 0),
                    after=self.action_bar,
                )
        try:
            x, y, width, height = self.notebook.bbox(selected)
        except (tk.TclError, TypeError, ValueError):
            x = y = width = height = 0
        if width <= 0 or height <= 0:
            style = ttk.Style(self.root)
            tab_font = tkfont.Font(
                self.root,
                font=style.lookup("TNotebook.Tab", "font"),
            )
            tab_pad = style.lookup("TNotebook.Tab", "padding")
            try:
                pad_values = list(map(int, str(tab_pad).split()))
            except (TypeError, ValueError):
                pad_values = [18, 9]
            horizontal_pad = pad_values[0] if pad_values else 18
            vertical_pad = pad_values[1] if len(pad_values) > 1 else pad_values[0]
            selected_index = self.notebook.index(selected)
            x = 0
            for tab in self.notebook.tabs()[:selected_index]:
                x += tab_font.measure(self.notebook.tab(tab, "text")) + horizontal_pad * 2
            width = tab_font.measure(self.notebook.tab(selected, "text")) + horizontal_pad * 2
            y = 0
            height = tab_font.metrics("linespace") + vertical_pad * 2
        self.tab_divider_canvas.place_forget()
        self.active_tab_canvas.delete("all")
        self.active_tab_canvas.place_forget()

    def run_startup_self_test(self):
        def run():
            results = packaged_self_test_results()
            self.root.after(0, lambda: self._show_startup_self_test(results))
        threading.Thread(target=run, daemon=True).start()

    def _show_startup_self_test(self, results):
        problems = [result for result in results if result["status"] != "PASS"]
        if not problems:
            self.log("Packaged startup self-test passed.")
            return
        self.log("Packaged startup self-test found issues:")
        for result in problems:
            self.log(f"  [{result['status']}] {result['check']}: {result['details']}")
        if any(result["status"] == "FAIL" for result in problems):
            self.status_var.set("Startup self-test failed — review console/Diagnostics")
        else:
            self.status_var.set("Startup self-test completed with warnings")

    def _handle_data_issue(self, level, message):
        def report():
            prefix = "Data save error" if level == "error" else "Data warning"
            self.log(f"{prefix}: {message}")
            self.status_var.set(prefix + " — see console")
            if level == "error" and message not in self._reported_data_errors:
                self._reported_data_errors.add(message)
                messagebox.showerror("Data Storage Error", message, parent=self.root)
        self.root.after(0, report)

    @staticmethod
    def _result_key(filepath):
        return os.path.normcase(os.path.abspath(str(filepath)))

    def _update_result_item(self, filepath, status, **details):
        key = self._result_key(filepath)
        with self.results_lock:
            existing = dict(self.job_state.get("items", {}).get(key, {}))
            existing.update({"filepath": os.path.abspath(filepath), "status": status, "updated_at": time.time()})
            existing.update(details)
            self.job_state.setdefault("items", {})[key] = existing
            self.job_state["updated_at"] = time.time()
            try:
                save_job_state(self.job_state)
            except OSError as exc:
                self.log(f"Could not save job history: {exc}")
        self.root.after(0, self.refresh_results_view)

    def refresh_results_view(self):
        if not hasattr(self, "results_tree"):
            return
        selected = set(self.results_tree.selection())
        for item_id in self.results_tree.get_children():
            self.results_tree.delete(item_id)
        entries = sorted(self.job_state.get("items", {}).values(), key=lambda item: float(item.get("updated_at", 0)), reverse=True)
        counts = {name: sum(str(entry.get("status", "")) == name for entry in entries) for name in ("pending", "applied", "failed", "error", "skipped")}
        self.result_summary_var.set(
            f"{len(entries)} tracks  ·  Pending {counts['pending']}  ·  Applied {counts['applied']}  ·  "
            f"Errors {counts['failed'] + counts['error']}  ·  Skipped {counts['skipped']}"
        )
        status_filter = self.result_filter_var.get()
        query = self.result_search_var.get().strip().casefold()
        filtered = []
        for entry in entries:
            status = str(entry.get("status", ""))
            if status_filter == "Pending" and status != "pending":
                continue
            if status_filter == "Applied" and status != "applied":
                continue
            if status_filter == "Failed / Errors" and status not in ("failed", "error"):
                continue
            if status_filter == "Skipped" and status != "skipped":
                continue
            haystack = " ".join(str(entry.get(key, "")) for key in ("filepath", "title", "artist", "profile", "outputs", "error")).casefold()
            if query and query not in haystack:
                continue
            filtered.append(entry)
        for entry in filtered:
            key = self._result_key(entry.get("filepath", ""))
            elapsed = entry.get("elapsed")
            elapsed_text = f"{float(elapsed):.1f}s" if isinstance(elapsed, (int, float)) else "—"
            average = entry.get("average_confidence")
            low_count = int(entry.get("low_confidence_count", 0) or 0)
            confidence_text = "—"
            if isinstance(average, (int, float)):
                confidence_text = f"{average * 100:.0f}%"
                if low_count:
                    confidence_text += f" · {low_count} low"
            duration = float(entry.get("duration", 0.0) or 0.0)
            duration_text = f"{int(duration // 60)}:{int(duration % 60):02d}" if duration > 0 else "—"
            values = (
                os.path.basename(str(entry.get("filepath", ""))) or str(entry.get("filepath", "")),
                str(entry.get("status", "unknown")).title(), duration_text,
                entry.get("cue_count", "—"), entry.get("profile", "—"), confidence_text,
                entry.get("health_status", "—"), elapsed_text, entry.get("outputs", ""),
            )
            status = str(entry.get("status", "")).casefold()
            if status == "applied":
                row_tag = "row-applied"
            elif status == "pending":
                row_tag = "row-pending"
            elif status in ("failed", "error") or entry.get("health_status") == "ERROR":
                row_tag = "row-error"
            else:
                row_tag = "row-skipped"
            self.results_tree.insert("", "end", iid=key, values=values, tags=(row_tag,))
            if key in selected:
                self.results_tree.selection_add(key)
        self.show_result_details()

    def _selected_result_entries(self):
        items = self.job_state.get("items", {})
        return [items[item_id] for item_id in self.results_tree.selection() if item_id in items]

    def show_result_details(self, _event=None):
        entries = self._selected_result_entries()
        if len(entries) != 1:
            self.result_detail_var.set("Select one track to see cue and output details.")
            detail = ""
        else:
            entry = entries[0]
            filepath = str(entry.get("filepath", ""))
            duration = float(entry.get("duration", 0.0) or 0.0)
            header = os.path.basename(filepath) or filepath
            if entry.get("artist"):
                header = f"{entry['artist']} — {entry.get('title') or header}"
            self.result_detail_var.set(
                f"{header}  ·  {entry.get('status', 'Unknown').title()}  ·  "
                f"{int(duration // 60)}:{int(duration % 60):02d}"
            )
            lines = [f"Output: {entry.get('outputs', '—')}", f"Cue health: {entry.get('health_status', '—')}"]
            for finding in entry.get("health_findings", []):
                lines.append(f"[{finding.get('severity', 'WARN')}] {finding.get('message', '')}")
            if entry.get("error"):
                lines.append(f"Error: {entry['error']}")
            for index, cue in enumerate(entry.get("cues", [])):
                if len(cue) < 3:
                    continue
                position, label, color = cue[:3]
                confidence_values = entry.get("cue_confidences", [])
                confidence = confidence_values[index] if index < len(confidence_values) else None
                confidence_text = f"  {confidence * 100:.0f}%" if isinstance(confidence, (int, float)) else ""
                lines.append(f"{int(float(position) // 60)}:{float(position) % 60:05.2f}  {str(label):<14} {color}{confidence_text}")
            detail = "\n".join(lines)
        self.result_detail_text.config(state="normal")
        self.result_detail_text.delete("1.0", "end")
        self.result_detail_text.insert("1.0", detail)
        self.result_detail_text.config(state="disabled")

    def open_result_folder(self):
        entries = self._selected_result_entries()
        if len(entries) != 1:
            messagebox.showinfo(
                "Open Folder",
                "Select one result first.",
                parent=self.root,
            )
            return
        filepath = os.path.expandvars(os.path.expanduser(str(entries[0].get("filepath", "")).strip()))
        if not filepath:
            messagebox.showerror("Open Folder", "The selected result has no file path.", parent=self.root)
            return
        folder = os.path.dirname(os.path.abspath(filepath))
        if not os.path.isdir(folder):
            messagebox.showerror("Open Folder", f"Folder is unavailable: {folder}", parent=self.root)
            return
        try:
            if os.name == "nt":
                os.startfile(folder)
            elif sys.platform == "darwin":
                subprocess.Popen(["open", folder])
            else:
                subprocess.Popen(["xdg-open", folder])
            self.status_var.set(f"Opened folder: {folder}")
        except (OSError, subprocess.SubprocessError) as exc:
            messagebox.showerror("Open Folder", f"Could not open {folder}: {exc}", parent=self.root)

    def copy_result_errors(self):
        errors = []
        for entry in self._selected_result_entries():
            error = str(entry.get("error", "")).strip()
            if error:
                errors.append(f"{os.path.basename(entry.get('filepath', ''))}: {error}")
        text = "\n".join(errors) or "No errors in the selected result(s)."
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.status_var.set("Result errors copied")

    def approve_selected_results(self):
        entries = self._selected_result_entries()
        if not entries:
            messagebox.showinfo("Results & Review", "Select one or more pending tracks first.", parent=self.root)
            return
        self._approve_result_entries(entries)

    def approve_all_results(self):
        entries = [item for item in self.job_state.get("items", {}).values() if item.get("status") == "pending"]
        self._approve_result_entries(entries)

    def _approve_result_entries(self, entries):
        pending = [item for item in entries if item.get("status") == "pending"]
        if not pending:
            messagebox.showinfo("Results & Review", "No pending cues are selected.", parent=self.root)
            return
        fatal = [item for item in pending if item.get("health_status") == "ERROR"]
        if fatal:
            messagebox.showerror("Cue Health Check", "Fix ERROR-level cue health findings before approval:\n\n" + "\n".join(os.path.basename(item.get("filepath", "")) for item in fatal), parent=self.root)
            return
        warnings = [item for item in pending if item.get("health_status") == "WARN"]
        if warnings and not messagebox.askyesno(
            "Cue Health Warnings",
            f"{len(warnings)} selected track(s) have cue health warnings. Review and export anyway?",
            parent=self.root,
        ):
            return
        self.status_var.set(f"Applying {len(pending)} reviewed track(s)…")
        targets = {"vdj": bool(self.vdj_var.get()), "serato": bool(self.ser_var.get()), "rekordbox": bool(self.rbx_var.get())}

        def run():
            applied = 0
            for entry in pending:
                try:
                    outputs = self._apply_result_entry(entry, targets)
                    self._update_result_item(entry["filepath"], "applied", outputs=outputs)
                    applied += 1
                except Exception as exc:
                    self._update_result_item(entry["filepath"], "error", error=str(exc), outputs=f"Apply failed: {exc}")
                    self.log(f"Review apply failed ({os.path.basename(entry['filepath'])}): {exc}")
            self.root.after(0, lambda: self.status_var.set(f"Applied {applied} of {len(pending)} reviewed track(s)"))
        threading.Thread(target=run, daemon=True).start()

    def skip_selected_results(self):
        for entry in self._selected_result_entries():
            if entry.get("status") in ("pending", "error"):
                self._update_result_item(entry["filepath"], "skipped")

    def _save_active_job(self, target, state="running"):
        self.job_state["active_job"] = {
            "target": str(target), "state": state, "started_at": time.time(),
            "workflow_preset": self.workflow_preset_var.get(),
            "cue_template": self.cue_template_var.get(),
            "confidence": self.conf_var.get(),
            "max_minutes": self.max_min_var.get(), "batch_size": self.batch_var.get(),
            "num_workers": self.workers_var.get(), "review_before_write": bool(self.review_before_write_var.get()),
            "vdj": bool(self.vdj_var.get()), "serato": bool(self.ser_var.get()), "rekordbox": bool(self.rbx_var.get()),
            "vdj_stems": bool(self.stems_var.get()), "mp3_stems": bool(self.mp3_stems_var.get()),
            "overwrite": bool(self.ovr_var.get()),
            "overlay": bool(self.overlay_var.get()),
        }
        with self.results_lock:
            if not save_job_state(self.job_state, immediate=True):
                return False
        return True

    def _set_active_job_state(self, state):
        job = self.job_state.get("active_job")
        if not job:
            return
        with self.results_lock:
            job["state"] = state
            job["updated_at"] = time.time()
            save_job_state(self.job_state, immediate=True)

    def _recover_interrupted_job(self):
        job = self.job_state.get("active_job")
        if job and job.get("state") == "running":
            self._set_active_job_state("interrupted")
            self.status_var.set("Interrupted job can be resumed from Results & Review")
            self.log(f"Recovered interrupted job: {job.get('target', '')}")

    def resume_last_job(self):
        if str(self.sbtn["state"]) == "disabled":
            messagebox.showinfo("Resume Job", "A scan is already running.", parent=self.root)
            return
        job = self.job_state.get("active_job")
        if not job or job.get("state") not in ("running", "interrupted", "stopped", "failed"):
            messagebox.showinfo("Resume Job", "There is no interrupted job to resume.", parent=self.root)
            return
        target = str(job.get("target", ""))
        if not target or not os.path.exists(target):
            messagebox.showerror("Resume Job", f"The original job source is unavailable: {target}", parent=self.root)
            return
        self.path_var.set(target)
        if job.get("workflow_preset"):
            self.workflow_preset_var.set(str(job["workflow_preset"]))
        self.conf_var.set(str(job.get("confidence", "turbo")))
        self.cue_template_var.set(str(job.get("cue_template", "Open Format")))
        self.max_min_var.set(str(job.get("max_minutes", 10)))
        self.batch_var.set(str(job.get("batch_size", RECOMMENDED_BATCH)))
        self.workers_var.set(str(effective_worker_count(job.get("num_workers", RECOMMENDED_WORKERS))))
        self.review_before_write_var.set(bool(job.get("review_before_write", False)))
        self.vdj_var.set(bool(job.get("vdj", False)))
        self.ser_var.set(bool(job.get("serato", False)))
        self.rbx_var.set(bool(job.get("rekordbox", False)))
        self.stems_var.set(bool(job.get("vdj_stems", False)))
        self.mp3_stems_var.set(bool(job.get("mp3_stems", False)))
        self.overlay_var.set(bool(job.get("overlay", False)))
        self.ovr_var.set(False)
        self.notebook.select(self.cue_tab)
        self.status_var.set("Resuming from completed/pending track history")
        self.start()

    def retry_failed_results(self):
        retryable = [entry for entry in self.job_state.get("items", {}).values() if entry.get("status") in ("error", "failed", "skipped")]
        if not retryable:
            messagebox.showinfo("Results & Review", "There are no failed or skipped tracks to retry.", parent=self.root)
            return
        if len(retryable) == 1:
            filepath = retryable[0].get("filepath", "")
            if os.path.exists(filepath):
                self.path_var.set(filepath)
                self.notebook.select(self.cue_tab)
                self.start()
                return
        try:
            folder = os.path.commonpath([os.path.abspath(item.get("filepath", "")) for item in retryable])
        except (OSError, ValueError):
            folder = ""
        if os.path.isdir(folder):
            self.path_var.set(folder)
        elif os.path.isfile(retryable[0].get("filepath", "")):
            self.path_var.set(retryable[0]["filepath"])
        self.notebook.select(self.cue_tab)
        self.status_var.set(f"Ready to retry {len(retryable)} track(s); press Start")

    def clear_result_history(self):
        if not self.job_state.get("items"):
            return
        if not messagebox.askyesno("Clear Result History", "Clear saved scan/review history? Pending cue results will be removed.", parent=self.root):
            return
        self.job_state = {
            "version": 1,
            "items": {},
            "active_job": self.job_state.get("active_job"),
            "change_history": self.job_state.get("change_history", []),
            "change_cursor": self.job_state.get("change_cursor", len(self.job_state.get("change_history", []))),
        }
        if not save_job_state(self.job_state, immediate=True):
            return
        self.pending_review = {}
        self.refresh_results_view()

    def pending_result_cues_changed(self, filepath, cues, cue_slots=None):
        result_item = self.job_state.get("items", {}).get(self._result_key(filepath))
        if not result_item or result_item.get("status") != "pending":
            return
        old_cues = list(result_item.get("cues", []))
        old_confidences = list(result_item.get("cue_confidences", []))
        old_sources = list(result_item.get("cue_confidence_sources", []))
        new_confidences = []
        new_sources = []
        for index, cue in enumerate(cues):
            old_index = next(
                (candidate for candidate, old in enumerate(old_cues) if str(old[1]) == str(cue[1]) and abs(float(old[0]) - float(cue[0])) < 0.25),
                index if len(old_cues) == len(cues) and index < len(old_cues) else None,
            )
            if old_index is not None and old_index < len(old_confidences):
                new_confidences.append(old_confidences[old_index])
                new_sources.append(old_sources[old_index] if old_index < len(old_sources) else "manual")
            else:
                new_confidences.append(1.0)
                new_sources.append("manual")
        result_item["cues"] = [list(cue) for cue in cues]
        result_item["cue_slots"] = list(cue_slots) if cue_slots else list(range(1, len(cues) + 1))
        result_item["cue_count"] = len(cues)
        result_item["cue_confidences"] = new_confidences
        result_item["cue_confidence_sources"] = new_sources
        available = [float(value) for value in new_confidences if value is not None]
        health = assess_cue_health(
            result_item["cues"], result_item["cue_slots"], new_confidences,
            result_item.get("bpm", 0.0), result_item.get("grid_anchor"), self.cfg.get("cues", DEFAULT_CUE_STYLES),
        )
        self._update_result_item(
            filepath, "pending", outputs="Pending approval",
            average_confidence=float(np.mean(available)) if available else None,
            low_confidence_count=sum(value < 0.65 for value in available),
            health_status=health["status"], health_findings=health["findings"],
        )

    def open_result_in_overlay(self, _event=None):
        entries = self._selected_result_entries()
        if len(entries) != 1:
            return
        entry = entries[0]
        cues = [tuple(cue) for cue in entry.get("cues", [])]
        track = {
            "filepath": entry.get("filepath", ""), "cues": cues,
            "duration": float(entry.get("duration", 0.0) or 0.0),
            "bpm": float(entry.get("bpm", 0.0) or 0.0),
            "grid_anchor": entry.get("grid_anchor"), "genre": entry.get("genre", ""),
            "cue_slots": list(entry.get("cue_slots", range(1, len(cues) + 1))),
            "cue_confidences": list(entry.get("cue_confidences", [])),
            "cue_confidence_sources": list(entry.get("cue_confidence_sources", [])),
            "cue_color_overrides": [cue[2] for cue in cues if len(cue) >= 3],
        }
        self.overlay_tracks = [item for item in self.overlay_tracks if self._result_key(item.get("filepath")) != self._result_key(track["filepath"])]
        self.overlay_tracks.append(track)
        self.refresh_overlay_track_choices()
        self.overlay_var.set(True)
        self.notebook.select(self.overlay_tab)

        def show_selected_result():
            self._ensure_cue_editor_players()
            track_key = track_identity(track.get("filepath"))
            for _deck, overlay in self._active_section_overlays():
                overlay.add_track(track)
                index = next(
                    (
                        item_index
                        for item_index, item in enumerate(overlay.tracks)
                        if track_identity(item.get("filepath")) == track_key
                    ),
                    None,
                )
                if index is not None:
                    overlay.select_track(index)
            self._show_cue_editor_popouts()

        self.root.after_idle(show_selected_result)

    def _apply_result_entry(self, entry, targets):
        filepath = entry["filepath"]
        cues = [tuple(cue) for cue in entry.get("cues", [])]
        outputs = []
        change_files = []
        if targets.get("vdj"):
            block_reason = self._direct_vdj_write_block_reason()
            if block_reason:
                raise RuntimeError(block_reason)
        db_path = get_db_path(filepath) if targets.get("vdj") else None
        if db_path and os.path.exists(db_path):
            with open(db_path, "r", encoding="utf-8-sig") as source:
                before = source.read()
            drive = os.path.splitdrive(db_path)[0]
            raw_path = None
            for song in ET.fromstring(before).findall("Song"):
                candidate = song.get("FilePath", "")
                full_path = (drive + candidate) if os.name == "nt" and candidate.startswith("\\") else candidate
                if candidate and track_identity(full_path) == track_identity(filepath):
                    raw_path = candidate
                    break
            if raw_path:
                updated, changed = inject_xml(before, raw_path, cues)
                if changed:
                    backup_path = db_path + ".bak"
                    if not os.path.exists(backup_path):
                        shutil.copy2(db_path, backup_path)
                    history_before = self._snapshot_file(db_path)
                    temp_path = db_path + f".review-{os.getpid()}-{threading.get_ident()}.tmp"
                    with open(temp_path, "w", encoding="utf-8-sig", newline="\r\n") as target:
                        target.write(updated)
                    os.replace(temp_path, db_path)
                    change_files.append({"target": db_path, "before": history_before, "after": self._snapshot_file(db_path)})
                    outputs.append("VirtualDJ")
        if targets.get("serato") and filepath.lower().endswith((".mp3", ".flac", ".aif", ".aiff")):
            write_serato_cues(filepath, cues)
            outputs.append("Serato")
        if targets.get("rekordbox"):
            output_dir = os.path.dirname(os.path.abspath(filepath))
            xml_path = os.path.join(output_dir, "ai_autocue_rekordbox.xml")
            reviewed = []
            for candidate in self.job_state.get("items", {}).values():
                same_folder = os.path.dirname(os.path.abspath(candidate.get("filepath", ""))) == output_dir
                candidate_path = candidate.get("filepath", "")
                is_current = self._result_key(candidate_path) == self._result_key(filepath)
                if not same_folder or (candidate.get("status") != "applied" and not is_current):
                    continue
                if is_current:
                    candidate = entry
                candidate_cues = [tuple(cue) for cue in candidate.get("cues", [])]
                if not candidate_cues:
                    continue
                reviewed.append({
                    "filepath": candidate_path, "title": candidate.get("title", ""), "artist": candidate.get("artist", ""),
                    "duration": float(candidate.get("duration", 0.0) or 0.0), "bpm": float(candidate.get("bpm", 0.0) or 0.0),
                    "grid_anchor": candidate.get("grid_anchor"), "cues": candidate_cues,
                })
            if reviewed:
                history_before = self._snapshot_file(xml_path)
                write_rekordbox_xml(xml_path, reviewed)
                change_files.append({"target": xml_path, "before": history_before, "after": self._snapshot_file(xml_path)})
                outputs.append("rekordbox")
        if change_files:
            self._record_change(f"Review apply: {os.path.basename(filepath)}", change_files, filepath)
        return "+".join(outputs) or "No cue target"

    def _snapshot_file(self, filepath):
        if not filepath or not os.path.exists(filepath):
            return None
        global BACKUP_DIR_PATH
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(filepath))
        directories = []
        for directory in (BACKUP_DIR_PATH, FALLBACK_BACKUP_DIR_PATH, LEGACY_BACKUP_DIR_PATH):
            if directory not in directories:
                directories.append(directory)
        errors = []
        for index, directory in enumerate(directories):
            try:
                os.makedirs(directory, exist_ok=True)
                file_descriptor, snapshot = tempfile.mkstemp(
                    prefix="autocue-",
                    suffix=f"-{safe_name}",
                    dir=directory,
                )
                os.close(file_descriptor)
                shutil.copy2(filepath, snapshot)
                BACKUP_DIR_PATH = directory
                if index > 0:
                    _report_data_issue("warning", f"Backup history could not use the preferred folder; using fallback: {directory}")
                return snapshot
            except OSError as exc:
                errors.append(f"{directory}: {exc}")
        raise OSError("Could not save backup snapshot. " + " | ".join(errors))

    @staticmethod
    def _remove_history_snapshots(entries):
        for entry in entries:
            for change in entry.get("files", []):
                for key in ("before", "after"):
                    snapshot = change.get(key)
                    if snapshot and os.path.isfile(snapshot):
                        try:
                            os.remove(snapshot)
                        except OSError:
                            pass

    def _record_change(self, label, files, result_filepath=None):
        discarded = []
        with self.results_lock:
            history = self.job_state.setdefault("change_history", [])
            cursor = max(0, min(int(self.job_state.get("change_cursor", len(history))), len(history)))
            if cursor < len(history):
                discarded.extend(history[cursor:])
                history[:] = history[:cursor]
            history.append({
                "label": label,
                "timestamp": time.time(),
                "files": list(files),
                "result_filepath": result_filepath,
            })
            while len(history) > 30:
                discarded.append(history.pop(0))
            self.job_state["change_cursor"] = len(history)
            save_job_state(self.job_state, immediate=True)
        self._remove_history_snapshots(discarded)
        self.root.after(0, self._refresh_history_buttons)

    @staticmethod
    def _restore_snapshot(snapshot, target):
        if snapshot is None:
            if os.path.exists(target):
                os.remove(target)
            return
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
        temp_path = target + f".restore-{os.getpid()}-{threading.get_ident()}.tmp"
        try:
            shutil.copy2(snapshot, temp_path)
            os.replace(temp_path, target)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def _apply_history_entry(self, undo):
        history = self.job_state.get("change_history", [])
        cursor = int(self.job_state.get("change_cursor", len(history)))
        index = cursor - 1 if undo else cursor
        if index < 0 or index >= len(history):
            return False
        entry = history[index]
        changes = list(entry.get("files", []))
        for change in changes:
            snapshot = change.get("before" if undo else "after")
            if snapshot and not os.path.isfile(snapshot):
                raise OSError(f"Backup snapshot is missing: {snapshot}")
        if undo:
            changes.reverse()
        for change in changes:
            target = str(change.get("target", ""))
            snapshot = change.get("before" if undo else "after")
            self._restore_snapshot(snapshot, target)
        with self.results_lock:
            self.job_state["change_cursor"] = cursor - 1 if undo else cursor + 1
            save_job_state(self.job_state, immediate=True)
        filepath = entry.get("result_filepath")
        if filepath and self._result_key(filepath) in self.job_state.get("items", {}):
            self._update_result_item(filepath, "pending" if undo else "applied", outputs="Write undone" if undo else "Write restored")
        self.status_var.set(f"{'Undid' if undo else 'Redid'}: {entry.get('label', 'cue write')}")
        self.log(self.status_var.get())
        self._refresh_history_buttons()
        return True

    def undo_last_write(self):
        try:
            if not self._apply_history_entry(True):
                messagebox.showinfo("Undo", "There are no backed-up writes to undo.", parent=self.root)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Undo", f"Could not restore the backup: {exc}", parent=self.root)

    def redo_last_write(self):
        try:
            if not self._apply_history_entry(False):
                messagebox.showinfo("Redo", "There are no undone writes to redo.", parent=self.root)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Redo", f"Could not restore the backup: {exc}", parent=self.root)

    def _refresh_history_buttons(self):
        if not hasattr(self, "undo_btn"):
            return
        history = self.job_state.get("change_history", [])
        cursor = int(self.job_state.get("change_cursor", len(history)))
        self.undo_btn.config(state="normal" if cursor > 0 else "disabled")
        self.redo_btn.config(state="normal" if cursor < len(history) else "disabled")

    def show_backup_history(self):
        history = list(self.job_state.get("change_history", []))
        if not history:
            messagebox.showinfo("Backup History", "No reviewed or batch cue-write backups have been recorded yet.", parent=self.root)
            return
        window = tk.Toplevel(self.root)
        window.title("Cue Write Backup History")
        window.geometry("760x330")
        window.configure(bg=THEME["body"])
        _enable_windows_dark_title_bar(window)
        window.after(100, lambda: _enable_windows_dark_title_bar(window))
        _set_app_icon(window)
        window.transient(self.root)
        frame = ttk.Frame(window, padding=12)
        frame.pack(fill="both", expand=True)
        columns = ("time", "change", "files", "state")
        backup_table = ttk.Frame(frame, style="Card.TFrame")
        backup_table.pack(fill="both", expand=True)
        backup_table.rowconfigure(0, weight=1)
        backup_table.columnconfigure(0, weight=1)
        tree = ttk.Treeview(backup_table, columns=columns, show="headings", height=10)
        for column, heading, width in (("time", "Time", 135), ("change", "Change", 270), ("files", "Files", 210), ("state", "State", 90)):
            tree.heading(column, text=heading)
            tree.column(column, width=width, stretch=column == "change")
        cursor = int(self.job_state.get("change_cursor", len(history)))
        for index, entry in enumerate(history):
            stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(float(entry.get("timestamp", 0))))
            targets = ", ".join(os.path.basename(str(change.get("target", ""))) for change in entry.get("files", []))
            tree.insert("", "end", values=(stamp, entry.get("label", "Cue write"), targets, "Applied" if index < cursor else "Undone"))
        tree.grid(row=0, column=0, sticky="nsew")
        backup_v, backup_h = add_treeview_scrollbars(backup_table, tree)
        backup_v.grid(row=0, column=1, sticky="ns")
        backup_h.grid(row=1, column=0, sticky="ew")
        make_treeview_sortable(tree, columns)
        actions = ttk.Frame(frame)
        actions.pack(fill="x", pady=(8, 0))
        ttk.Button(actions, text="Undo", command=self.undo_last_write).pack(side="left")
        ttk.Button(actions, text="Redo", command=self.redo_last_write).pack(side="left", padx=(6, 0))
        ttk.Button(actions, text="Open Backup Folder", command=self.open_backup_folder).pack(side="right")
        window.after_idle(lambda: attach_control_tooltips(window))

    def open_backup_folder(self):
        os.makedirs(BACKUP_DIR_PATH, exist_ok=True)
        if os.name == "nt":
            os.startfile(BACKUP_DIR_PATH)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", BACKUP_DIR_PATH])
        else:
            subprocess.Popen(["xdg-open", BACKUP_DIR_PATH])

    def pick_stem_output_dir(self):
        folder = filedialog.askdirectory(title="Choose Stem Output Folder", initialdir=self.stem_output_dir_var.get() or None)
        if folder:
            self.stem_output_dir_var.set(os.path.normpath(folder))
            self.cfg["stem_output_dir"] = self.stem_output_dir_var.get()
            save_config(self.cfg)

    def pick_stem_files(self):
        files = filedialog.askopenfilenames(filetypes=[("Audio", "*.mp3 *.flac *.aif *.aiff *.wav *.m4a *.aac *.ogg")])
        self.queue_dropped_stem_files(files)

    def handle_root_file_drop(self, event):
        selected = str(self.notebook.tab(self.notebook.select(), "text")).strip()
        if selected == "Local Stem Drop":
            return self.handle_stem_file_drop(event)
        if selected == "Stems Mashup" and hasattr(self, "stem_mashup_page"):
            return self.stem_mashup_page.drop_files(event)
        self.load_dropped_player_file(event.data)
        return "break"

    def handle_stem_file_drop(self, event):
        self.log(
            "Local Stem Drop received drop: "
            f"type={getattr(event, 'type', '')} "
            f"types={getattr(event, 'types', ())} "
            f"data={str(getattr(event, 'data', ''))[:300]!r}"
        )
        self.queue_dropped_stem_files(event.data)
        return "break"

    def _resolve_stem_drop_payload(self, payload):
        candidates = _local_audio_path_candidates(payload)
        for candidate in candidates:
            path = os.path.normpath(candidate)
            if os.path.isfile(path) and path.lower().endswith(_LOCAL_AUDIO_SUFFIXES):
                return os.path.abspath(path)

        query = str(payload).strip().strip("{}\"'")
        query_key = query.casefold().strip()
        query_compact = re.sub(r"[^a-z0-9]+", "", query_key)

        def payload_matches(labels):
            normalized = [str(label).casefold().strip() for label in labels if str(label).strip()]
            if query_key in normalized:
                return True
            compact_labels = [re.sub(r"[^a-z0-9]+", "", value) for value in normalized]
            return any(
                len(label) >= 5
                and (label in query_compact or query_compact in label)
                for label in compact_labels
            )

        matched_paths = set()
        known_tracks = list(getattr(self, "overlay_tracks", []) or [])
        for item in known_tracks:
            filepath = str(item.get("filepath", ""))
            if not filepath or not os.path.isfile(filepath):
                continue
            title = str(item.get("title", ""))
            artist = str(item.get("artist", ""))
            labels = {
                filepath.casefold(),
                os.path.basename(filepath).casefold(),
                os.path.splitext(os.path.basename(filepath))[0].casefold(),
                title.casefold().strip(),
                artist.casefold().strip(),
                f"{artist} - {title}".casefold().strip(),
                f"{title} - {artist}".casefold().strip(),
            }
            if payload_matches(labels):
                matched_paths.add(os.path.abspath(filepath))

        db_path = get_db_path()
        if os.path.isfile(db_path):
            try:
                root = ET.parse(db_path).getroot()
                drive = os.path.splitdrive(db_path)[0]
                for song in root.findall("Song"):
                    raw_path = song.get("FilePath", "")
                    if not raw_path:
                        continue
                    full_path = (
                        drive + raw_path
                        if os.name == "nt" and raw_path.startswith("\\")
                        else raw_path
                    )
                    if not os.path.isfile(full_path) or not full_path.lower().endswith(_LOCAL_AUDIO_SUFFIXES):
                        continue
                    tags = song.find("Tags")
                    title = str(tags.get("Title", "") if tags is not None else "")
                    artist = str(tags.get("Artist", "") if tags is not None else "")
                    labels = {
                        raw_path.casefold(),
                        full_path.casefold(),
                        os.path.basename(full_path).casefold(),
                        os.path.splitext(os.path.basename(full_path))[0].casefold(),
                        title.casefold().strip(),
                        artist.casefold().strip(),
                        f"{artist} - {title}".casefold().strip(),
                        f"{title} - {artist}".casefold().strip(),
                    }
                    if payload_matches(labels):
                        matched_paths.add(os.path.abspath(full_path))
            except (ET.ParseError, OSError, ValueError):
                pass

        if len(matched_paths) == 1:
            return next(iter(matched_paths))
        if len(matched_paths) > 1:
            raise ValueError(f"VirtualDJ drop matched multiple local files: {query}")
        return None

    def _poll_virtualdj_browser_drag(self):
        if os.name != "nt":
            return
        delay = 80
        try:
            if not self.root.winfo_exists():
                return
            user32 = ctypes.windll.user32
            pressed = bool(user32.GetAsyncKeyState(0x01) & 0x8000)
            cursor = wintypes.POINT()
            if not user32.GetCursorPos(ctypes.byref(cursor)):
                self.root.after(delay, self._poll_virtualdj_browser_drag)
                return
            root_x = self.root.winfo_rootx()
            root_y = self.root.winfo_rooty()
            root_width = self.root.winfo_width()
            root_height = self.root.winfo_height()
            inside_app = (
                root_x <= cursor.x <= root_x + root_width
                and root_y <= cursor.y <= root_y + root_height
            )
            now = time.monotonic()
            if pressed:
                if not inside_app and self._vdj_external_drag_started_at is None:
                    self._vdj_external_drag_started_at = now
                    self._vdj_external_drag_queue_count = len(self.stem_queue)
                self._vdj_external_drag_last_poll = now
            elif self._vdj_external_drag_started_at is not None:
                drag_duration = now - self._vdj_external_drag_started_at
                self._vdj_external_drag_started_at = None
                selected_tab = str(self.notebook.tab(self.notebook.select(), "text")).strip()
                if (
                    inside_app
                    and drag_duration >= 0.12
                    and selected_tab == "Local Stem Drop"
                    and len(self.stem_queue) == self._vdj_external_drag_queue_count
                    and is_virtualdj_running()
                ):
                    filepath = self._selected_virtualdj_browser_file()
                    if filepath is not None:
                        self.queue_dropped_stem_files([filepath])
                        self.log(
                            "Local Stem Drop captured a VirtualDJ browser drag: "
                            + os.path.basename(filepath)
                        )
        except (AttributeError, OSError, tk.TclError):
            pass
        try:
            self.root.after(delay, self._poll_virtualdj_browser_drag)
        except tk.TclError:
            return

    def _selected_virtualdj_browser_file(self):
        port = int(self.cfg.get("vdj_port", 80) or 80)
        token = str(self.cfg.get("vdj_bearer", "") or "")
        query = urllib.parse.urlencode({"script": 'get_browsed_song "fullpath"'})
        request = urllib.request.Request(f"http://127.0.0.1:{port}/query?{query}")
        if token:
            request.add_header("Authorization", "Bearer " + token)
        try:
            with urllib.request.urlopen(request, timeout=0.7) as response:
                filepath = response.read().decode("utf-8", errors="replace").strip()
        except (OSError, TimeoutError, ValueError, urllib.error.URLError, urllib.error.HTTPError):
            return None
        if not filepath or filepath.lower().startswith("error:"):
            return None
        filepath = os.path.normpath(filepath.strip("{}\"'"))
        if os.path.isfile(filepath) and filepath.lower().endswith(_LOCAL_AUDIO_SUFFIXES):
            return os.path.abspath(filepath)
        return None

    def queue_dropped_stem_files(self, drop_data):
        self.log(
            "Local Stem Drop payload: "
            + repr(str(drop_data))[:500]
        )
        payloads = _drop_payload_fragments(drop_data, self.root.tk.splitlist)
        added = 0
        rejected = []
        for payload in payloads:
            try:
                path = self._resolve_stem_drop_payload(payload)
            except ValueError as exc:
                rejected.append(str(exc))
                continue
            if path is not None:
                key = os.path.normcase(os.path.abspath(path))
                if not any(os.path.normcase(os.path.abspath(existing)) == key for existing in self.stem_queue):
                    self.stem_queue.append(os.path.abspath(path))
                    added += 1
            else:
                rejected.append(str(payload))
        if added == 0 and rejected:
            browser_file = self._selected_virtualdj_browser_file()
            if browser_file is not None:
                key = os.path.normcase(os.path.abspath(browser_file))
                if not any(os.path.normcase(os.path.abspath(existing)) == key for existing in self.stem_queue):
                    self.stem_queue.append(browser_file)
                    added = 1
                rejected.clear()
                self.log(
                    "Local Stem Drop resolved the VirtualDJ browser selection: "
                    + os.path.basename(browser_file)
                )
        self._refresh_stem_queue()
        if added:
            self.log(f"Stem queue: added {added} local audio file{'s' if added != 1 else ''}.")
        if rejected:
            preview = "; ".join(rejected[:2])
            suffix = f" (+{len(rejected) - 2} more)" if len(rejected) > 2 else ""
            self.log(f"Stem drop rejected {len(rejected)} non-local or unsupported item(s): {preview}{suffix}")
            self.status_var.set("Only readable local audio files can be extracted")

    def _refresh_stem_queue(self):
        count = len(self.stem_queue)
        self.stem_queue_var.set(f"{count} file{'s' if count != 1 else ''} queued" if count else "No files queued")

    def clear_stem_queue(self):
        self.stem_queue = []
        self._refresh_stem_queue()

    def start_stem_queue(self):
        if not self.stem_queue:
            messagebox.showinfo(
                "Local Stem Drop",
                "Drop or add one or more local audio files first.",
                parent=self.root,
            )
            return
        if not (self.stems_var.get() or self.mp3_stems_var.get()):
            messagebox.showerror("Local Stem Drop", "Enable VirtualDJ 5-Stem or 4-Stem MP3 output first.", parent=self.root)
            return
        output_dir = self.stem_output_dir_var.get().strip()
        if not output_dir:
            self.pick_stem_output_dir()
            output_dir = self.stem_output_dir_var.get().strip()
        if not output_dir:
            return
        os.makedirs(output_dir, exist_ok=True)
        self.cfg["stem_output_dir"] = output_dir
        self.cfg["export_stems"] = bool(self.stems_var.get())
        self.cfg["export_mp3_stems"] = bool(self.mp3_stems_var.get())
        save_config(self.cfg)
        queued = list(self.stem_queue)
        make_vdj = bool(self.stems_var.get())
        make_mp3 = bool(self.mp3_stems_var.get())
        overwrite = bool(self.ovr_var.get())
        self.stop_event.clear()
        self.sbtn.config(state="disabled")
        self.xbtn.config(state="normal")
        self.prog.config(maximum=max(1, len(queued)), value=0)
        self.status_var.set(f"Preparing {len(queued)} stem file{'s' if len(queued) != 1 else ''}…")
        threading.Thread(
            target=self._run_stem_queue,
            args=(queued, output_dir, make_vdj, make_mp3, overwrite),
            daemon=True,
        ).start()

    def _run_stem_queue(self, queued, output_dir, make_vdj, make_mp3, overwrite):
        completed = 0
        processed = 0
        try:
            self.log(f"Loading stem separation model for {len(queued)} file(s)…")
            _get_demucs_stem_model(COMPUTE_DEVICE)
            for filepath in queued:
                if self.stop_event.is_set():
                    break
                self.log(f"Extracting stems: {os.path.basename(filepath)}")
                try:
                    result = export_all_stems(
                        filepath,
                        make_vdj=make_vdj,
                        make_mp3=make_mp3,
                        device=COMPUTE_DEVICE,
                        overwrite=overwrite,
                        output_dir=output_dir,
                    )
                    completed += 1
                    self.log(f"  -> {os.path.basename(filepath)}: {result}")
                except Exception as exc:
                    self.log(f"  -> Stem extraction failed ({os.path.basename(filepath)}): {exc}")
                processed += 1
                self.root.after(0, lambda v=processed: (self.prog.config(value=v), self.set_progress_status(v, len(queued))))
        except Exception as exc:
            self.log(f"Stem separation model could not be started: {exc}")
        stopped = self.stop_event.is_set()
        self.root.after(
            0,
            lambda: (
                self.sbtn.config(state="normal"),
                self.xbtn.config(state="disabled"),
                self.status_var.set("Stem extraction stopped" if stopped else f"Stem extraction completed • {completed} of {len(queued)}"),
            ),
        )

    @staticmethod
    def _diagnostic_command(label, command):
        si = subprocess.STARTUPINFO() if os.name == "nt" else None
        if si:
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        try:
            result = subprocess.run(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, startupinfo=si, timeout=10, check=False,
            )
            first_line = next((line.strip() for line in result.stdout.splitlines() if line.strip()), "No version output")
            if result.returncode == 0:
                return {"check": label, "status": "PASS", "details": first_line}
            return {"check": label, "status": "FAIL", "details": f"Exit {result.returncode}: {first_line}"}
        except (OSError, subprocess.SubprocessError) as exc:
            return {"check": label, "status": "FAIL", "details": str(exc)}

    @staticmethod
    def _diagnostic_writable(path):
        if not path:
            return {"check": "Output permissions", "status": "WARN", "details": "No output folder configured"}
        path = os.path.abspath(path)
        if not os.path.isdir(path):
            return {"check": f"Write access: {path}", "status": "WARN", "details": "Folder does not exist"}
        probe_path = None
        try:
            with tempfile.NamedTemporaryFile(prefix="ai_autocue_probe_", dir=path, delete=False) as probe:
                probe.write(b"ok")
                probe_path = probe.name
            return {"check": f"Write access: {path}", "status": "PASS", "details": "Temporary file write succeeded"}
        except OSError as exc:
            return {"check": f"Write access: {path}", "status": "FAIL", "details": str(exc)}
        finally:
            if probe_path and os.path.exists(probe_path):
                try:
                    os.remove(probe_path)
                except OSError:
                    pass

    def _collect_diagnostics(self, output_paths):
        cache_stats = runtime_cache_stats()
        results = [{
            "check": "Platform", "status": "PASS",
            "details": f"{platform.system()} {platform.release()} · {platform.machine()} · Python {platform.python_version()} · UI scale {self.ui_scale:.2f}×",
        }, {
            "check": "Runtime caches", "status": "PASS",
            "details": (
                f"audio {cache_stats['audio_items']} item(s), {cache_stats['audio_bytes'] / (1024 * 1024):.1f} MiB / 512 MiB · "
                f"waveform {cache_stats['waveform_items']} item(s), {cache_stats['waveform_bytes'] / 1024:.1f} KiB / 4096 KiB"
            ),
        }, {
            "check": "Configuration storage", "status": "PASS", "details": f"Active config: {CONFIG_PATH}",
        }, {
            "check": "Job history storage", "status": "PASS", "details": f"Active job state: {JOB_STATE_PATH}",
        }, {
            "check": "Fallback data folder", "status": "PASS" if os.path.isdir(USER_DATA_DIRECTORY) else "WARN",
            "details": USER_DATA_DIRECTORY,
        }]
        vdj_state = self._virtualdj_runtime_state()
        if vdj_state["connected"]:
            vdj = {"check": "VirtualDJ Network Control", "status": "PASS", "details": f"Connected on port {self.cfg.get('vdj_port', 80)} · VirtualDJ {vdj_state['version']}"}
        elif vdj_state["running"]:
            vdj = {"check": "VirtualDJ Network Control", "status": "WARN", "details": "VirtualDJ is running, but Network Control did not answer on the configured port"}
        else:
            vdj = {"check": "VirtualDJ Network Control", "status": "WARN", "details": "VirtualDJ not detected; Cue Editor will be unavailable"}
        results.append(vdj)
        results.append(self._diagnostic_command("FFmpeg", [FFMPEG_BIN, "-version"]))
        ffprobe = _find_ffprobe()
        results.append(self._diagnostic_command("ffprobe", [ffprobe, "-version"]))
        mpv_result = self._diagnostic_command("mpv", [MPV_BIN, "--version"])
        if mpv_result["status"] == "FAIL" and MPV_BIN == "mpv":
            mpv_result["status"] = "WARN"
            mpv_result["details"] += " (standalone playback unavailable)"
        results.append(mpv_result)

        if torch.cuda.is_available():
            gpu_detail = f"CUDA {torch.version.cuda} · {torch.cuda.get_device_name(0)}"
            gpu_status = "PASS"
        elif _torch_dml is not None:
            gpu_detail = "DirectML available"
            gpu_status = "PASS"
        elif str(COMPUTE_DEVICE).casefold() == "onnx-dml":
            gpu_detail = COMPUTE_LABEL
            gpu_status = "PASS"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            gpu_detail = "Apple MPS available"
            gpu_status = "PASS"
        else:
            if getattr(sys, "frozen", False) and os.name == "nt":
                gpu_detail = f"Compact standalone build uses {COMPUTE_LABEL}; install.bat/run.bat uses NVIDIA CUDA when available"
            else:
                gpu_detail = f"No GPU backend active · using {COMPUTE_LABEL}"
            gpu_status = "WARN"
        results.append({"check": "Compute / GPU", "status": gpu_status, "details": gpu_detail})

        onnx_model_path = _turbo_model_path("turbo_cuenet.onnx")
        if IS_DIRECTML and not isinstance(COMPUTE_DEVICE, str):
            results.append({
                "check": "TurboCueNet DirectML",
                "status": "PASS",
                "details": f"PyTorch DirectML GPU model · {COMPUTE_LABEL}",
            })
        elif onnx_model_path:
            results.append({
                "check": "TurboCueNet ONNX",
                "status": "PASS",
                "details": f"Optimized CPU GRU path · {os.path.getsize(onnx_model_path) / (1024 * 1024):.1f} MB model",
            })
        model_paths = [
            os.path.join(getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__))), "turbo_cuenet.pt"),
            os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), "turbo_cuenet.pt"),
        ]
        model_path = next((path for path in model_paths if os.path.isfile(path)), None)
        if model_path:
            results.append({
                "check": "TurboCueNet model", "status": "PASS",
                "details": f"{model_path} · {os.path.getsize(model_path) / (1024 * 1024):.1f} MB",
            })
        else:
            results.append({"check": "TurboCueNet model", "status": "WARN", "details": "turbo_cuenet.pt missing; turbo-spectral fallback will be used"})

        for path in output_paths:
            results.append(self._diagnostic_writable(path))

        packages = (
            ("numpy", ("numpy",)), ("PyTorch", ("torch",)), ("torchaudio", ("torchaudio",)),
            ("all-in-one-infer", ("all-in-one-infer", "allin1-infer")), ("Demucs", ("demucs-infer", "demucs")),
            ("Mutagen", ("mutagen",)), ("SciPy", ("scipy",)), ("tkinterdnd2", ("tkinterdnd2",)),
            ("ONNX Runtime", ("onnxruntime", "onnxruntime-directml")), ("ONNX", ("onnx",)),
        )
        for label, candidates in packages:
            version = None
            used_name = ""
            for candidate in candidates:
                try:
                    version = importlib_metadata.version(candidate)
                    used_name = candidate
                    break
                except importlib_metadata.PackageNotFoundError:
                    continue
            if not version:
                for candidate in candidates:
                    try:
                        module = sys.modules.get(candidate)
                        if module is None:
                            module = __import__(candidate)
                        module_version = getattr(module, "__version__", "")
                        if module_version:
                            version = str(module_version)
                            used_name = candidate
                            break
                    except (ImportError, AttributeError, OSError):
                        continue
            if version:
                results.append({"check": f"Package: {label}", "status": "PASS", "details": f"{used_name} {version}"})
            else:
                optional = label in ("Demucs", "tkinterdnd2", "ONNX Runtime", "ONNX")
                results.append({"check": f"Package: {label}", "status": "WARN" if optional else "FAIL", "details": "Distribution metadata not found"})
        return results

    def run_diagnostics(self):
        self.diagnostics_run_btn.config(state="disabled")
        self.diagnostics_status_var.set("Running diagnostics…")
        output_paths = list(dict.fromkeys(filter(None, [
            os.path.dirname(CONFIG_PATH),
            self.stem_output_dir_var.get().strip(),
            tempfile.gettempdir(),
            os.path.dirname(self.path_var.get().strip()) if os.path.isfile(self.path_var.get().strip()) else self.path_var.get().strip(),
        ])))

        def run():
            try:
                results = self._collect_diagnostics(output_paths)
                self.root.after(0, lambda: self._display_diagnostics(results))
            except Exception as exc:
                results = [{"check": "Diagnostics", "status": "FAIL", "details": str(exc)}]
                self.root.after(0, lambda: self._display_diagnostics(results))
        threading.Thread(target=run, daemon=True).start()

    def _display_diagnostics(self, results):
        self.diagnostics_results = list(results)
        for item_id in self.diagnostics_tree.get_children():
            self.diagnostics_tree.delete(item_id)
        for result in self.diagnostics_results:
            status = str(result.get("status", "WARN")).upper()
            self.diagnostics_tree.insert("", "end", values=(result.get("check", ""), status, result.get("details", "")), tags=(status.lower(),))
        counts = {status: sum(item.get("status") == status for item in results) for status in ("PASS", "WARN", "FAIL")}
        self.diagnostics_status_var.set(f"PASS {counts['PASS']}  ·  WARN {counts['WARN']}  ·  FAIL {counts['FAIL']}")
        self.diagnostics_run_btn.config(state="normal")

    def diagnostic_report_text(self):
        if not self.diagnostics_results:
            return "Diagnostics have not run."
        lines = [
            "AI DJ Auto-Cue Diagnostic Report",
            f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
            "",
        ]
        for result in self.diagnostics_results:
            lines.append(f"[{result.get('status', 'WARN')}] {result.get('check', '')}")
            lines.append(f"  {result.get('details', '')}")
        lines.append("")
        lines.append("Credentials and access tokens are intentionally excluded.")
        return "\n".join(lines)

    def clear_caches(self):
        clear_runtime_caches()
        stats = runtime_cache_stats()
        self.status_var.set(
            f"Caches cleared · audio {stats['audio_items']} · waveforms {stats['waveform_items']}"
        )
        self.log("Runtime audio and waveform caches cleared; loaded AI/stem models were retained.")

    def copy_diagnostic_report(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.diagnostic_report_text())
        self.status_var.set("Diagnostic report copied")

    def export_diagnostic_report(self):
        if not self.diagnostics_results:
            messagebox.showinfo("Diagnostics", "Run diagnostics before exporting a report.", parent=self.root)
            return
        path = filedialog.asksaveasfilename(
            title="Export Diagnostic Report",
            defaultextension=".txt",
            filetypes=[("Text report", "*.txt")],
            initialfile=f"ai_autocue_diagnostics_{time.strftime('%Y%m%d_%H%M%S')}.txt",
        )
        if path:
            try:
                with open(path, "w", encoding="utf-8") as target:
                    target.write(self.diagnostic_report_text())
            except OSError as exc:
                messagebox.showerror("Export Diagnostic Report", str(exc), parent=self.root)
                return
            self.status_var.set(f"Diagnostic report saved: {os.path.basename(path)}")

    def pick_transition_track(self, side):
        path = filedialog.askopenfilename(filetypes=[("Audio", "*.mp3 *.flac *.aif *.aiff *.wav *.m4a *.aac *.ogg")])
        if path:
            variable = self.transition_a_var if side == "a" else self.transition_b_var
            variable.set(os.path.normpath(path))
            self.transition_live_var.set(False)
            self.transition_tracks[side] = self._load_transition_local_track(path)
            self._refresh_transition_waveforms()
            if {"a", "b"}.issubset(self.transition_tracks):
                self.root.after_idle(
                    lambda: self.open_dual_deck_player(embedded=True, quiet=True)
                )

    def _load_transition_local_track(self, filepath):
        metadata = get_audio_meta(filepath)
        loaded = read_vdj_section_track(filepath)
        existing_cues = list(loaded.get("cues", [])) if loaded else []
        cues = list(existing_cues)
        ai_cues = []
        existing = next((item for item in self.overlay_tracks if track_identity(item.get("filepath")) == track_identity(filepath)), None)
        if existing and existing.get("cues"):
            cues = list(existing["cues"])
        history = self.job_state.get("items", {}).get(self._result_key(filepath), {})
        if history.get("cues"):
            ai_cues = [tuple(cue) for cue in history["cues"]]
            cues = list(ai_cues)
        return {
            **metadata,
            "filepath": filepath,
            "cues": cues,
            "ai_cues": ai_cues,
            "existing_cues": existing_cues,
            "cue_slots": list(range(1, len(cues) + 1)),
        }

    def refresh_transition_tracks(self):
        if not self.transition_live_var.get():
            return
        self.transition_tracks.clear()
        active = self._active_section_overlays()
        if not active:
            self.transition_score_var.set("Enable Cue Editor + Sync VirtualDJ decks, then click Analyze")
            return
        states = []
        for _deck, overlay in active:
            for state in overlay.vdj_states:
                if not any(int(existing.get("deck", 0)) == int(state.get("deck", 0)) for existing in states):
                    states.append(state)
        for deck, side in ((1, "a"), (2, "b")):
            state = next((item for item in states if int(item.get("deck", 0)) == deck), None)
            track = state.get("track") if state else None
            if not track:
                continue
            self.transition_tracks[side] = dict(track)
            variable = self.transition_a_var if side == "a" else self.transition_b_var
            title = track.get("title") or os.path.basename(str(track.get("filepath", ""))) or str(track.get("filepath", ""))
            if track.get("artist"):
                title = f"{track['artist']} — {title}"
            variable.set(f"Deck {deck}: {title}")
        if {"a", "b"}.issubset(self.transition_tracks):
            self.root.after_idle(
                lambda: self.open_dual_deck_player(embedded=True, quiet=True)
            )
        self._refresh_transition_waveforms()

    def _transition_waveform_position(self, side):
        playback_state = self._transition_overlay_playback_state(side)
        return playback_state[0] if playback_state is not None else None

    def _transition_overlay_playback_state(self, side):
        player = getattr(self, "dual_deck_player", None)
        if player is None or not player.winfo_exists():
            return None
        engine = player.engines.get(side)
        if engine is None:
            return None
        expected = self.transition_tracks.get(side)
        loaded = getattr(player, f"track_{side}", None)
        if (
            expected is None
            or not isinstance(loaded, dict)
            or track_identity(expected.get("filepath")) != track_identity(loaded.get("filepath"))
        ):
            return None
        return engine.current_position(), bool(engine.playing), float(engine.speed)

    def _set_transition_waveform_style(self, _event=None):
        style = self.transition_waveform_style_var.get()
        for side in ("a", "b"):
            waveform = getattr(self, f"transition_waveform_{side}", None)
            if waveform is not None:
                waveform.set_waveform_style(style)

    def _refresh_transition_waveforms(self):
        for side in ("a", "b"):
            waveform = getattr(self, f"transition_waveform_{side}", None)
            if waveform is not None:
                waveform.set_track(self.transition_tracks.get(side))

    def _resolve_transition_side(self, side):
        if side in self.transition_tracks and self.transition_tracks[side]:
            return self.transition_tracks[side]
        filepath = (self.transition_a_var if side == "a" else self.transition_b_var).get().strip()
        if not filepath or not os.path.isfile(filepath):
            raise ValueError(f"Select a valid local Track {side.upper()} or enable VirtualDJ decks")
        track = self._load_transition_local_track(filepath)
        self.transition_tracks[side] = track
        return track

    def analyze_transition_pair(self):
        try:
            if self.transition_live_var.get():
                self.refresh_transition_tracks()
                if "a" not in self.transition_tracks or "b" not in self.transition_tracks:
                    raise ValueError("Load tracks on VirtualDJ Decks 1 and 2 first")
            track_a = self._resolve_transition_side("a")
            track_b = self._resolve_transition_side("b")
            if track_identity(track_a.get("filepath")) == track_identity(track_b.get("filepath")):
                raise ValueError("Choose two different tracks")
            analysis = analyze_transition(track_a, track_b)
        except (OSError, ValueError) as exc:
            self.transition_score_var.set(str(exc))
            self.transition_recommendation_var.set("Resolve the track selection and run analysis again.")
            return
        title_a = track_a.get("title") or os.path.basename(str(track_a.get("filepath", "")))
        title_b = track_b.get("title") or os.path.basename(str(track_b.get("filepath", "")))
        self.transition_score_var.set(
            f"Compatibility {analysis['score']:.0f}/100  ·  {analysis['tempo_note']}  ·  {analysis['key_note']}"
        )
        for item_id in self.transition_tree.get_children():
            self.transition_tree.delete(item_id)
        advice = "Phrase-match the downbeats"
        if analysis["bpm_score"] < 0.75:
            advice = "Adjust pitch or use a looped blend"
        elif analysis["key_score"] < 0.60:
            advice = "Use a quick mix, effect, or harmonic break"
        elif analysis["phrase_score"] >= 0.8:
            advice = "Strong phrase-aligned transition"
        for recommendation in analysis["recommendations"]:
            out_label = recommendation["out_label"]
            in_label = recommendation["in_label"]
            self.transition_tree.insert("", "end", values=(
                f"{out_label} · {self._format_duration(recommendation['out_time'])}",
                f"{in_label} · {self._format_duration(recommendation['in_time'])}",
                f"{recommendation['score']:.0f}%", advice,
            ))
        detail = f"A: {title_a}  →  B: {title_b}"
        if analysis["recommendations"]:
            best = max(analysis["recommendations"], key=lambda item: float(item.get("score", 0.0)))
            self.transition_recommendation_var.set(
                f"Recommended: {best['out_label']} {self._format_duration(best['out_time'])}"
                f" → {best['in_label']} {self._format_duration(best['in_time'])}"
                f" · {best['score']:.0f}% · {advice}"
            )
        else:
            self.transition_recommendation_var.set(
                "No valid cue pair was found. Use the track BPM/key score and preview a manual blend."
            )
        self.transition_detail_var.set(detail)
        self._refresh_transition_waveforms()
        self.root.after_idle(
            lambda: self.open_dual_deck_player(embedded=True, quiet=True)
        )

    def open_dual_deck_player(self, embedded=True, quiet=False):
        try:
            track_a = self._resolve_transition_side("a")
            track_b = self._resolve_transition_side("b")
            paths = (track_a.get("filepath"), track_b.get("filepath"))
            if not all(path and os.path.isfile(path) for path in paths):
                raise ValueError("Standalone dual-deck playback requires two readable local audio files")
            player = self.dual_deck_player
            if player is not None and player.winfo_exists():
                player_paths = (
                    player.track_a.get("filepath"),
                    player.track_b.get("filepath"),
                )
                if (
                    track_identity(player_paths[0]) == track_identity(paths[0])
                    and track_identity(player_paths[1]) == track_identity(paths[1])
                ):
                    player.update_deck_track("a", track_a)
                    player.update_deck_track("b", track_b)
                    if not player.embedded:
                        player.lift()
                    return
                player.close()
                self.root.after(
                    80,
                    lambda: self.open_dual_deck_player(
                        embedded=embedded,
                        quiet=quiet,
                    ),
                )
                return
            self.dual_deck_player = StandaloneDualDeckPlayer(
                self.root, dict(track_a), dict(track_b),
                lambda: setattr(self, "dual_deck_player", None),
                self.cfg.get("vdj_audio_device", ""),
                self.transition_dual_deck_host if embedded else None,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            if self.dual_deck_player is not None and self.dual_deck_player.winfo_exists():
                self.dual_deck_player.close()
            self.dual_deck_player = None
            if not quiet:
                messagebox.showerror("Standalone Dual-Deck Player", str(exc), parent=self.root)

    def open_transition_track(self, side):
        try:
            track = self._resolve_transition_side(side)
        except ValueError as exc:
            messagebox.showerror("Transition Assistant", str(exc), parent=self.root)
            return
        filepath = track.get("filepath", "")
        if not filepath or not os.path.isfile(filepath):
            messagebox.showinfo("Transition Assistant", "This track is from a VirtualDJ online library and can only be auditioned inside VirtualDJ.", parent=self.root)
            return
        self.open_cue_player(filepath, transition_side=side)

    def _workflow_presets(self):
        presets = {name: dict(values) for name, values in WORKFLOW_PRESETS.items()}
        saved = self.cfg.get("workflow_presets", {})
        if isinstance(saved, dict):
            for name, values in saved.items():
                if isinstance(name, str) and name.strip() and isinstance(values, dict):
                    presets[name.strip()] = dict(values)
        return presets

    @staticmethod
    def _probe_virtualdj_network(port, token):
        try:
            query = urllib.parse.urlencode({"script": "get_version"})
            request = urllib.request.Request(f"http://127.0.0.1:{int(port)}/query?{query}")
            if token:
                request.add_header("Authorization", "Bearer " + str(token))
            with urllib.request.urlopen(request, timeout=0.7) as response:
                result = response.read().decode("utf-8", errors="replace").strip()
            return (not result.lower().startswith("error:"), result)
        except (OSError, TimeoutError, ValueError, urllib.error.URLError, urllib.error.HTTPError):
            return False, ""

    def _virtualdj_runtime_state(self, port=None, token=None):
        try:
            port = int(port if port is not None else self.cfg.get("vdj_port", 80))
        except (TypeError, ValueError):
            port = 80
        token = str(token if token is not None else self.cfg.get("vdj_bearer", ""))
        connected, version = self._probe_virtualdj_network(port, token)
        return {"connected": connected, "running": is_virtualdj_running(), "version": version}

    def refresh_vdj_connection_status(self):
        if getattr(self, "vdj_health_checking", False):
            return
        self.vdj_health_checking = True

        def probe():
            state = self._virtualdj_runtime_state()

            def finish():
                self.vdj_health_checking = False
                if state["connected"]:
                    version = f" {state['version']}" if state["version"] else ""
                    self.vdj_connection_var.set(f"VirtualDJ{version} connected · direct DB writes blocked")
                elif state["running"]:
                    self.vdj_connection_var.set("VirtualDJ running · direct DB writes blocked")
                else:
                    self.vdj_connection_var.set("VirtualDJ offline · direct DB writes available")
                if self.vdj_health_after_id is not None:
                    try:
                        self.root.after_cancel(self.vdj_health_after_id)
                    except tk.TclError:
                        pass
                self.vdj_health_after_id = self.root.after(15000, self.refresh_vdj_connection_status)
            self.root.after(0, finish)

        threading.Thread(target=probe, daemon=True).start()

    def _direct_vdj_write_block_reason(self):
        state = self._virtualdj_runtime_state()
        if state["connected"]:
            return "VirtualDJ Network Control is connected. Close VirtualDJ or use Cue Editor to edit cues."
        if state["running"]:
            return "VirtualDJ is running. Close it before writing database.xml."
        return None

    def refresh_workflow_presets(self):
        names = list(self._workflow_presets().keys())
        if hasattr(self, "workflow_preset_box"):
            self.workflow_preset_box.configure(values=names)
            selected = self.workflow_preset_var.get()
            if selected not in names:
                self.workflow_preset_var.set(names[0] if names else "")

    def _capture_workflow_preset(self):
        try:
            max_minutes = max(0.0, float(self.max_min_var.get()))
        except ValueError:
            max_minutes = 10.0
        try:
            batch_size = max(1, min(32, int(self.batch_var.get())))
        except ValueError:
            batch_size = RECOMMENDED_BATCH
        num_workers = effective_worker_count(self.workers_var.get())
        return {
            "confidence": self.conf_var.get(),
            "max_minutes": max_minutes, "batch_size": batch_size, "num_workers": effective_worker_count(num_workers),
            "color_mode": self.color_mode_var.get(), "cue_template": self.cue_template_var.get(),
            "vdj": bool(self.vdj_var.get()), "serato": bool(self.ser_var.get()),
            "rekordbox": bool(self.rbx_var.get()), "stems": bool(self.stems_var.get()),
            "mp3_stems": bool(self.mp3_stems_var.get()), "review": bool(self.review_before_write_var.get()),
            "overlay": bool(self.overlay_var.get()), "sync": bool(self.vdj_overlay_sync_var.get()),
            "auto_turbo": bool(self.overlay_auto_turbo_var.get()), "overwrite": bool(self.ovr_var.get()),
            "overlay_decks": self.overlay_decks_var.get(), "overlay_layout": self.overlay_layout_var.get(),
            "waveform_style": self.overlay_waveform_style_var.get(), "readability_mode": self.overlay_readability_var.get(), "fps": self.overlay_fps_var.get(),
            "poll_hz": self.overlay_poll_hz_var.get(), "opacity": self.overlay_opacity_var.get(),
            "scale": self.overlay_scale_var.get(), "zoom": self.overlay_zoom_var.get(),
        }

    def apply_workflow_preset(self):
        name = self.workflow_preset_var.get()
        preset = self._workflow_presets().get(name)
        if preset is None:
            messagebox.showinfo("Workflow Preset", "Choose a saved workflow preset first.", parent=self.root)
            return
        overwrite = bool(preset.get("overwrite", False))
        if overwrite and not messagebox.askyesno(
            "Workflow Preset",
            f"The preset '{name}' enables overwrite mode. Apply it?",
            parent=self.root,
        ):
            return
        self.conf_var.set(str(preset.get("confidence", "turbo")))
        self.max_min_var.set(str(preset.get("max_minutes", 10)))
        if "batch_size" in preset:
            self.batch_var.set(str(preset["batch_size"]))
        elif self.conf_var.get() in ("strict", "balanced"):
            self.batch_var.set(str(min(RECOMMENDED_BATCH, 2)))
        else:
            self.batch_var.set(str(RECOMMENDED_BATCH))
        if "num_workers" in preset:
            self.workers_var.set(str(effective_worker_count(preset["num_workers"])))
        else:
            self.workers_var.set(str(effective_worker_count(RECOMMENDED_WORKERS)))
        self.color_mode_var.set(str(preset.get("color_mode", "section")))
        self.cue_template_var.set(str(preset.get("cue_template", "Open Format")))
        self.vdj_var.set(bool(preset.get("vdj", False)))
        self.ser_var.set(bool(preset.get("serato", False)))
        self.rbx_var.set(bool(preset.get("rekordbox", False)))
        self.stems_var.set(bool(preset.get("stems", False)))
        self.mp3_stems_var.set(bool(preset.get("mp3_stems", False)))
        self.review_before_write_var.set(bool(preset.get("review", False)))
        self.ovr_var.set(overwrite)
        self.vdj_overlay_sync_var.set(bool(preset.get("sync", False)))
        self.overlay_auto_turbo_var.set(bool(preset.get("auto_turbo", False)))
        if "overlay_decks" in preset:
            self.overlay_decks_var.set(str(preset["overlay_decks"]))
        if "overlay_layout" in preset:
            self.overlay_layout_var.set(str(preset["overlay_layout"]))
        if "waveform_style" in preset:
            self.overlay_waveform_style_var.set(str(preset["waveform_style"]))
        if "readability_mode" in preset:
            self.overlay_readability_var.set(str(preset["readability_mode"]))
        if "fps" in preset:
            self.overlay_fps_var.set(str(preset["fps"]))
        if "poll_hz" in preset:
            self.overlay_poll_hz_var.set(str(preset["poll_hz"]))
        if "opacity" in preset:
            self.overlay_opacity_var.set(float(preset["opacity"]))
        if "scale" in preset:
            self.overlay_scale_var.set(float(preset["scale"]))
        if "zoom" in preset:
            self.overlay_zoom_var.set(float(preset["zoom"]))
        preset_overlay = bool(preset.get("overlay", False))
        overlay_changed = preset_overlay != bool(self.overlay_var.get())
        self.overlay_var.set(preset_overlay)
        if overlay_changed or (preset_overlay and not self._active_section_overlays()):
            self.toggle_section_overlay()
        self.refresh_preview_bar()
        self.save_overlay_connection_settings()
        self.save_overlay_display_settings()
        self._apply_dependency_states()
        self.cfg.update({
            "selected_workflow_preset": name, "confidence": self.conf_var.get(), "cue_template": self.cue_template_var.get(),
            "max_minutes": float(self.max_min_var.get() or 0), "batch_size": int(self.batch_var.get()),
            "num_workers": int(self.workers_var.get()), "color_mode": self.color_mode_var.get(),
            "export_stems": self.stems_var.get(), "export_mp3_stems": self.mp3_stems_var.get(),
            "review_before_write": self.review_before_write_var.get(), "show_overlay": self.overlay_var.get(),
        })
        save_config(self.cfg)
        self.status_var.set(f"Applied workflow preset: {name}")

    def save_workflow_preset(self):
        name = simpledialog.askstring("Save Workflow Preset", "Preset name:", initialvalue=self.workflow_preset_var.get(), parent=self.root)
        if not name or not name.strip():
            return
        name = name.strip()
        if name in WORKFLOW_PRESETS:
            messagebox.showerror("Save Workflow Preset", "Built-in presets cannot be overwritten.", parent=self.root)
            return
        saved = self.cfg.get("workflow_presets")
        if not isinstance(saved, dict):
            saved = {}
            self.cfg["workflow_presets"] = saved
        if name in saved and not messagebox.askyesno("Save Workflow Preset", f"Replace the existing preset '{name}'?", parent=self.root):
            return
        saved[name] = self._capture_workflow_preset()
        self.cfg["selected_workflow_preset"] = name
        if not save_config(self.cfg, immediate=True):
            return
        self.workflow_preset_var.set(name)
        self.refresh_workflow_presets()
        self.status_var.set(f"Saved workflow preset: {name}")

    def delete_workflow_preset(self):
        name = self.workflow_preset_var.get()
        if name in WORKFLOW_PRESETS:
            messagebox.showinfo("Delete Workflow Preset", "Built-in presets cannot be deleted.", parent=self.root)
            return
        saved = self.cfg.get("workflow_presets")
        if not isinstance(saved, dict) or name not in saved:
            return
        if not messagebox.askyesno("Delete Workflow Preset", f"Delete '{name}'?", parent=self.root):
            return
        saved.pop(name, None)
        self.cfg["selected_workflow_preset"] = next(iter(WORKFLOW_PRESETS), "Turbo Review")
        if not save_config(self.cfg, immediate=True):
            return
        self.workflow_preset_var.set(self.cfg["selected_workflow_preset"])
        self.refresh_workflow_presets()
        self.status_var.set(f"Deleted workflow preset: {name}")

    def set_scan_preset(self, profile):
        self.conf_var.set(profile)
        if profile == "fast":
            self.batch_var.set(str(max(RECOMMENDED_BATCH, 1)))
            self.workers_var.set(str(effective_worker_count(max(RECOMMENDED_WORKERS, 2))))
        elif profile == "turbo":
            self.batch_var.set(str(max(4, RECOMMENDED_BATCH)))
            self.workers_var.set(str(effective_worker_count(max(RECOMMENDED_WORKERS, 1))))
        self.status_var.set(f"{profile.title()} preset selected")

    def clear_log(self):
        self.logbox.delete("1.0", "end")

    def copy_log(self):
        content = self.logbox.get("1.0", "end-1c")
        self.root.clipboard_clear()
        self.root.clipboard_append(content)
        self.status_var.set("Log copied")

    @staticmethod
    def _set_widget_tree_state(container, state, skip_text=None):
        for widget in container.winfo_children():
            try:
                widget_text = widget.cget("text")
            except (tk.TclError, AttributeError):
                widget_text = None
            if skip_text is not None and widget_text == skip_text:
                continue
            if isinstance(widget, (ttk.Entry, ttk.Combobox, ttk.Scale, ttk.Button, ttk.Checkbutton, ttk.Radiobutton)):
                try:
                    widget.state([state]) if state == "disabled" else widget.state(["!disabled"])
                except tk.TclError:
                    pass
            AutoCueApp._set_widget_tree_state(widget, state, skip_text)

    def _apply_dependency_states(self):
        active_overlay = True
        for container in self.overlay_display_containers:
            self._set_widget_tree_state(container, "!disabled" if active_overlay else "disabled")
        self._set_widget_tree_state(
            self.overlay_sync_container,
            "!disabled" if active_overlay and self.vdj_overlay_sync_var.get() else "disabled",
            "Sync VirtualDJ decks",
        )
        if self.training_mode_var is not None:
            self.training_genre_box.config(state="readonly" if self.training_mode_var.get() else "disabled")
        self._refresh_opacity_availability()

    def refresh_cue_library_swatches(self):
        if not hasattr(self, "cue_library_swatches_row"):
            return
        for button in getattr(self, "cue_library_swatches", {}).values():
            button.destroy()
        self.cue_library_swatches = {}
        for key, (label, color) in self.cfg.get("cues", DEFAULT_CUE_STYLES).items():
            clean_label = str(label).strip() or str(key).capitalize()
            clean_color = str(color).upper()
            button = ctk.CTkButton(
                self.cue_library_swatches_row,
                text="",
                width=26,
                height=24,
                corner_radius=10,
                border_width=1,
                border_color="#40516A",
                fg_color=clean_color,
                hover_color=_shade_hex(clean_color, -0.12),
                bg_color=THEME["card"],
                command=lambda library_key=key: self.open_cue_library_color(library_key),
            )
            button.pack(side="left", padx=(0, 5))
            Tooltip(button, f"Edit {clean_label} cue color")
            self.cue_library_swatches[key] = button

    def open_cue_library_color(self, key):
        def _after_save():
            self.refresh_cue_library_swatches()
            self.refresh_preview_bar()
            for _deck, overlay in self._active_section_overlays():
                overlay.apply_settings(self.cfg, restart=False)
            self.log("Saved custom cue labels and colors to config.json.")
        CueEditorDialog(self.root, self.cfg, _after_save, initial_key=key)

    def refresh_preview_bar(self):
        mode = self.color_mode_var.get()
        chips = []
        track_cues = []
        preview_track = getattr(self, "preview_track", None)
        if self.preview_engine is not None and (
            not isinstance(preview_track, dict)
            or os.path.normpath(str(preview_track.get("filepath", ""))) != os.path.normpath(self.preview_engine.filepath)
        ):
            self.preview_engine.close()
            self.preview_engine = None
            self.preview_cue_index = None
        if isinstance(preview_track, dict):
            track_cues = preview_track.get("ai_cues") or preview_track.get("cues") or []
        if track_cues:
            for idx, cue in enumerate(sorted(track_cues, key=lambda item: float(item[0]))):
                label = str(cue[1])
                key = cue_semantic_key(label, self.cfg["cues"])
                default_color = self.cfg["cues"].get(key, DEFAULT_CUE_STYLES.get(key, ["Cue", "#58A6FF"]))[1]
                cue_color = cue[2] if len(cue) > 2 and str(cue[2]).startswith("#") else default_color
                color = PAD_SLOT_COLORS[idx % len(PAD_SLOT_COLORS)] if mode == "slot" else cue_color
                rgb = _hex_to_rgb(color)
                dark_text = mode == "slot" and idx % len(PAD_SLOT_COLORS) in {0, 1, 5, 9, 10}
                dark_text = dark_text or (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]) >= 190
                cue_time = f"{max(0.0, float(cue[0])) // 60:.0f}:{max(0.0, float(cue[0])) % 60:04.1f}"
                chips.append((label, color, dark_text, cue_time))
        elif isinstance(preview_track, dict):
            track_name = os.path.basename(str(preview_track.get("filepath", ""))) or "Loaded track"
            chips.append((f"{track_name} · no cues yet", THEME["control"], False))
        else:
            sample_keys = ["trim", "verse", "chorus", "verse", "chorus", "buildup", "chorus", "outro"]
            for idx, key in enumerate(sample_keys):
                label, sec_col = self.cfg["cues"].get(key, DEFAULT_CUE_STYLES[key])
                col = PAD_SLOT_COLORS[idx] if mode == "slot" else sec_col
                if key == "trim":
                    chips.append((label, "#F5F7FA", True))
                elif mode == "slot" and idx in {1, 5, 9, 10}:
                    chips.append((label, col, True))
                else:
                    chips.append((label, col, False))
        for bar in (getattr(self, "preview_bar", None), getattr(self, "overlay_preview_bar", None)):
            if bar is not None:
                bar.set_chips(chips)
        for waveform in (
            getattr(self, "preview_waveform", None),
            getattr(self, "overlay_preview_waveform", None),
        ):
            if waveform is not None:
                waveform.set_track(preview_track)

    def open_cue_editor(self):
        def _after_save():
            self.refresh_preview_bar()
            for _deck, overlay in self._active_section_overlays():
                overlay.apply_settings(self.cfg, restart=False)
            self.log("Saved custom cue labels and colors to config.json.")
        CueEditorDialog(self.root, self.cfg, _after_save)

    def refresh_overlay_zoom_decks(self):
        try:
            deck_count = max(1, min(4, int(self.overlay_decks_var.get() or 2)))
        except ValueError:
            deck_count = max(1, min(4, int(self.cfg.get("vdj_deck_count", 2))))
        deck_values = [str(index) for index in range(1, deck_count + 1)]
        self.overlay_zoom_deck_box.configure(values=deck_values)
        if self.overlay_zoom_deck_var.get() not in deck_values:
            self.overlay_zoom_deck_var.set(str(self.deck_filter) if getattr(self, "deck_filter", None) in range(1, deck_count + 1) else "1")
            self.load_overlay_zoom()

    def save_overlay_connection_settings(self):
        try:
            port = max(1, min(65535, int(self.overlay_port_var.get().strip() or 80)))
        except ValueError:
            port = 80
        self.overlay_port_var.set(str(port))
        deck_count = max(1, min(4, int(self.overlay_decks_var.get() or 2)))
        self.cfg["vdj_sync_overlay"] = bool(self.vdj_overlay_sync_var.get())
        self.cfg["vdj_deck_count"] = deck_count
        self.cfg["vdj_layout"] = self.overlay_layout_var.get()
        self.cfg["vdj_port"] = port
        self.cfg["vdj_bearer"] = self.overlay_bearer_var.get()
        deck_values = [str(i) for i in range(1, deck_count + 1)]
        self.overlay_zoom_deck_box.configure(values=deck_values)
        if self.overlay_zoom_deck_var.get() not in deck_values:
            self.overlay_zoom_deck_var.set("1")
            self.load_overlay_zoom()
        if self.overlay_link_deck_scales_var.get():
            self.toggle_linked_deck_scales()
        save_config(self.cfg)
        self._apply_dependency_states()
        self.refresh_vdj_connection_status()
        if (
            str(self.notebook.tab(self.notebook.select(), "text")).strip() == "Cue Editor"
            and self._active_section_overlays()
        ):
            if not self._destroy_section_overlays():
                return
            self._ensure_cue_editor_players()
            if self.overlay_auto_turbo_var.get():
                self.root.after(500, self._trigger_auto_turbo_for_loaded_tracks)
        elif self.overlay_var.get() and self._active_section_overlays():
            if not self._destroy_section_overlays():
                return
            self.open_section_overlay()

    def save_overlay_display_settings(self, _value=None):
        auto_turbo_enabled = bool(self.overlay_auto_turbo_var.get())
        self.cfg["vdj_topmost"] = bool(self.overlay_topmost_var.get())
        self.cfg["vdj_opacity"] = max(55.0, min(100.0, float(self.overlay_opacity_var.get())))
        self.cfg["vdj_fps"] = 60 if int(self.overlay_fps_var.get()) >= 60 else 30
        self.cfg["vdj_poll_hz"] = max(30, min(60, int(self.overlay_poll_hz_var.get())))
        self.cfg["vdj_waveform_style"] = self.overlay_waveform_style_var.get()
        self.cfg["vdj_readability_mode"] = self.overlay_readability_var.get()
        self.cfg["vdj_snap_cue_edits"] = bool(self.overlay_snap_cues_var.get())
        self.cfg["vdj_auto_turbo"] = auto_turbo_enabled
        self.cfg["vdj_link_deck_scales"] = bool(self.overlay_link_deck_scales_var.get())
        self.cfg["vdj_beat_marks"] = bool(self.overlay_beat_marks_var.get())
        self.cfg["vdj_beat_line_weight"] = max(1, min(3, int(self.overlay_beat_weight_var.get())))
        save_config(self.cfg)
        for _deck, overlay in self._active_section_overlays():
            overlay.apply_settings(self.cfg, restart=False)
            if not getattr(overlay, "embedded", False):
                overlay.set_opacity(float(self.overlay_opacity_var.get()), save=False)
        if auto_turbo_enabled:
            self.root.after_idle(self._trigger_auto_turbo_for_loaded_tracks)

    def _trigger_auto_turbo_for_loaded_tracks(self):
        if not self.overlay_auto_turbo_var.get():
            return
        seen = set()
        for _key, overlay in self._active_section_overlays():
            for state in list(overlay.vdj_states):
                filepath = str(state.get("filepath", ""))
                track = state.get("track")
                if not filepath or not os.path.isfile(filepath):
                    continue
                identity = (
                    track_identity(filepath),
                    int(state.get("deck", 0)),
                )
                if identity in seen:
                    continue
                seen.add(identity)
                cues = list(track.get("cues", [])) if isinstance(track, dict) else []
                if cues:
                    continue
                self.handle_vdj_track_loaded(
                    int(state.get("deck", 0)),
                    filepath,
                    track,
                )

    def save_overlay_opacity(self, _value=None):
        if not self._cue_editor_has_popouts():
            return
        opacity = max(55.0, min(100.0, float(self.overlay_opacity_var.get())))
        self.overlay_opacity_var.set(opacity)
        self.overlay_opacity_label_var.set(f"{int(round(opacity))}%")
        levels = self.cfg.get("vdj_opacity_levels", {})
        if not isinstance(levels, dict):
            levels = {}
        target_decks = self._configured_deck_keys() if self.vdj_overlay_sync_var.get() or self.overlay_link_deck_scales_var.get() else [self.overlay_zoom_deck_var.get()]
        for deck_key in target_decks:
            levels[deck_key] = round(opacity, 1)
        self.cfg["vdj_opacity_levels"] = levels
        self.cfg["vdj_opacity"] = opacity
        save_config(self.cfg)
        for _deck, overlay in self._active_section_overlays():
            if not getattr(overlay, "embedded", False):
                overlay.set_opacity(opacity, save=False)
                overlay.deiconify()
                overlay.lift()
            else:
                overlay.apply_settings(self.cfg, restart=False)

    def load_overlay_zoom(self, _event=None):
        levels = self.cfg.get("vdj_zoom_levels", {})
        if not isinstance(levels, dict):
            levels = {}
        zoom = max(1.0, min(8.0, float(levels.get(self.overlay_zoom_deck_var.get(), 1.0))))
        self.overlay_zoom_var.set(zoom)
        self.overlay_zoom_text_var.set(f"{zoom:.2f}")
        scale_levels = self.cfg.get("vdj_scale_levels", {})
        if not isinstance(scale_levels, dict):
            scale_levels = {}
        scale = max(0.6, min(1.4, float(scale_levels.get(self.overlay_zoom_deck_var.get(), 1.0))))
        self.overlay_scale_var.set(scale)
        self.overlay_scale_text_var.set(f"{scale:.2f}")
        opacity_levels = self.cfg.get("vdj_opacity_levels", {})
        if not isinstance(opacity_levels, dict):
            opacity_levels = {}
        opacity = max(55.0, min(100.0, float(opacity_levels.get(self.overlay_zoom_deck_var.get(), self.cfg.get("vdj_opacity", 100.0)))))
        self.overlay_opacity_var.set(opacity)
        self.overlay_opacity_label_var.set(f"{int(round(opacity))}%")

    def _configured_deck_keys(self):
        try:
            deck_count = max(1, min(4, int(self.overlay_decks_var.get() or 2)))
        except ValueError:
            deck_count = max(1, min(4, int(self.cfg.get("vdj_deck_count", 2))))
        return [str(index) for index in range(1, deck_count + 1)]

    def _cue_editor_has_live_decks(self):
        return any(
            not overlay.player_mode
            for _key, overlay in self._active_section_overlays()
        )

    def toggle_linked_deck_scales(self):
        self.cfg["vdj_link_deck_scales"] = bool(self.overlay_link_deck_scales_var.get())
        if self.overlay_link_deck_scales_var.get():
            source = self.overlay_zoom_deck_var.get()
            zoom_levels = self.cfg.get("vdj_zoom_levels", {})
            scale_levels = self.cfg.get("vdj_scale_levels", {})
            opacity_levels = self.cfg.get("vdj_opacity_levels", {})
            if not isinstance(zoom_levels, dict):
                zoom_levels = {}
                self.cfg["vdj_zoom_levels"] = zoom_levels
            if not isinstance(scale_levels, dict):
                scale_levels = {}
                self.cfg["vdj_scale_levels"] = scale_levels
            if not isinstance(opacity_levels, dict):
                opacity_levels = {}
                self.cfg["vdj_opacity_levels"] = opacity_levels
            for deck_key in self._configured_deck_keys():
                zoom_levels[deck_key] = float(zoom_levels.get(source, self.overlay_zoom_var.get()))
                scale_levels[deck_key] = float(scale_levels.get(source, self.overlay_scale_var.get()))
                opacity_levels[deck_key] = float(opacity_levels.get(source, self.overlay_opacity_var.get()))
        save_config(self.cfg)
        for _deck, overlay in self._active_section_overlays():
            overlay.apply_settings(self.cfg, restart=False)

    def save_overlay_zoom(self, value=None):
        zoom = max(1.0, min(8.0, float(value if value is not None else self.overlay_zoom_var.get())))
        self.overlay_zoom_var.set(zoom)
        self.overlay_zoom_text_var.set(f"{zoom:.2f}")
        levels = self.cfg.get("vdj_zoom_levels", {})
        if not isinstance(levels, dict):
            levels = {}
        target_decks = (
            self._configured_deck_keys()
            if self._cue_editor_has_live_decks() or self.overlay_link_deck_scales_var.get()
            else [self.overlay_zoom_deck_var.get()]
        )
        for deck_key in target_decks:
            levels[deck_key] = round(zoom, 2)
        self.cfg["vdj_zoom_levels"] = levels
        save_config(self.cfg)
        for _deck, overlay in self._active_section_overlays():
            if overlay.player_mode and self.overlay_layout_var.get() == "Stacked":
                continue
            overlay.apply_settings(self.cfg, restart=False)

    def commit_overlay_zoom_text(self, _event=None):
        try:
            self.save_overlay_zoom(float(self.overlay_zoom_text_var.get().strip()))
        except ValueError:
            self.overlay_zoom_text_var.set(f"{self.overlay_zoom_var.get():.2f}")

    def save_overlay_scale(self, value=None):
        scale = max(0.6, min(1.4, float(value if value is not None else self.overlay_scale_var.get())))
        self.overlay_scale_var.set(scale)
        self.overlay_scale_text_var.set(f"{scale:.2f}")
        levels = self.cfg.get("vdj_scale_levels", {})
        if not isinstance(levels, dict):
            levels = {}
        target_decks = (
            self._configured_deck_keys()
            if self.overlay_link_deck_scales_var.get()
            else [self.overlay_zoom_deck_var.get()]
        )
        for deck_key in target_decks:
            levels[deck_key] = round(scale, 2)
        self.cfg["vdj_scale_levels"] = levels
        save_config(self.cfg)
        for _deck, overlay in self._active_section_overlays():
            overlay.apply_settings(self.cfg, restart=False)

    def commit_overlay_scale_text(self, _event=None):
        try:
            self.save_overlay_scale(float(self.overlay_scale_text_var.get().strip()))
        except ValueError:
            self.overlay_scale_text_var.set(f"{self.overlay_scale_var.get():.2f}")

    def select_overlay_track(self, _event=None):
        value = self.overlay_track_var.get()
        if ". " not in value:
            return
        try:
            index = int(value.split(". ", 1)[0]) - 1
        except ValueError:
            return
        for _deck, overlay in self._active_section_overlays():
            overlay.select_track(index)

    def refresh_overlay_track_choices(self):
        values = [f"{i + 1}. {os.path.basename(item['filepath'])}" for i, item in enumerate(self.overlay_tracks)]
        self.overlay_track_combo.configure(values=values)
        if values:
            self.overlay_track_var.set(values[-1])
        elif not self.overlay_track_var.get():
            self.overlay_track_var.set("No scanned tracks yet")

    def _active_section_overlays(self):
        self.section_overlays = [(deck, overlay) for deck, overlay in self.section_overlays if overlay.winfo_exists()]
        self.section_overlay = self.section_overlays[0][1] if self.section_overlays else None
        return self.section_overlays

    def _hide_cue_editor_popouts(self):
        overlays = [overlay for _key, overlay in self._active_section_overlays()]
        for child in self.root.winfo_children():
            if (
                isinstance(child, SectionBarOverlay)
                and child not in overlays
            ):
                overlays.append(child)
        for overlay in overlays:
            if not getattr(overlay, "embedded", False):
                try:
                    overlay.withdraw()
                except tk.TclError:
                    pass

    def _show_cue_editor_popouts(self):
        if (
            str(self.notebook.tab(self.notebook.select(), "text")).strip()
            != "Cue Editor"
        ):
            return
        for _key, overlay in self._active_section_overlays():
            if not getattr(overlay, "embedded", False):
                try:
                    overlay.deiconify()
                except tk.TclError:
                    pass

    def _cue_editor_has_popouts(self):
        if self.cue_editor_players_unlocked_var.get():
            return True
        return any(
            not getattr(overlay, "embedded", True)
            for _key, overlay in self._active_section_overlays()
            if getattr(overlay, "cue_editor_role", "")
        )

    def _refresh_opacity_availability(self):
        if not hasattr(self, "overlay_opacity_slider"):
            return
        enabled = self._cue_editor_has_popouts()
        self.overlay_opacity_slider.set_enabled(enabled)
        self.overlay_opacity_label.text_color = (
            "#FFFFFF" if enabled else THEME["muted"]
        )
        self.overlay_opacity_label._draw()

    def _start_cue_editor_player_resize(self, event):
        if self.cue_editor_players_unlocked_var.get():
            return
        self.cue_editor_player_drag_start = event.y_root

    def _resize_cue_editor_players(self, event):
        if self.cue_editor_players_unlocked_var.get():
            return
        height = max(1, self.cue_editor_player_workspace.winfo_height() - 8)
        relative_y = event.y_root - self.cue_editor_player_workspace.winfo_rooty()
        minimum = min(220, max(100, int(height / 2)))
        top = max(minimum, min(height - minimum, relative_y))
        bottom = max(minimum, height - top)
        self.cue_editor_player_workspace.rowconfigure(0, weight=max(1, int(top)))
        self.cue_editor_player_workspace.rowconfigure(2, weight=max(1, int(bottom)))

    def _cue_editor_player_closed(self, role):
        self.section_overlays = [
            (key, overlay)
            for key, overlay in self.section_overlays
            if key != role or not getattr(overlay, "winfo_exists", lambda: False)()
        ]
        self.section_overlay = self.section_overlays[0][1] if self.section_overlays else None
        self._refresh_opacity_availability()

    def _ensure_cue_editor_players(self):
        if (
            self.cue_editor_players_building
            or not self.notebook.select()
            or str(self.notebook.tab(self.notebook.select(), "text")).strip() != "Cue Editor"
        ):
            return
        self.cue_editor_players_building = True
        try:
            self._build_cue_editor_players()
        finally:
            self.cue_editor_players_building = False

    def _build_cue_editor_players(self):
        all_popped_out = bool(self.cue_editor_players_unlocked_var.get())
        side_by_side = self.overlay_layout_var.get() == "Side by side"
        self.standalone_player_card._title_label.configure(
            text="Deck A Cue Player" if side_by_side else "Standalone Cue Player"
        )
        self.live_player_card._title_label.configure(
            text="Deck B Cue Player" if side_by_side else "VirtualDJ Live Cue Player"
        )
        self.standalone_popout_check.configure(
            text="Pop Out Deck A" if side_by_side else "Pop Out Standalone Player"
        )
        active = self._active_section_overlays()
        active_roles = {
            getattr(overlay, "cue_editor_role", "")
            for _key, overlay in active
        }
        matching_mode = all(
            getattr(overlay, "embedded", False)
            == (
                not all_popped_out
                and not (
                    getattr(overlay, "cue_editor_role", "") == "standalone"
                    and self.overlay_player_mode_var.get()
                )
            )
            for _key, overlay in active
            if getattr(overlay, "cue_editor_role", "")
        )
        if {"standalone", "live"}.issubset(active_roles) and matching_mode:
            return
        if self.section_overlays and not self._destroy_section_overlays():
            return
        popout_geometries = {}
        if all_popped_out or self.overlay_player_mode_var.get():
            for role, card in (
                ("standalone", self.standalone_player_card),
                ("live", self.live_player_card),
            ):
                if not all_popped_out and role != "standalone":
                    continue
                card.update_idletasks()
                title_bar_height = 31 if os.name == "nt" else 24
                popout_geometries[role] = (
                    f"{max(560, card.winfo_width())}x"
                    f"{max(220, card.winfo_height() - title_bar_height)}+"
                    f"{card.winfo_rootx()}+{card.winfo_rooty()}"
                )
        role_settings = (
            (("standalone", False, 1), ("live", False, 2))
            if side_by_side
            else (("standalone", True, None), ("live", False, None))
        )
        for role, is_player, deck_filter in role_settings:
            cfg = dict(self.cfg)
            cfg["vdj_player_mode"] = is_player
            cfg["vdj_sync_overlay"] = not is_player
            overlay = SectionBarOverlay(
                self.root,
                self.overlay_tracks,
                lambda closed_role=role: self._cue_editor_player_closed(closed_role),
                cfg,
                deck_filter,
                self.handle_vdj_track_loaded,
                self.load_dropped_player_file,
                self.export_player_track,
                self.pending_result_cues_changed,
                player_mode_override=is_player,
                cue_editor_role=role,
                embed_container=(
                    None if (
                        all_popped_out
                        or (
                            role == "standalone"
                            and self.overlay_player_mode_var.get()
                        )
                    ) else (
                        self.standalone_player_container
                        if role == "standalone"
                        else self.live_player_container
                    )
                ),
            )
            self.section_overlays.append((role, overlay))
        self.section_overlay = self.section_overlays[0][1] if self.section_overlays else None
        if all_popped_out:
            self.cue_editor_player_workspace.pack_forget()
        for _key, overlay in self.section_overlays:
            if not getattr(overlay, "embedded", False):
                overlay.withdraw()
                overlay.attributes("-topmost", bool(self.cfg.get("vdj_topmost", True)))
                overlay.geometry(
                    popout_geometries.get(getattr(overlay, "cue_editor_role", ""), "980x280")
                )
                overlay.minsize(560, 220)
                overlay.configure(
                    highlightthickness=2,
                    highlightbackground="#315F96",
                    highlightcolor="#58A6FF",
                )
                overlay.update_idletasks()
                overlay.deiconify()
                overlay.lift()
        if not all_popped_out:
            if not self.cue_editor_player_workspace.winfo_manager():
                self.cue_editor_player_workspace.pack(fill="both", expand=True, pady=(0, 0))
        self._refresh_opacity_availability()
        if self.overlay_auto_turbo_var.get():
            self.root.after(250, self._trigger_auto_turbo_for_loaded_tracks)

    def _dock_cue_editor_players(self):
        return

    def toggle_cue_editor_player_lock(self):
        popped_out = bool(self.cue_editor_players_unlocked_var.get())
        if not popped_out:
            self.overlay_player_mode_var.set(False)
        self.cfg["cue_editor_players_unlocked"] = popped_out
        save_config(self.cfg)
        if self.section_overlays:
            self._destroy_section_overlays()
        self.root.after(40, self._ensure_cue_editor_players)
        if popped_out:
            self.status_var.set("Cue Editor players popped out; they can be moved freely")
        else:
            self.status_var.set("Cue Editor players docked")
        self._refresh_opacity_availability()

    def _destroy_cue_editor_role(self, role):
        match = next(
            (
                (key, overlay)
                for key, overlay in list(self.section_overlays)
                if getattr(overlay, "cue_editor_role", "") == role
                and overlay.winfo_exists()
            ),
            None,
        )
        if match is None:
            return False
        _key, overlay = match
        overlay.vdj_sync_stop.set()
        overlay.vdj_poll_generation += 1
        overlay._flush_player_cues_to_database()
        overlay._close_local_player()
        overlay.destroy()
        self.section_overlays = [
            item for item in self.section_overlays if item[1] is not overlay
        ]
        self.section_overlay = self.section_overlays[0][1] if self.section_overlays else None
        return True

    def _replace_cue_editor_role(self, role, popped_out, defer_after_destroy=True):
        side_by_side = self.overlay_layout_var.get() == "Side by side"
        if side_by_side:
            is_player = False
            deck_filter = 1 if role == "standalone" else 2
        else:
            is_player = role == "standalone"
            deck_filter = None
        card = self.standalone_player_card if is_player else self.live_player_card
        container = self.standalone_player_container if is_player else self.live_player_container
        card.update_idletasks()
        title_bar_height = 31 if os.name == "nt" else 24
        geometry = (
            f"{max(560, card.winfo_width())}x"
            f"{max(220, card.winfo_height() - title_bar_height)}+"
            f"{card.winfo_rootx()}+{card.winfo_rooty()}"
        )
        destroyed = self._destroy_cue_editor_role(role)
        if destroyed and defer_after_destroy:
            self.root.after(
                40,
                lambda: self._replace_cue_editor_role(
                    role, popped_out, defer_after_destroy=False
                ),
            )
            return
        if not destroyed and defer_after_destroy:
            self._ensure_cue_editor_players()
            return
        cfg = dict(self.cfg)
        cfg["vdj_player_mode"] = is_player
        cfg["vdj_sync_overlay"] = not is_player
        overlay = SectionBarOverlay(
            self.root,
            self.overlay_tracks,
            lambda closed_role=role: self._cue_editor_player_closed(closed_role),
            cfg,
            deck_filter=deck_filter,
            on_track_loaded=self.handle_vdj_track_loaded,
            on_files_dropped=self.load_dropped_player_file,
            on_player_export=self.export_player_track,
            on_cues_changed=self.pending_result_cues_changed,
            player_mode_override=is_player,
            cue_editor_role=role,
            embed_container=None if popped_out else container,
        )
        self.section_overlays.append((role, overlay))
        if popped_out:
            overlay.withdraw()
            overlay.attributes("-topmost", bool(self.cfg.get("vdj_topmost", True)))
            if is_player:
                overlay.minsize(1440, 280)
                set_window_geometry_safely(overlay, "1680x320")
            else:
                overlay.geometry(geometry)
                overlay.minsize(560, 220)
            overlay.configure(
                highlightthickness=2,
                highlightbackground="#315F96",
                highlightcolor="#58A6FF",
            )
            overlay.update_idletasks()
            overlay.deiconify()
            overlay.lift()
        self.section_overlay = self.section_overlays[0][1] if self.section_overlays else None
        self._refresh_opacity_availability()

    def toggle_standalone_player_popout(self):
        if not self._active_section_overlays():
            self._ensure_cue_editor_players()
        popped_out = bool(self.overlay_player_mode_var.get())
        self._replace_cue_editor_role("standalone", popped_out)
        self.status_var.set(
            "Standalone Cue Player popped out" if popped_out else "Standalone Cue Player docked"
        )
        self._refresh_opacity_availability()

    def open_selected_cue_player(self):
        if str(self.notebook.tab(self.notebook.select(), "text")).strip() == "Cue Editor":
            self.overlay_player_mode_var.set(True)
            current = next(
                (
                    overlay
                    for _key, overlay in self._active_section_overlays()
                    if getattr(overlay, "cue_editor_role", "") == "standalone"
                ),
                None,
            )
            if current is not None and not current.embedded:
                current.lift()
                return
            self._replace_cue_editor_role("standalone", True)
            self._refresh_opacity_availability()
            return
        self.open_cue_player()

    def _preview_overlay_position(self):
        if self.preview_engine is None:
            return None
        return self.preview_engine.current_position()

    def _preview_cues(self):
        track = getattr(self, "preview_track", None)
        if not isinstance(track, dict):
            return []
        return sorted(track.get("ai_cues") or track.get("cues") or [], key=lambda cue: float(cue[0]))

    def _ensure_preview_engine(self):
        track = getattr(self, "preview_track", None)
        if not isinstance(track, dict):
            self.status_var.set("Load a track in Cue & Section Preview first")
            return None
        filepath = str(track.get("filepath", ""))
        if not filepath or not os.path.isfile(filepath):
            self.status_var.set("The preview track is not a readable local audio file")
            return None
        if (
            self.preview_engine is None
            or self.preview_engine.filepath != os.path.normpath(filepath)
            or self.preview_engine.audio_device
        ):
            if self.preview_engine is not None:
                self.preview_engine.close()
            preview_volume = float(self.cfg.get("vdj_player_volume", 0.85))
            if preview_volume <= 0.0:
                preview_volume = 0.85
            self.preview_engine = StandaloneDeckEngine(
                filepath,
                volume=max(0.0, min(1.0, preview_volume)) * 100.0,
                audio_device="",
            )
            self.preview_cue_index = None
        return self.preview_engine

    def preview_cue_clicked(self, index, choose_color=True):
        try:
            cues = self._preview_cues()
            if not 0 <= index < len(cues):
                return

            cue = cues[index]
            chosen = None
            if choose_color:
                chosen = choose_rgb_color(self.root, initial=str(cue[2] if len(cue) > 2 else "#58A6FF"), title=f"Choose Color for {cue[1]}")
            if chosen:
                chosen = chosen.upper()
                track = getattr(self, "preview_track", None)
                if isinstance(track, dict):
                    for field in ("ai_cues", "cues"):
                        updated = []
                        for existing in sorted(track.get(field, []), key=lambda item: float(item[0])):
                            if len(existing) >= 3 and abs(float(existing[0]) - float(cue[0])) < 0.001:
                                updated.append((existing[0], existing[1], chosen))
                            else:
                                updated.append(tuple(existing))
                        track[field] = updated
                    overrides = list(track.get("cue_color_overrides", []))
                    if len(overrides) == len(cues):
                        overrides[index] = chosen
                        track["cue_color_overrides"] = overrides
                    track["cue_color_override_map"] = dict(track.get("cue_color_override_map", {}))
                    track["cue_color_override_map"][f"{float(cue[0]):.6f}|{str(cue[1]).casefold()}"] = chosen
                self.refresh_preview_bar()

            engine = self._ensure_preview_engine()
            if engine is None:
                return
            self.preview_cue_index = index
            position = float(cue[0])
            engine.seek(position)
            self.status_var.set(f"Preview cue: {cue[1]} at {int(position // 60)}:{position % 60:04.1f}")
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            self.status_var.set(f"Cue preview seek failed: {exc}")

    def control_preview_playback(self, action):
        try:
            if action in ("play_pause", "prev", "next"):
                engine = self._ensure_preview_engine()
                if engine is None:
                    return
                cues = self._preview_cues()
                if action == "play_pause":
                    if engine.playing:
                        engine.pause()
                        self.status_var.set("Cue preview paused")
                    else:
                        engine.play()
                        self.status_var.set("Playing loaded track in Cue & Section Preview")
                elif cues:
                    direction = -1 if action == "prev" else 1
                    if self.preview_cue_index is None:
                        index = 0
                    else:
                        index = self.preview_cue_index + direction
                    index = max(0, min(len(cues) - 1, index))
                    self.preview_cue_clicked(index, choose_color=False)
            elif action == "stop" and self.preview_engine is not None:
                if self.preview_engine.playing:
                    self.preview_engine.pause()
                self.preview_engine.seek(0.0)
                self.preview_cue_index = None
                self.status_var.set("Cue preview stopped")
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            self.status_var.set(f"Cue preview transport failed: {exc}")

    def close(self):
        if not self._destroy_section_overlays():
            return
        self.stop_event.set()
        self.watch_stop_event.set()
        self._save_main_geometry()
        self._remember_notebook_tab()
        flush_pending_json_writes()
        if self.dual_deck_player is not None and self.dual_deck_player.winfo_exists():
            self.dual_deck_player.close()
        if (
            getattr(self, "stem_mashup_page", None) is not None
            and self.stem_mashup_page.winfo_exists()
        ):
            self.stem_mashup_page.destroy()
        if self.preview_engine is not None:
            self.preview_engine.close()
        cleanup_mpv_processes()
        self.root.destroy()

    def _destroy_section_overlays(self):
        for _deck, overlay in list(self.section_overlays):
            if overlay.winfo_exists() and overlay.pending_cue_edits:
                choice = messagebox.askyesnocancel("Unsaved Cue Edits", "Save cue edits before closing the overlay?", parent=overlay)
                if choice is None:
                    return False
                if choice:
                    if not overlay.save_pending_cue_edits():
                        return False
                else:
                    overlay.revert_pending_cue_edits()
        for _deck, overlay in list(self.section_overlays):
            if overlay.winfo_exists():
                overlay.vdj_sync_stop.set()
                overlay.vdj_poll_generation += 1
                overlay._flush_player_cues_to_database()
                overlay._close_local_player()
                overlay.save_window_geometry()
                overlay.destroy()
        self.section_overlays = []
        self.section_overlay = None
        return True

    def open_section_overlay(self):
        if not self.overlay_var.get():
            self.overlay_var.set(True)
            self.cfg["show_overlay"] = True
            save_config(self.cfg)
        active = self._active_section_overlays()
        if active:
            for _deck, overlay in active:
                overlay.lift()
            return
        self.refresh_overlay_track_choices()
        deck_filters = [None] if self.cfg.get("vdj_player_mode", False) else (
            list(range(1, max(1, int(self.cfg.get("vdj_deck_count", 2))) + 1))
            if self.cfg.get("vdj_sync_overlay", False) and self.cfg.get("vdj_layout", "Stacked") == "Side by side"
            else [None]
        )
        for deck in deck_filters:
            overlay = SectionBarOverlay(
                self.root,
                self.overlay_tracks,
                lambda closed_deck=deck: self._section_overlay_closed(closed_deck),
                self.cfg,
                deck,
                self.handle_vdj_track_loaded,
                self.load_dropped_player_file,
                self.export_player_track,
                self.pending_result_cues_changed,
            )
            self.section_overlays.append((deck, overlay))
        self.section_overlay = self.section_overlays[0][1] if self.section_overlays else None

    def _section_overlay_closed(self, deck):
        self.section_overlays = [(current, overlay) for current, overlay in self.section_overlays if current != deck]
        self.section_overlay = self.section_overlays[0][1] if self.section_overlays else None
        if not self.section_overlays:
            self.overlay_var.set(False)
            self.cfg["show_overlay"] = False
            save_config(self.cfg)

    def save_player_volume(self, _value=None):
        volume = max(0.0, min(1.0, float(self.player_volume_var.get())))
        self.player_volume_var.set(volume)
        self.player_volume_label_var.set(f"{int(round(volume * 100))}%")
        self.cfg["vdj_player_volume"] = round(volume, 3)
        save_config(self.cfg)
        for _deck, overlay in self._active_section_overlays():
            if overlay.player_mode:
                overlay.local_player_volume = volume
                if hasattr(overlay, "player_volume_var"):
                    overlay.player_volume_var.set(volume)
                    overlay.player_volume_label_var.set(f"{int(round(volume * 100))}%")
                if overlay.local_player_io is not None:
                    overlay._mpv_command("set_property", "volume", int(round(volume * 100.0)))

    def toggle_master_mute(self):
        self.master_muted = not self.master_muted
        self.cfg["vdj_player_muted"] = self.master_muted
        save_config(self.cfg, immediate=True)
        self.master_mute_btn.configure(
            image=_ui_control_icon("speaker_muted" if self.master_muted else "speaker")
        )
        for _deck, overlay in self._active_section_overlays():
            if not overlay.player_mode:
                continue
            overlay.local_player_muted = self.master_muted
            if overlay.local_player_io is not None:
                overlay._mpv_command("set_property", "mute", self.master_muted)

    def refresh_audio_output_devices(self):
        current_id = str(self.cfg.get("vdj_audio_device", ""))
        options = _audio_output_options()
        labels = []
        self.audio_output_device_map = {}
        for device_id, label in options:
            labels.append(label)
            self.audio_output_device_map[label] = device_id
        selected = next((label for device_id, label in options if device_id == current_id), labels[0] if labels else _audio_output_label())
        if selected not in labels:
            selected = _audio_output_label()
            labels.insert(0, selected)
            self.audio_output_device_map[selected] = current_id
        self.audio_output_combo.configure(values=labels)
        self.audio_output_device_var.set(selected)

    def select_audio_output_device(self, _event=None):
        label = self.audio_output_device_var.get()
        device_id = str(self.audio_output_device_map.get(label, ""))
        self.cfg["vdj_audio_device"] = device_id
        save_config(self.cfg, immediate=True)
        mpv_device = device_id or "auto"
        for _deck, overlay in self._active_section_overlays():
            if not overlay.player_mode:
                continue
            overlay.local_player_audio_device = device_id
            if overlay.local_player_io is not None:
                overlay._mpv_command("set_property", "audio-device", mpv_device)
        if self.dual_deck_player is not None and self.dual_deck_player.winfo_exists():
            self.dual_deck_player.audio_device = device_id
            for engine in self.dual_deck_player.engines.values():
                engine.audio_device = device_id
                if engine.ipc_io is not None:
                    engine.command("set_property", "audio-device", mpv_device)
        self.status_var.set(f"Audio output: {label}")

    def toggle_player_mode(self):
        self.cfg["vdj_player_mode"] = bool(self.overlay_player_mode_var.get())
        save_config(self.cfg)
        if self._active_section_overlays():
            if not self._destroy_section_overlays():
                self.overlay_player_mode_var.set(not self.overlay_player_mode_var.get())
                return
            self.open_section_overlay()
        elif self.overlay_player_mode_var.get():
            selected_path = self.path_var.get().strip()
            if selected_path and os.path.isfile(selected_path):
                self.open_cue_player(selected_path)
            else:
                self.status_var.set("Select or load a track before opening standalone player mode")

    def export_player_track(self, track):
        filepath = str(track.get("filepath", ""))
        if not filepath:
            return
        cues = list(self.overlay_cues_for_export(track))
        exported = []
        if self.ser_var.get() and filepath.lower().endswith((".mp3", ".flac", ".aif", ".aiff")):
            write_serato_cues(filepath, cues)
            exported.append("Serato")
        if self.rbx_var.get():
            metadata = get_audio_meta(filepath)
            output_path = os.path.join(os.path.dirname(os.path.abspath(filepath)), "ai_autocue_rekordbox.xml")
            output_tracks = self.player_rekordbox_tracks.setdefault(output_path, {})
            output_tracks[os.path.normcase(os.path.abspath(filepath))] = {
                "filepath": filepath,
                "title": metadata.get("title", ""),
                "artist": metadata.get("artist", ""),
                "duration": float(track.get("duration", 0.0) or metadata.get("duration", 0.0)),
                "bpm": float(track.get("bpm", 0.0) or metadata.get("bpm", 0.0)),
                "grid_anchor": track.get("grid_anchor", metadata.get("grid_anchor")),
                "cues": cues,
            }
            write_rekordbox_xml(output_path, list(output_tracks.values()))
            exported.append("rekordbox")
        if exported:
            self.log(f"Player cues exported to {' + '.join(exported)}: {os.path.basename(filepath)}")

    @staticmethod
    def overlay_cues_for_export(track):
        return sorted(track.get("cues", []), key=lambda item: float(item[0]))

    def load_dropped_player_file(self, drop_data):
        try:
            paths = list(self.root.tk.splitlist(drop_data))
        except (tk.TclError, TypeError, ValueError):
            paths = [str(drop_data).strip("{}")]
        supported = (".mp3", ".flac", ".aif", ".aiff", ".wav", ".m4a", ".aac", ".ogg")
        filepath = next((str(path) for path in paths if os.path.isfile(str(path)) and str(path).lower().endswith(supported)), None)
        if filepath is None:
            messagebox.showinfo("Cue Player", "Drop one supported audio file.", parent=self.root)
            return
        self.open_cue_player(filepath)

    def _hydrate_player_cue_sources(self, track, filepath):
        filepath = os.path.normpath(str(filepath))
        db_track = read_vdj_section_track(filepath) if os.path.isfile(filepath) else None
        if db_track is not None:
            track["existing_cues"] = list(db_track.get("cues", []))
            if not track.get("cues"):
                track["cues"] = list(track["existing_cues"])
        else:
            track["existing_cues"] = list(track.get("existing_cues", []))

        history = self.job_state.get("items", {}).get(self._result_key(filepath), {})
        if history.get("cues"):
            track["ai_cues"] = [tuple(cue) for cue in history["cues"]]
            if not track.get("cues"):
                track["cues"] = list(track["ai_cues"])
        elif "ai_cues" not in track:
            track["ai_cues"] = []
        return track

    def open_cue_player(self, filepath=None, transition_side=None):
        if MPV_BIN == "mpv" and shutil.which("mpv") is None:
            messagebox.showerror("Cue Player Unavailable", "Install mpv to use standalone audio playback.", parent=self.root)
            return
        selected_path = filepath or self.path_var.get().strip()
        player_track = None
        if os.path.isfile(selected_path):
            self.path_var.set(selected_path)
            key = os.path.normcase(os.path.abspath(selected_path))
            existing = next((item for item in self.overlay_tracks if os.path.normcase(os.path.abspath(item["filepath"])) == key), None)
            if existing is not None:
                self.overlay_tracks.remove(existing)
                self.overlay_tracks.append(existing)
                player_track = existing
            else:
                loaded = read_vdj_section_track(selected_path)
                if loaded is None:
                    metadata = get_audio_meta(selected_path)
                    loaded = {
                        "filepath": selected_path,
                        "cues": [],
                        "duration": float(metadata.get("duration", 0.0)),
                        "bpm": float(metadata.get("bpm", 0.0)),
                        "grid_anchor": metadata.get("grid_anchor"),
                    }
                history = self.job_state.get("items", {}).get(self._result_key(selected_path), {})
                if history.get("cues"):
                    loaded["ai_cues"] = [tuple(cue) for cue in history["cues"]]
                    if not loaded.get("cues"):
                        loaded["cues"] = [tuple(cue) for cue in loaded["ai_cues"]]
                    loaded.setdefault("existing_cues", list(read_vdj_section_track(selected_path).get("cues", [])) if os.path.isfile(selected_path) and read_vdj_section_track(selected_path) else [])
                else:
                    loaded.setdefault("existing_cues", list(loaded.get("cues", [])) if read_vdj_section_track(selected_path) else [])
                self.overlay_tracks.append(loaded)
                player_track = loaded
            self._hydrate_player_cue_sources(player_track, selected_path)
            self.refresh_overlay_track_choices()
            self.overlay_track_var.set(f"{len(self.overlay_tracks)}. {os.path.basename(selected_path)}")
            self.preview_track = player_track
            self.refresh_preview_bar()
        if not self.overlay_tracks:
            messagebox.showinfo("Cue Player", "Choose an audio file or scan a track first.", parent=self.root)
            return
        self.overlay_player_mode_var.set(True)
        self.cfg["vdj_player_mode"] = True
        self.cfg["show_overlay"] = True
        self.overlay_var.set(True)
        save_config(self.cfg)
        transition_role = (
            f"transition-{str(transition_side).lower()}"
            if transition_side in ("a", "b")
            else None
        )
        if transition_role is None:
            if not self._destroy_section_overlays():
                self.overlay_player_mode_var.set(False)
                self.cfg["vdj_player_mode"] = False
                save_config(self.cfg)
                return
            self.open_section_overlay()
        else:
            active = self._active_section_overlays()
            target = next(
                (
                    overlay
                    for key, overlay in active
                    if key == transition_role and overlay.winfo_exists()
                ),
                None,
            )
            if target is None:
                target = SectionBarOverlay(
                    self.root,
                    self.overlay_tracks,
                    lambda closed_role=transition_role: self._section_overlay_closed(closed_role),
                    self.cfg,
                    None,
                    self.handle_vdj_track_loaded,
                    self.load_dropped_player_file,
                    self.export_player_track,
                    self.pending_result_cues_changed,
                    player_mode_override=True,
                    cue_editor_role=transition_role,
                    external_playback_state_provider=(
                        lambda side=transition_side: self._transition_overlay_playback_state(side)
                    ),
                )
                self.section_overlays.append((transition_role, target))
                target.title(f"AI DJ Deck {str(transition_side).upper()} Cue Player")
                target.update_idletasks()
                screen_width = max(1440, self.root.winfo_screenwidth())
                screen_height = max(740, self.root.winfo_screenheight())
                width = min(1680, max(1440, screen_width - 30))
                x = max(0, (screen_width - width) // 2)
                y = 45 if transition_side == "a" else min(screen_height - 335, 385)
                target.geometry(f"{width}x320+{x}+{max(20, y)}")
                target.lift()
            else:
                target.tracks = list(self.overlay_tracks)
                target._refresh_selector()
                target.external_playback_state_provider = (
                    lambda side=transition_side: self._transition_overlay_playback_state(side)
                )
                target.deiconify()
                target.lift()
            self.section_overlay = self.section_overlays[0][1] if self.section_overlays else None
        if player_track is not None:
            track_key = os.path.normcase(os.path.abspath(player_track["filepath"]))
            for key, overlay in self._active_section_overlays():
                if transition_role is not None and key != transition_role:
                    continue
                index = next(
                    (
                        item_index
                        for item_index, item in enumerate(overlay.tracks)
                        if os.path.normcase(os.path.abspath(str(item.get("filepath", "")))) == track_key
                    ),
                    None,
                )
                if index is not None:
                    overlay.select_track(index)
            if self.overlay_auto_turbo_var.get():
                self.root.after(
                    150,
                    lambda path=selected_path, track=player_track:
                    self.handle_vdj_track_loaded(1, path, track),
                )

    def toggle_section_overlay(self):
        if self.overlay_var.get():
            self.open_section_overlay()
        elif not self._destroy_section_overlays():
            self.overlay_var.set(True)
            return
        self.cfg["show_overlay"] = bool(self.overlay_var.get())
        save_config(self.cfg)
        self._apply_dependency_states()

    def publish_overlay_track(self, filepath, cues, duration, bpm=0.0, grid_anchor=None, cue_slots=None, genre="", cue_confidences=None, cue_confidence_sources=None):
        track = {
            "filepath": filepath,
            "cues": list(cues),
            "duration": float(duration),
            "bpm": float(bpm or 0.0),
            "grid_anchor": grid_anchor,
            "genre": genre,
        }
        if cue_slots is not None and len(cue_slots) == len(track["cues"]):
            track["cue_slots"] = list(cue_slots)
        track["ai_cues"] = [tuple(cue) for cue in track["cues"]]
        existing_track = read_vdj_section_track(filepath) if os.path.isfile(filepath) else None
        if existing_track is not None:
            track["existing_cues"] = list(existing_track.get("cues", []))
        if cue_confidences is not None and len(cue_confidences) == len(track["cues"]):
            track["cue_confidences"] = list(cue_confidences)
        if cue_confidence_sources is not None and len(cue_confidence_sources) == len(track["cues"]):
            track["cue_confidence_sources"] = list(cue_confidence_sources)
        existing = next((i for i, item in enumerate(self.overlay_tracks) if item["filepath"] == filepath), None)
        if existing is None:
            self.overlay_tracks.append(track)
        else:
            self.overlay_tracks[existing] = track
        self.refresh_overlay_track_choices()
        track_key = os.path.normcase(os.path.abspath(filepath))
        for _deck, overlay in self._active_section_overlays():
            overlay.add_track(track)
            for state in overlay.vdj_states:
                if os.path.normcase(os.path.abspath(str(state.get("filepath", "")))) != track_key:
                    continue
                active_deck = int(state.get("deck", 0))
                state["track"] = track
                overlay._queue_cue_sync(active_deck, track, clear=True, defer=False)
                for retry_delay in (750, 1800):
                    overlay.after(
                        retry_delay,
                        lambda target_overlay=overlay, target_deck=active_deck,
                        target_key=track_key, target_track=track:
                        self._retry_auto_turbo_cues(target_overlay, target_deck, target_key, target_track, clear=True),
                    )

    def _retry_auto_turbo_cues(self, overlay, deck, filepath_key, track, clear=False):
        if not overlay.winfo_exists():
            return
        state = next((item for item in overlay.vdj_states if item.get("deck") == deck), None)
        if state is None:
            return
        current_key = os.path.normcase(os.path.abspath(str(state.get("filepath", ""))))
        if current_key != filepath_key:
            return
        state["track"] = track
        overlay._queue_cue_sync(deck, track, clear=clear, defer=False)

    def handle_vdj_track_loaded(self, deck, filepath, loaded_track=None):
        if self.transition_live_var.get() and loaded_track is not None and deck in (1, 2):
            side = "a" if deck == 1 else "b"
            self.transition_tracks[side] = dict(loaded_track)
            variable = self.transition_a_var if side == "a" else self.transition_b_var
            title = loaded_track.get("title") or os.path.basename(filepath) or filepath
            if loaded_track.get("artist"):
                title = f"{loaded_track['artist']} — {title}"
            variable.set(f"Deck {deck}: {title}")
            if "a" in self.transition_tracks and "b" in self.transition_tracks:
                self.analyze_transition_pair()
            self._refresh_transition_waveforms()
        if not self.overlay_auto_turbo_var.get() or not filepath or not os.path.isfile(filepath):
            return
        key = os.path.normcase(os.path.abspath(filepath))
        loaded_cues = list(loaded_track.get("cues", [])) if isinstance(loaded_track, dict) else []
        source_has_cues = bool((loaded_track or {}).get("vdj_source_has_cues", loaded_cues))
        auto_generated = self.cfg.get("vdj_auto_generated", {})
        is_auto_generated = isinstance(auto_generated, dict) and any(
            os.path.normcase(os.path.abspath(str(saved_path))) == key
            for saved_path in auto_generated
        )
        overwrite_existing = bool(self.ovr_var.get())
        if is_auto_generated and loaded_cues and not overwrite_existing:
            for _overlay_deck, overlay in self._active_section_overlays():
                state = next((item for item in overlay.vdj_states if item.get("deck") == deck), None)
                if state is not None and os.path.normcase(os.path.abspath(str(state.get("filepath", "")))) == key:
                    overlay._queue_cue_sync(deck, loaded_track, clear=True, defer=False)
                    for retry_delay in (750, 1800):
                        overlay.after(
                            retry_delay,
                            lambda target_overlay=overlay, target_deck=deck,
                            target_key=key, target_track=loaded_track:
                            self._retry_auto_turbo_cues(target_overlay, target_deck, target_key, target_track, clear=True),
                        )
            return
        existing_cues = loaded_cues if source_has_cues else []
        if existing_cues and not overwrite_existing and len(existing_cues) >= 12:
            return
        if not source_has_cues:
            for _overlay_deck, overlay in self._active_section_overlays():
                state = next((item for item in overlay.vdj_states if item.get("deck") == deck), None)
                if state is not None and os.path.normcase(os.path.abspath(str(state.get("filepath", "")))) == key:
                    overlay._queue_cue_sync(deck, {"cues": []}, clear=True, defer=False)
        if key in self.auto_turbo_inflight:
            return
        try:
            max_minutes = max(0.0, float(self.max_min_var.get().strip() or 0))
        except (ValueError, tk.TclError):
            max_minutes = float(self.cfg.get("max_minutes", 10.0) or 0.0)

        bpm = float((loaded_track or {}).get("bpm", 0.0) or 0.0)
        grid_anchor = (loaded_track or {}).get("grid_anchor")
        genre = (loaded_track or {}).get("genre", "")
        self.auto_turbo_inflight.add(key)
        scan_message = f"Auto Turbo: scanning {os.path.basename(filepath)}"
        self.log(f"Auto Turbo: scanning newly loaded uncued track on Deck {deck}: {os.path.basename(filepath)}")
        for _overlay_deck, overlay in self._active_section_overlays():
            overlay.draw_status(scan_message)

        def publish(cues, duration, cue_slots=None):
            track = {
                "filepath": filepath,
                "cues": cues,
                "duration": duration,
                "bpm": bpm,
                "grid_anchor": grid_anchor,
                "genre": genre,
            }
            if cue_slots is not None:
                track["cue_slots"] = list(cue_slots)
            existing_vdj = read_vdj_section_track(filepath) if os.path.isfile(filepath) else (loaded_track or {})
            if isinstance(existing_vdj, dict):
                track["existing_cues"] = list(existing_vdj.get("existing_cues", existing_vdj.get("cues", [])))
            track["ai_cues"] = list(cues)
            self.publish_overlay_track(filepath, cues, duration, bpm, grid_anchor, cue_slots, genre)
            auto_generated = self.cfg.get("vdj_auto_generated")
            if not isinstance(auto_generated, dict):
                auto_generated = {}
                self.cfg["vdj_auto_generated"] = auto_generated
            auto_generated[str(filepath)] = True
            save_config(self.cfg)
            synced_decks = []
            for _overlay_deck, overlay in self._active_section_overlays():
                for state in overlay.vdj_states:
                    if os.path.normcase(os.path.abspath(str(state.get("filepath", "")))) != key:
                        continue
                    active_deck = int(state.get("deck", 0))
                    if active_deck in synced_decks:
                        continue
                    state["track"] = track
                    overlay._queue_cue_sync(active_deck, track, clear=False, defer=False)
                    for retry_delay in (750, 1800):
                        overlay.after(
                            retry_delay,
                            lambda target_overlay=overlay, target_deck=active_deck,
                            target_key=key, target_track=track:
                            self._retry_auto_turbo_cues(target_overlay, target_deck, target_key, target_track),
                        )
                    synced_decks.append(active_deck)
            deck_label = ", ".join(str(item) for item in synced_decks) or str(deck)
            self.log(f"Auto Turbo: Deck {deck_label} received {len(cues)} cues for {os.path.basename(filepath)}")
            for _overlay_deck, overlay in self._active_section_overlays():
                overlay.draw_status(f"Auto Turbo: {len(cues)} cues loaded")

        def run():
            try:
                metadata = get_audio_meta(filepath)
                duration = float(metadata.get("duration", 0.0) or (loaded_track or {}).get("duration", 0.0) or 0.0)
                if max_minutes > 0 and duration > max_minutes * 60.0:
                    message = f"Auto Turbo: skipped {os.path.basename(filepath)} ({duration / 60.0:.1f} min exceeds limit)"
                    self.log(message)
                    self.root.after(0, lambda: [
                        overlay.draw_status(message)
                        for _key, overlay in self._active_section_overlays()
                    ])
                    return
                result, audio_cache = turbo_analyze_track(filepath, device=COMPUTE_DEVICE, bpm=bpm, grid_anchor=grid_anchor, genre=genre)
                if result is None or not result.segments:
                    raise RuntimeError("Turbo returned no segments")
                if duration <= 0 and audio_cache is not None:
                    wav, sr = audio_cache
                    duration = float(wav.shape[-1]) / float(sr)
                raw_generated_cues = list(
                    refine_labels(result.segments, self.cfg["cues"], "turbo")
                )
                if not raw_generated_cues:
                    raise RuntimeError("Turbo returned no cue points")
                generated_cues = apply_cue_placement_template(
                    raw_generated_cues,
                    self.cue_template_var.get(),
                    self.cfg["cues"],
                )
                if not generated_cues:
                    generated_cues = raw_generated_cues
                if existing_cues and not overwrite_existing:
                    raw_slots = (loaded_track or {}).get("cue_slots")
                    if not isinstance(raw_slots, list) or len(raw_slots) != len(existing_cues):
                        raw_slots = list(range(1, len(existing_cues) + 1))
                    preserved = sorted(
                        [(int(slot), tuple(cue)) for slot, cue in zip(raw_slots, existing_cues) if 1 <= int(slot) <= 12],
                        key=lambda item: float(item[1][0]),
                    )
                    occupied = {slot for slot, _cue in preserved}
                    available_slots = [slot for slot in range(1, 13) if slot not in occupied]
                    merged = list(preserved)
                    for cue in sorted(generated_cues, key=lambda item: float(item[0])):
                        if not available_slots:
                            break
                        if any(abs(float(cue[0]) - float(existing[0])) < 1.0 for _slot, existing in merged):
                            continue
                        merged.append((available_slots.pop(0), tuple(cue)))
                    merged.sort(key=lambda item: float(item[1][0]))
                    cues = [cue for _slot, cue in merged]
                    cue_slots = [slot for slot, _cue in merged]
                else:
                    cues = generated_cues[:12]
                    cue_slots = list(range(1, len(cues) + 1))
                self.root.after(0, lambda: publish(list(cues), duration, list(cue_slots)))
            except Exception as exc:
                self.root.after(
                    0,
                    lambda message=str(exc): (
                        self.log(f"Auto Turbo failed for {os.path.basename(filepath)}: {message}"),
                        [
                            overlay.draw_status(f"Auto Turbo failed: {message}")
                            for _key, overlay in self._active_section_overlays()
                        ],
                    ),
                )
            finally:
                self.auto_turbo_inflight.discard(key)

        threading.Thread(target=run, daemon=True).start()

    def toggle_training_mode(self):
        training = bool(self.training_mode_var.get())
        self.sbtn.config(text="▶  Train Turbo from selected cues" if training else "▶  Start AI Cue Scan")
        if hasattr(self, "training_genre_box"):
            self.training_genre_box.config(state="readonly" if training else "disabled")
        self.status_var.set("Training mode enabled" if training else "Ready")

    def _refresh_training_scope(self):
        if not self.training_scopes:
            self.training_scope_var.set("No training scope selected")
            return
        labels = [os.path.basename(path.rstrip("\\/")) or path for path in self.training_scopes[:3]]
        suffix = f" +{len(self.training_scopes) - 3} more" if len(self.training_scopes) > 3 else ""
        self.training_scope_var.set(", ".join(labels) + suffix)

    def pick_training_folder(self):
        folder = filedialog.askdirectory()
        if folder:
            normalized = os.path.normpath(folder)
            if normalized not in self.training_scopes:
                self.training_scopes.append(normalized)
            self.training_mode_var.set(True)
            self.toggle_training_mode()
            self._refresh_training_scope()

    def pick_training_files(self):
        files = filedialog.askopenfilenames(filetypes=[("Audio", "*.mp3 *.flac *.aif *.aiff *.wav *.m4a")])
        for path in files:
            normalized = os.path.normpath(path)
            if normalized not in self.training_scopes:
                self.training_scopes.append(normalized)
        if files:
            self.training_mode_var.set(True)
            self.toggle_training_mode()
            self._refresh_training_scope()

    def clear_training_scope(self):
        self.training_scopes = []
        self._refresh_training_scope()

    def fine_tune_from_vdj(self, scoped=False):
        if getattr(sys, "frozen", False):
            messagebox.showinfo("Training", "Run train_turbo_model.py from the source-code installation to fine-tune TurboCueNet.")
            return
        if scoped and not self.training_scopes:
            messagebox.showerror("Training", "Select at least one corrected training file or folder first.")
            return
        target = self.training_scopes[0] if (scoped and self.training_scopes) else self.path_var.get().strip()
        db_path = get_db_path(target) if target else get_db_path("")
        if not os.path.exists(db_path):
            messagebox.showerror("Training", f"VirtualDJ database not found: {db_path}")
            return
        if not messagebox.askyesno(
            "Fine-tune TurboCueNet",
            "Close VirtualDJ first. This trains from corrected cue names and positions in VirtualDJ database.xml and can take several minutes. Continue?",
        ):
            return
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_turbo_model.py")
        self.trainbtn.config(state="disabled")
        self.sbtn.config(state="disabled")
        self.xbtn.config(state="normal")
        self.prog.config(mode="indeterminate")
        self.prog.start(10)
        self.status_var.set("Fine-tuning TurboCueNet…")
        self.log(f"Fine-tuning TurboCueNet from: {db_path}")

        def run_training():
            si = subprocess.STARTUPINFO() if os.name == "nt" else None
            if si:
                si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            command = [sys.executable, script, "--db", db_path, "--epochs", "35", "--min-cues", "6"]
            if scoped:
                for scope_path in self.training_scopes:
                    command.extend(["--scope", scope_path])
            command.extend(["--genre", self.training_genre_var.get()])
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                startupinfo=si,
            )
            self.training_process = process
            for line in process.stdout:
                self.log(line.rstrip())
            code = process.wait()
            if code == 0:
                with _MODEL_CACHE_LOCK:
                    _MODEL_CACHE.clear()
                _TURBO_NET_CACHE["loaded"] = False
                _TURBO_NET_CACHE["model"] = None
                _TURBO_NET_CACHE["classes"] = None
            self.training_process = None
            def restore_training_controls():
                self.trainbtn.config(state="normal")
                self.sbtn.config(state="normal")
                self.xbtn.config(state="disabled")
                self.prog.stop()
                self.prog.config(mode="determinate", value=0)
                self.status_var.set("Training stopped" if code < 0 else ("Training complete" if code == 0 else f"Training failed (exit {code})"))
            self.root.after(0, restore_training_controls)
            self.log("Turbo fine-tuning complete. The updated model is ready for the next scan." if code == 0 else f"Turbo fine-tuning failed with exit code {code}.")

        threading.Thread(target=run_training, daemon=True).start()

    def on_save_token(self):
        self.cfg["hf_token"] = self.hf_var.get().strip()
        if not save_config(self.cfg, immediate=True):
            return
        self.log(f"Saved HF_TOKEN to {CONFIG_PATH} and Windows environment.")

    @staticmethod
    def _watch_fingerprint(path):
        stat = os.stat(path)
        return [int(stat.st_size), int(stat.st_mtime_ns)]

    @staticmethod
    def _watched_audio_paths(folder):
        supported = (".mp3", ".flac", ".aif", ".aiff", ".wav", ".m4a", ".aac", ".ogg")
        paths = []
        for root, dirs, files in os.walk(folder):
            dirs[:] = [name for name in dirs if name.casefold() != "stems"]
            for name in files:
                if name.lower().endswith(supported):
                    paths.append(os.path.join(root, name))
        return paths

    def _watched_snapshot(self, folders):
        snapshot = {}
        errors = []
        for folder in folders:
            try:
                for path in self._watched_audio_paths(folder):
                    try:
                        snapshot[os.path.normcase(os.path.abspath(path))] = self._watch_fingerprint(path)
                    except OSError as exc:
                        errors.append(f"{path}: {exc}")
            except OSError as exc:
                errors.append(f"{folder}: {exc}")
        return snapshot, errors

    def refresh_watched_library_list(self):
        if not hasattr(self, "watch_listbox"):
            return
        self.watch_listbox.delete(0, "end")
        folders = self.cfg.get("watched_libraries", [])
        if not isinstance(folders, list):
            folders = []
        for folder in folders:
            self.watch_listbox.insert("end", folder)
        if folders:
            self.watch_body.pack(fill="x", pady=(4, 0))
        else:
            self.watch_body.pack_forget()
        if hasattr(self, "watch_library_count_var"):
            self.watch_library_count_var.set(f"Watched DJ libraries: {len(folders)}")
        self.watch_queue_var.set(f"Watch queue: {len(self.watch_queue)}")

    def add_watched_library(self):
        folder = filedialog.askdirectory(title="Add Watched DJ Library")
        if not folder:
            return
        folder = os.path.normpath(folder)
        folders = self.cfg.get("watched_libraries", [])
        if not isinstance(folders, list):
            folders = []
            self.cfg["watched_libraries"] = folders
        if folder not in folders:
            folders.append(folder)
            snapshot, errors = self._watched_snapshot([folder])
            state = self.cfg.get("watch_file_state", {})
            if not isinstance(state, dict):
                state = {}
                self.cfg["watch_file_state"] = state
            state.update(snapshot)
            queued = 0
            for path in snapshot:
                result = self.job_state.get("items", {}).get(path)
                if result is None or result.get("status") not in ("applied", "pending"):
                    self._enqueue_watched_file(path, "initial import")
                    queued += 1
            if errors:
                self.log(f"Watch baseline completed with {len(errors)} file error(s): {errors[0]}")
            self.log(f"Watch baseline captured: {len(snapshot)} audio file(s); {queued} queued for initial processing")
            self.cfg["watch_enabled"] = True
            self.watch_enabled_var.set(True)
            save_config(self.cfg)
            self.refresh_watched_library_list()
            self.start_watch_thread()
            if queued and self.watch_auto_process_var.get():
                self.process_next_watched()

    def remove_watched_library(self):
        selection = self.watch_listbox.curselection()
        if not selection:
            return
        folder = self.watch_listbox.get(selection[0])
        folders = self.cfg.get("watched_libraries", [])
        if isinstance(folders, list):
            folders[:] = [item for item in folders if item != folder]
        state = self.cfg.get("watch_file_state", {})
        if isinstance(state, dict):
            prefix = os.path.normcase(os.path.abspath(folder)) + os.sep
            for key in [item for item in state if str(item).startswith(prefix)]:
                state.pop(key, None)
        save_config(self.cfg)
        self.refresh_watched_library_list()

    def save_watch_settings(self):
        try:
            interval = max(3, min(300, int(self.watch_interval_var.get() or 10)))
        except ValueError:
            interval = 10
            self.watch_interval_var.set("10")
        self.cfg["watch_enabled"] = bool(self.watch_enabled_var.get())
        self.cfg["watch_auto_process"] = bool(self.watch_auto_process_var.get())
        self.cfg["watch_interval"] = interval
        save_config(self.cfg)

    def toggle_watch_libraries(self):
        self.save_watch_settings()
        if self.watch_enabled_var.get():
            self.start_watch_thread()
        else:
            self.log("Watched library polling paused")

    def start_watch_thread(self):
        if not self.watch_enabled_var or not self.watch_enabled_var.get():
            return
        if self.watch_thread is not None and self.watch_thread.is_alive():
            return
        self.watch_stop_event.clear()
        self.watch_thread = threading.Thread(target=self._watch_loop, daemon=True)
        self.watch_thread.start()
        self.log("Watched library polling enabled")

    def _watch_loop(self):
        while not self.watch_stop_event.is_set():
            if not bool(self.cfg.get("watch_enabled", False)):
                break
            folders = list(self.cfg.get("watched_libraries", []) or [])
            if folders:
                snapshot, errors = self._watched_snapshot(folders)
                self.root.after(0, lambda current=dict(snapshot), issues=list(errors): self._apply_watch_snapshot(current, issues))
            try:
                interval = max(3, min(300, int(self.cfg.get("watch_interval", 10))))
            except (TypeError, ValueError):
                interval = 10
            self.watch_stop_event.wait(interval)

    def _apply_watch_snapshot(self, snapshot, errors):
        old_state = self.cfg.get("watch_file_state", {})
        if not isinstance(old_state, dict):
            old_state = {}
        if not old_state:
            self.cfg["watch_file_state"] = dict(snapshot)
            save_config(self.cfg)
            self.log(f"Watch baseline captured: {len(snapshot)} audio file(s); future changes will be queued")
            return
        changed = []
        for path, fingerprint in snapshot.items():
            prior = old_state.get(path)
            if prior is None:
                display_path = os.path.normpath(path)
                result = self.job_state.get("items", {}).get(path)
                if result is None or result.get("status") not in ("applied", "pending"):
                    changed.append((display_path, "new"))
                continue
            if list(prior) != list(fingerprint):
                result = self.job_state.get("items", {}).get(path)
                if not result or result.get("status") not in ("applied", "pending"):
                    changed.append((os.path.normpath(path), "changed"))
                elif self.ovr_var.get():
                    changed.append((os.path.normpath(path), "changed-overwrite"))
                else:
                    self.log(f"Watcher ignored changed completed track (overwrite is off): {os.path.basename(path)}")
        self.cfg["watch_file_state"] = dict(snapshot)
        save_config(self.cfg)
        if errors:
            self.log(f"Watch scan had {len(errors)} error(s): {errors[0]}")
        for path, reason in changed:
            self._enqueue_watched_file(path, reason)
        if changed and self.watch_auto_process_var.get():
            self.process_next_watched()

    def _enqueue_watched_file(self, path, reason):
        key = os.path.normcase(os.path.abspath(path))
        if key in self.watch_queue_keys or key == self.watch_processing_path:
            return
        self.watch_queue.append((os.path.abspath(path), reason))
        self.watch_queue_keys.add(key)
        self.watch_queue_var.set(f"Watch queue: {len(self.watch_queue)}")
        self.log(f"Watcher queued {reason} track: {os.path.basename(path)}")

    def clear_watch_queue(self):
        self.watch_queue.clear()
        self.watch_queue_keys.clear()
        self.watch_queue_var.set("Watch queue: 0")

    def process_next_watched(self):
        if self.watch_processing_path or not self.watch_queue:
            return
        if str(self.sbtn["state"]) == "disabled":
            return
        path, reason = self.watch_queue[0]
        self.watch_processing_path = os.path.normcase(os.path.abspath(path))
        self.path_var.set(path)
        self.notebook.select(self.cue_tab)
        self.status_var.set(f"Watcher processing {reason} track")
        self.start()
        if str(self.sbtn["state"]) != "disabled":
            self.watch_processing_path = None
            self.watch_queue_keys.discard(os.path.normcase(os.path.abspath(path)))

    def _finish_watched_item(self):
        if not self.watch_processing_path:
            return
        completed = self.watch_processing_path
        self.watch_processing_path = None
        if self.stop_event.is_set():
            self.watch_queue_var.set(f"Watch queue: {len(self.watch_queue)}")
            self.log("Watched item kept in queue after Stop; use Resume Job or Process Queue")
            return
        self.watch_queue = [(path, reason) for path, reason in self.watch_queue if os.path.normcase(os.path.abspath(path)) != completed]
        self.watch_queue_keys.discard(completed)
        self.watch_queue_var.set(f"Watch queue: {len(self.watch_queue)}")
        if self.watch_queue and self.watch_auto_process_var.get():
            self.root.after(250, self.process_next_watched)

    def pick_folder(self):
        d = filedialog.askdirectory()
        if d:
            self.path_var.set(os.path.normpath(d))

    def _load_single_track_into_live_preview(self, filepath):
        filepath = os.path.normpath(filepath)
        key = os.path.normcase(os.path.abspath(filepath))
        track = next(
            (
                item
                for item in self.overlay_tracks
                if os.path.normcase(os.path.abspath(str(item.get("filepath", "")))) == key
            ),
            None,
        )
        if track is None:
            track = read_vdj_section_track(filepath)
            if track is None:
                metadata = get_audio_meta(filepath)
                track = {
                    "filepath": filepath,
                    "cues": [],
                    "duration": float(metadata.get("duration", 0.0)),
                    "bpm": float(metadata.get("bpm", 0.0)),
                    "grid_anchor": metadata.get("grid_anchor"),
                }
            history = self.job_state.get("items", {}).get(self._result_key(filepath), {})
            if history.get("cues"):
                track["ai_cues"] = [tuple(cue) for cue in history["cues"]]
                if not track.get("cues"):
                    track["cues"] = list(track["ai_cues"])
            track.setdefault("existing_cues", [])
            self.overlay_tracks.append(track)
        else:
            self.overlay_tracks.remove(track)
            self.overlay_tracks.append(track)
        self._hydrate_player_cue_sources(track, filepath)
        self.preview_track = track
        self.refresh_preview_bar()
        self.refresh_overlay_track_choices()
        self.overlay_track_var.set(f"{len(self.overlay_tracks)}. {os.path.basename(filepath)}")
        active = self._active_section_overlays()
        for _deck, overlay in active:
            overlay.add_track(track)
            index = next(
                (
                    item_index
                    for item_index, item in enumerate(overlay.tracks)
                    if os.path.normcase(os.path.abspath(str(item.get("filepath", "")))) == key
                ),
                None,
            )
            if index is not None:
                overlay.select_track(index)

    def pick_file(self):
        f = filedialog.askopenfilename(filetypes=[("Audio", "*.mp3 *.flac *.aif *.aiff *.wav *.m4a *.aac *.ogg")])
        if f:
            f = os.path.normpath(f)
            self.path_var.set(f)
            self._load_single_track_into_live_preview(f)

    def log(self, msg):
        def append():
            self.logbox.insert("end", msg + "\n")
            if self.log_autoscroll_var.get():
                self.logbox.see("end")
        self.root.after(0, append)

    def set_progress_status(self, processed, total, elapsed=0.0):
        remaining = max(0, total - processed)
        eta = "calculating" if processed <= 0 else self._format_duration(elapsed / processed * remaining)
        self.status_var.set(f"{processed}/{total} tracks  •  ETA {eta}")

    def start_track_progress(self):
        self.prog.stop()
        self.prog.config(mode="indeterminate", maximum=100, value=0)
        self.prog.start(45)

    def finish_track_progress(self, processed, total, elapsed=0.0):
        self.prog.stop()
        self.prog.config(mode="determinate", maximum=max(1, total), value=processed)
        self.set_progress_status(processed, total, elapsed)

    @staticmethod
    def _format_duration(seconds):
        seconds = max(0, int(round(seconds)))
        hours, remainder = divmod(seconds, 3600)
        minutes, secs = divmod(remainder, 60)
        if hours:
            return f"{hours}h {minutes}m"
        return f"{minutes}m {secs}s" if minutes else f"{secs}s"

    def request_stop(self):
        process = getattr(self, "training_process", None)
        if process is not None:
            try:
                if process.poll() is None:
                    process.terminate()
                    self.log("Stop requested - terminating Turbo fine-tuning…")
            except (OSError, ProcessLookupError):
                pass
        self.stop_event.set()
        self.xbtn.config(state="disabled")
        if process is None:
            self.log("Stop requested - finishing active track(s) and flushing database...")

    def start(self):
        if self.training_mode_var.get():
            self.fine_tune_from_vdj(scoped=True)
            return
        t = self.path_var.get().strip()
        if not t or not os.path.exists(t):
            messagebox.showerror("Error", "Select a valid file or folder first.")
            return
        if not (self.overlay_var.get() or self.vdj_var.get() or self.ser_var.get() or self.rbx_var.get() or self.stems_var.get() or self.mp3_stems_var.get()):
            messagebox.showerror("Error", "Select the section overlay or at least one Cue/Stem export option.")
            return
        if self.vdj_var.get() and not self.review_before_write_var.get():
            block_reason = self._direct_vdj_write_block_reason()
            if block_reason:
                self.status_var.set("Direct VirtualDJ database writes blocked")
                messagebox.showerror("VirtualDJ Safety", block_reason + "\n\nYou can enable Review generated cues before writing to stage results safely.", parent=self.root)
                return
        try:
            max_m = max(0.0, float(self.max_min_var.get().strip() or 0))
        except ValueError:
            max_m = 10.0
            self.max_min_var.set("10")
        try:
            b_size = max(1, min(32, int(self.batch_var.get().strip() or RECOMMENDED_BATCH)))
        except ValueError:
            b_size = RECOMMENDED_BATCH
        self.batch_var.set(str(b_size))
        n_workers = effective_worker_count(self.workers_var.get().strip() or RECOMMENDED_WORKERS)
        self.workers_var.set(str(n_workers))

        self.cfg["hf_token"] = self.hf_var.get().strip()
        self.cfg["confidence"] = self.conf_var.get()
        self.cfg["cue_template"] = self.cue_template_var.get()
        self.cfg["color_mode"] = self.color_mode_var.get()
        self.cfg["max_minutes"] = max_m
        self.cfg["batch_size"] = b_size
        self.cfg["num_workers"] = n_workers
        self.cfg["export_stems"] = bool(self.stems_var.get())
        self.cfg["export_mp3_stems"] = bool(self.mp3_stems_var.get())
        self.cfg["review_before_write"] = bool(self.review_before_write_var.get())
        self.cfg["show_overlay"] = bool(self.overlay_var.get())
        save_config(self.cfg)
        if not self._save_active_job(t, "running"):
            return
        self.stop_event.clear()
        self.sbtn.config(state="disabled")
        self.xbtn.config(state="normal")
        self.status_var.set("Preparing scan…")
        self.logbox.delete("1.0", "end")
        threading.Thread(target=self._run_worker_job, args=(t,), daemon=True).start()

    def _run_worker_job(self, target):
        try:
            self.worker(target)
        except Exception as exc:
            import traceback
            trace = traceback.format_exc()
            _write_crash_log(f"Scan/job failed: {target}\n{trace}")
            self.log(f"Job failed: {exc}")
            self.log(f"Crash details saved to: {_CRASH_LOG_PATH}")
            self._set_active_job_state("failed")
            self.root.after(0, lambda: self.status_var.set("Job failed — review the console and retry"))
        else:
            self._set_active_job_state("interrupted" if self.stop_event.is_set() else "complete")
        finally:
            self.root.after(0, lambda: (self.sbtn.config(state="normal"), self.xbtn.config(state="disabled")))
            self.root.after(0, self._finish_watched_item)

    def _run_batch_inference(self, paths, stem_provider, metas=None):
        do_cues = bool(self.overlay_var.get() or self.vdj_var.get() or self.ser_var.get() or self.rbx_var.get())
        if not do_cues:
            return [(None, None) for _ in paths]
        profile = self.conf_var.get()
        if profile == "turbo":
            metas = metas or [{} for _ in paths]
            return [turbo_analyze_track(p, device=COMPUTE_DEVICE, bpm=m.get("bpm", 0.0), grid_anchor=m.get("grid_anchor"), genre=m.get("genre", "")) for p, m in zip(paths, metas)]
        model_name = "harmonix-fold0" if profile == "fast" else "harmonix-all"
        infer_dev = "cpu" if IS_DIRECTML else COMPUTE_DEVICE
        with torch.inference_mode():
            res = allin1_infer.analyze(paths, model=model_name, device=infer_dev, stem_provider=stem_provider, multiprocess=False)
            if not isinstance(res, list):
                res = [res]
            return [(r, None) for r in res]

    def worker(self, target):
        batch_size = max(1, int(self.cfg.get("batch_size", RECOMMENDED_BATCH)))
        num_workers = effective_worker_count(self.cfg.get("num_workers", RECOMMENDED_WORKERS))
        profile = self.conf_var.get()
        review_before_write = bool(self.review_before_write_var.get())
        if bool(self.vdj_var.get()) and not review_before_write:
            block_reason = self._direct_vdj_write_block_reason()
            if block_reason:
                raise RuntimeError(block_reason)
        do_cues = bool(self.overlay_var.get() or self.vdj_var.get() or self.ser_var.get() or self.rbx_var.get())
        do_vdj_stems = bool(self.stems_var.get())
        do_mp3_stems = bool(self.mp3_stems_var.get())
        do_any_stems = do_vdj_stems or do_mp3_stems
        base_dir = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(sys.argv[0])))
        has_cuenet = os.path.exists(os.path.join(base_dir, "turbo_cuenet.pt")) or os.path.exists(os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), "turbo_cuenet.pt"))
        if not do_cues:
            model_name = "stems-only (htdemucs)"
        elif profile == "turbo":
            model_name = "turbo-cuenet" if has_cuenet else "turbo-spectral"
        else:
            model_name = "harmonix-fold0" if profile == "fast" else "harmonix-all"
        stem_tag = (" + .vdjstems" if do_vdj_stems else "") + (" + 4xMP3" if do_mp3_stems else "")
        worker_note = "1 (GPU serialized)" if ACCELERATED_BACKEND else f"{num_workers} (parallel CPU)"
        self.log(f"Hardware: {COMPUTE_LABEL} | Batch: {batch_size} (rec {RECOMMENDED_BATCH}) | Workers: {worker_note} | Mode: {model_name}{stem_tag}")
        exts = (".mp3", ".flac", ".aif", ".aiff", ".wav", ".m4a")
        if os.path.isfile(target):
            all_files = [target]
        else:
            all_files = []
            for r, dirs, fs in os.walk(target):
                dirs[:] = [d for d in dirs if d.lower() != "stems"]
                for f in fs:
                    if f.lower().endswith(exts):
                        all_files.append(os.path.join(r, f))
        db_path = get_db_path(target) if self.vdj_var.get() else None
        xml_text, lookup = "", {}
        rbx_tracks = []
        db_history_before = self._snapshot_file(db_path) if db_path and os.path.exists(db_path) else None

        if db_path and os.path.exists(db_path):
            shutil.copy2(db_path, db_path + ".bak")
            self.log(f"Backed up VDJ DB: {db_path}.bak")
            with open(db_path, "r", encoding="utf-8-sig") as f:
                xml_text = f.read()
            drv = os.path.splitdrive(db_path)[0]
            for s in ET.fromstring(xml_text).findall("Song"):
                rp = s.get("FilePath")
                if rp:
                    fp = (drv + rp) if (os.name == "nt" and rp.startswith("\\")) else rp
                    lookup[os.path.normcase(os.path.abspath(fp))] = (rp, s)

        max_min = float(self.cfg.get("max_minutes", 10))
        max_sec = max_min * 60.0
        queue = []
        skipped_done, skipped_long = 0, 0
        for fp in all_files:
            ent = lookup.get(os.path.normcase(os.path.abspath(fp)))
            saved_result = self.job_state.get("items", {}).get(self._result_key(fp))
            stems_need_resume = do_any_stems and saved_result and saved_result.get("stems_status") != "applied"
            if not self.ovr_var.get() and saved_result and saved_result.get("status") in ("applied", "pending") and not stems_need_resume:
                skipped_done += 1
                continue
            has_vdj_cues = bool(ent and any(p.get("Type") == "cue" for p in ent[1].findall("Poi")))
            stem_folder_name = os.path.splitext(os.path.basename(fp))[0].rstrip(" .") or "Track"
            vdj_stem_ok = (not do_vdj_stems) or _vdj_stems_are_valid(fp + ".vdjstems", fp)
            mp3_stem_ok = (not do_mp3_stems) or os.path.exists(os.path.join(os.path.dirname(os.path.abspath(fp)), "Stems", stem_folder_name, "vocals.mp3"))
            if not self.ovr_var.get():
                if not do_cues and do_any_stems and vdj_stem_ok and mp3_stem_ok:
                    skipped_done += 1
                    continue
                if self.vdj_var.get() and ent and not self.ser_var.get() and not self.rbx_var.get():
                    if has_vdj_cues and vdj_stem_ok and mp3_stem_ok:
                        skipped_done += 1
                        continue
            meta = get_audio_meta(fp, ent)
            if max_sec > 0 and meta["duration"] > max_sec:
                skipped_long += 1
                continue
            queue.append((fp, ent, meta))

        if skipped_done or skipped_long:
            self.log(f"Pre-filtered {len(all_files)} files -> {len(queue)} to process ({skipped_done} already done, {skipped_long} >{max_min:g} min)")

        total = len(queue)
        self.root.after(0, lambda: self.prog.config(maximum=max(1, total), value=0))
        if total == 0:
            self.log("Nothing new to process!")
            self.root.after(0, lambda: (self.sbtn.config(state="normal"), self.xbtn.config(state="disabled"), self.status_var.set("No new tracks to process")))
            return

        est_sec, eta_str = estimate_scan_stats(total, profile if do_cues else "fast")
        if do_any_stems and do_cues and profile == "turbo":
            est_sec += 8.0
            eta_str = estimate_scan_stats(total, "fast")[1]
        self.log(f"Estimated speed: ~{est_sec:.1f}s/track | Est. total time for {total} track(s): ~{eta_str}")
        if not _usable_media_binary(FFMPEG_BIN):
            raise RuntimeError(
                f"FFmpeg is missing or invalid. Expected a real executable, not a shim. FFMPEG_BIN={FFMPEG_BIN}. "
                f"Crash log: {_CRASH_LOG_PATH}"
            )

        stem_provider = None
        infer_dev = "cpu" if IS_DIRECTML else COMPUTE_DEVICE
        if do_cues and profile != "turbo":
            self.log("Loading Demucs + AI models into memory once...")
            stem_provider = allin1_infer.DemucsProvider(model_name="htdemucs", device=infer_dev, demucs_overlap=0.1, demucs_fp16=(infer_dev == "cuda"))
        if do_any_stems:
            self.log("Loading htdemucs stem separation model into memory once...")
            _get_demucs_stem_model(COMPUTE_DEVICE)
            if _DEMUCS_STEM_MODEL.get("dml_onnx_active"):
                self.log("Torch DirectML GPU acceleration enabled for htdemucs stem separation!")

        batch_start = time.perf_counter()
        processed = 0
        unsaved_vdj = 0
        vdj_changed = False
        use_slot_colors = (self.color_mode_var.get() == "slot")
        trim_label = self.cfg["cues"]["trim"][0]
        io_lock = threading.Lock()
        gpu_lock = threading.Lock()
        def _process_results(chunk, results, elapsed):
            nonlocal processed, unsaved_vdj, xml_text, vdj_changed
            per_track = elapsed / max(1, len(chunk))
            with io_lock:
                for (fp, ent, meta), item_res in zip(chunk, results):
                    processed += 1
                    if isinstance(item_res, Exception):
                        self.log(f"  -> Error ({os.path.basename(fp)}): {item_res}")
                        self._update_result_item(fp, "failed", profile=profile, error=str(item_res), outputs=str(item_res))
                        self.root.after(0, lambda v=processed: self.finish_track_progress(v, total, time.perf_counter() - batch_start))
                        continue

                    res, audio_cache = item_res
                    if (
                        res is not None
                        and meta.get("grid_anchor") is None
                        and getattr(res, "grid_anchor", None) is not None
                        and float(getattr(res, "grid_confidence", 0.0) or 0.0) >= 0.35
                    ):
                        meta["grid_anchor"] = float(res.grid_anchor)
                        if float(getattr(res, "grid_bpm", 0.0) or 0.0) > 0:
                            meta["bpm"] = float(res.grid_bpm)
                        self.log(
                            f"  -> Audio grid ({os.path.basename(fp)}): "
                            f"{meta['bpm']:.2f} BPM · anchor {meta['grid_anchor']:.3f}s · "
                            f"{getattr(res, 'grid_source', 'audio')} · "
                            f"{float(getattr(res, 'grid_confidence', 0.0)):.0%} confidence"
                        )
                    cues = refine_labels(res.segments, self.cfg["cues"], profile, include_confidence=True) if (do_cues and res is not None) else []
                    cues = apply_cue_placement_template(cues, self.cue_template_var.get(), self.cfg["cues"])
                    use_vdj_grid = False
                    if ent is not None:
                        song = ent[1]
                        scan = song.find("Scan")
                        use_vdj_grid = bool(scan is not None and scan.get("Phase")) or any(
                            marker.get("Type") == "beatgrid"
                            or (marker.get("Type") == "automix" and marker.get("Point") == "cutStart")
                            for marker in song.findall("Poi")
                        )
                    snapped_details = [
                        (
                            (
                                snap_grid(p, ent[1], n, trim_label, audio_cache)
                                if use_vdj_grid and n != trim_label
                                else                                snap_audio_grid(
                                    p,
                                    meta.get("bpm", 0.0),
                                    meta.get("grid_anchor"),

                                    n,
                                    trim_label,
                                    audio_cache,
                                )
                                if n != trim_label
                                else p
                            ),
                            n,
                            PAD_SLOT_COLORS[idx % len(PAD_SLOT_COLORS)] if use_slot_colors else c,
                            cue_confidence,
                            confidence_source,
                        )
                        for idx, (p, n, c, cue_confidence, confidence_source) in enumerate(cues[:12])
                    ] if cues else []
                    snapped_cues = [(p, n, c) for p, n, c, _confidence, _source in snapped_details]
                    cue_confidences = [confidence for _p, _n, _c, confidence, _source in snapped_details]
                    cue_confidence_sources = [source for _p, _n, _c, _confidence, source in snapped_details]
                    available_confidences = [float(value) for value in cue_confidences if value is not None]
                    average_confidence = float(np.mean(available_confidences)) if available_confidences else None
                    low_confidence_count = sum(value < 0.65 for value in available_confidences)
                    cue_health = assess_cue_health(
                        snapped_cues, list(range(1, len(snapped_cues) + 1)), cue_confidences,
                        meta.get("bpm", 0.0), meta.get("grid_anchor"), self.cfg.get("cues", DEFAULT_CUE_STYLES),
                    )
                    if cue_health["findings"]:
                        for finding in cue_health["findings"]:
                            self.log(f"  -> [{finding['severity']}] Cue health ({os.path.basename(fp)}): {finding['message']}")

                    stem_note = ""
                    stem_status = "none"
                    if do_any_stems:
                        try:
                            with (gpu_lock if ACCELERATED_BACKEND else nullcontext()):
                                st_status = export_all_stems(fp, stem_provider, make_vdj=do_vdj_stems, make_mp3=do_mp3_stems, device=COMPUTE_DEVICE, overwrite=bool(self.ovr_var.get()))
                            stem_note = f" | Stems: {st_status}"
                            stem_status = "applied"
                        except Exception as e:
                            stem_note = f" | Stems error: {e}"
                            stem_status = "failed"
                    if not do_cues:
                        self._update_result_item(
                            fp, "applied" if stem_status == "applied" else "failed", profile="stems-only",
                            cue_count=0, elapsed=per_track, stems_status=stem_status,
                            outputs=stem_note.lstrip(" |") or "No stems requested",
                        )

                    if snapped_cues:
                        overlay_duration = float(meta.get("duration", 0.0) or 0.0)
                        if overlay_duration <= 0 and res is not None and res.segments:
                            overlay_duration = max(seg.end for seg in res.segments)
                        self.root.after(
                            0,
                            lambda path=fp, track_cues=list(snapped_cues), track_duration=overlay_duration,
                            track_bpm=meta.get("bpm", 0.0), track_anchor=meta.get("grid_anchor"), track_genre=meta.get("genre", ""),
                            track_confidences=list(cue_confidences), track_confidence_sources=list(cue_confidence_sources):
                            self.publish_overlay_track(
                                path, track_cues, track_duration, track_bpm, track_anchor,
                                genre=track_genre, cue_confidences=track_confidences,
                                cue_confidence_sources=track_confidence_sources,
                            ),
                        )

                        result_entry = {
                            "cues": [list(cue) for cue in snapped_cues],
                            "cue_slots": list(range(1, len(snapped_cues) + 1)),
                            "cue_count": len(snapped_cues), "duration": overlay_duration,
                            "title": meta.get("title", ""), "artist": meta.get("artist", ""),
                            "bpm": meta.get("bpm", 0.0), "grid_anchor": meta.get("grid_anchor"),
                            "genre": meta.get("genre", ""), "profile": profile,
                            "cue_template": self.cue_template_var.get(),
                            "elapsed": per_track, "stems_status": stem_status,
                            "cue_confidences": list(cue_confidences),
                            "cue_confidence_sources": list(cue_confidence_sources),
                            "average_confidence": average_confidence,
                            "low_confidence_count": low_confidence_count,
                            "health_status": cue_health["status"],
                            "health_findings": cue_health["findings"],
                            "outputs": ("Pending approval" if review_before_write else "Writing…") + (stem_note or ""),
                        }
                        if review_before_write:
                            self._update_result_item(fp, "pending", **result_entry)
                        else:
                            output_names = []
                            if cue_health["status"] == "ERROR":
                                self._update_result_item(
                                    fp, "failed", **dict(result_entry, outputs="Blocked by cue health ERROR"),
                                    error="; ".join(item["message"] for item in cue_health["findings"] if item["severity"] == "ERROR"),
                                )
                                self.log(f"  -> [{processed}/{total}] {os.path.basename(fp)} blocked by cue health errors{stem_note}")
                                self.root.after(0, lambda v=processed: self.finish_track_progress(v, total, time.perf_counter() - batch_start))
                                continue
                            if self.ser_var.get() and fp.lower().endswith((".mp3", ".flac", ".aif", ".aiff")):
                                try:
                                    write_serato_cues(fp, snapped_cues)
                                    output_names.append("Serato")
                                except Exception as e:
                                    self.log(f"  -> Serato tag error ({os.path.basename(fp)}): {e}")

                            if self.vdj_var.get() and ent:
                                xml_text, ok = inject_xml(xml_text, ent[0], snapped_cues)
                                if ok:
                                    unsaved_vdj += 1
                                    vdj_changed = True
                                    output_names.append("VirtualDJ")

                            if self.rbx_var.get():
                                rbx_tracks.append({
                                    "filepath": fp, "title": meta["title"], "artist": meta["artist"],
                                    "duration": meta["duration"], "bpm": meta["bpm"],
                                    "grid_anchor": meta["grid_anchor"], "cues": snapped_cues,
                                })
                                output_names.append("rekordbox")
                            written_outputs = "+".join(output_names) or "Overlay only"
                            self._update_result_item(fp, "applied", **dict(result_entry, outputs=written_outputs + (stem_note or "")))
                    elif do_cues:
                        self._update_result_item(
                            fp, "skipped", profile=profile, cue_count=0, elapsed=per_track,
                            stems_status=stem_status, outputs="No cues detected" + (stem_note or ""),
                        )

                    avg_speed = (time.perf_counter() - batch_start) / max(1, processed)
                    cue_summary = f": {[c[1] for c in snapped_cues]}" if do_cues else ""
                    self.log(
                        f"  -> [{processed}/{total}] {os.path.basename(fp)} "
                        f"({per_track:.1f}s | avg {avg_speed:.1f}s/track){cue_summary}{stem_note}"
                    )
                    self.root.after(0, lambda v=processed: self.finish_track_progress(v, total, time.perf_counter() - batch_start))

        def _analyze_chunk(chunk):
            if self.stop_event.is_set():
                return chunk, None, 0.0
            t0 = time.perf_counter()
            paths = [item[0] for item in chunk]
            metas = [item[2] for item in chunk]
            try:
                with (gpu_lock if ACCELERATED_BACKEND else nullcontext()):
                    res = self._run_batch_inference(paths, stem_provider, metas)
            except Exception:
                res = []
                for p, m in zip(paths, metas):
                    try:
                        with (gpu_lock if ACCELERATED_BACKEND else nullcontext()):
                            res.append(self._run_batch_inference([p], stem_provider, [m])[0])
                    except Exception as e:
                        res.append(e)
            return chunk, res, time.perf_counter() - t0

        chunks = [queue[i:i + batch_size] for i in range(0, total, batch_size)]
        if num_workers == 1:
            for c_idx, chunk in enumerate(chunks):
                if self.stop_event.is_set():
                    self.log("Stopped by user.")
                    break
                if c_idx + 1 < len(chunks):
                    for nxt_fp, _, _ in chunks[c_idx + 1]:
                        prefetch_audio(nxt_fp)
                self.log(f"[{processed + 1}-{processed + len(chunk)}/{total}] Processing {len(chunk)} track(s)...")
                self.root.after(0, self.start_track_progress)
                _, results, elapsed = _analyze_chunk(chunk)
                if self.stop_event.is_set() or results is None:
                    self.log("Stopped by user.")
                    break
                _process_results(chunk, results, elapsed)
                if unsaved_vdj >= 5 or (c_idx + 1) >= len(chunks):
                    if unsaved_vdj > 0 and db_path:
                        block_reason = self._direct_vdj_write_block_reason()
                        if block_reason:
                            raise RuntimeError(block_reason)
                        _atomic_write_text(db_path, xml_text, encoding="utf-8-sig", newline="\r\n")
                        unsaved_vdj = 0
        else:
            window_size = num_workers * 2
            with ThreadPoolExecutor(max_workers=num_workers) as pool:
                for w_start in range(0, len(chunks), window_size):
                    if self.stop_event.is_set():
                        self.log("Stopped by user.")
                        break
                    win_chunks = chunks[w_start:w_start + window_size]
                    self.root.after(0, self.start_track_progress)
                    futures = [pool.submit(_analyze_chunk, ch) for ch in win_chunks]
                    for fut in futures:
                        ch, results, elapsed = fut.result()
                        if results is None:
                            continue
                        _process_results(ch, results, elapsed)
                    if unsaved_vdj >= 5 or (w_start + window_size) >= len(chunks):
                        if unsaved_vdj > 0 and db_path:
                            block_reason = self._direct_vdj_write_block_reason()
                            if block_reason:
                                raise RuntimeError(block_reason)
                            _atomic_write_text(db_path, xml_text, encoding="utf-8-sig", newline="\r\n")
                            unsaved_vdj = 0

        if unsaved_vdj > 0 and db_path:
            block_reason = self._direct_vdj_write_block_reason()
            if block_reason:
                raise RuntimeError(block_reason)
            _atomic_write_text(db_path, xml_text, encoding="utf-8-sig", newline="\r\n")
            self.log(f"Saved VirtualDJ database.xml ({unsaved_vdj} remaining track(s) flushed).")
        if vdj_changed and db_path:
            self._record_change(
                f"Batch scan: {processed} track(s)",
                [{"target": db_path, "before": db_history_before, "after": self._snapshot_file(db_path)}],
            )

        with _DECODE_LOCK:
            for future in list(_DECODE_CACHE.values()):
                future.cancel()
            _DECODE_CACHE.clear()
            _DECODE_CACHE_BYTES.clear()

        if self.rbx_var.get() and rbx_tracks:
            out_dir = os.path.dirname(target) if os.path.isfile(target) else target
            rbx_path = os.path.join(out_dir, "ai_autocue_rekordbox.xml")
            rbx_history_before = self._snapshot_file(rbx_path)
            write_rekordbox_xml(rbx_path, rbx_tracks)
            self._record_change(
                f"Batch rekordbox export: {len(rbx_tracks)} track(s)",
                [{"target": rbx_path, "before": rbx_history_before, "after": self._snapshot_file(rbx_path)}],
            )
            self.log(f"Exported rekordbox XML ({len(rbx_tracks)} track(s)): {rbx_path}")

        if not self.stop_event.is_set():
            total_elapsed = time.perf_counter() - batch_start
            avg_speed = total_elapsed / max(1, processed)
            self.log(f"Done! Processed {processed} track(s) in {total_elapsed:.1f}s ({avg_speed:.1f}s/track)")
            final_status = f"Completed  •  {processed} track{'s' if processed != 1 else ''}"
        else:
            final_status = "Stopped"
        self.root.after(0, lambda: (
            self.prog.stop(),
            self.prog.config(mode="determinate", maximum=max(1, total), value=processed),
            self.sbtn.config(state="normal"),
            self.xbtn.config(state="disabled"),
            self.status_var.set(final_status),
        ))

def run_packaged_stem_benchmark():
    try:
        marker = sys.argv.index("--stem-benchmark")
        filepath = sys.argv[marker + 1]
        report_path = sys.argv[marker + 2]
        if "--full-export" in sys.argv:
            output_dir = tempfile.mkdtemp(prefix="packaged-stem-benchmark-")
            started = time.perf_counter()
            result = export_all_stems(
                filepath,
                make_vdj=True,
                make_mp3=True,
                device=COMPUTE_DEVICE,
                overwrite=True,
                output_dir=output_dir,
            )
            lines = [
                f"backend={COMPUTE_DEVICE}",
                f"label={COMPUTE_LABEL}",
                f"result={result}",
                f"elapsed={time.perf_counter() - started:.3f}",
                f"output_dir={output_dir}",
            ]
            _atomic_write_text(report_path, "\n".join(lines) + "\n", encoding="utf-8")
            return 0
        wav, _sample_rate = torchaudio.load(filepath)
        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)
        started = time.perf_counter()
        with torch.inference_mode():
            sources = _run_htdemucs_with_fallback(wav, COMPUTE_DEVICE)
        elapsed = time.perf_counter() - started
        model = _DEMUCS_STEM_MODEL.get("model")
        lines = [
            f"backend={COMPUTE_DEVICE}",
            f"label={COMPUTE_LABEL}",
            f"wrapper={type(model).__name__ if model is not None else 'none'}",
            f"dml_active={_DEMUCS_STEM_MODEL.get('dml_onnx_active', False)}",
            f"elapsed={elapsed:.3f}",
        ]
        lines.extend(
            f"{name}_rms={float(value.square().mean().sqrt()):.6f}"
            for name, value in sources.items()
        )
        _atomic_write_text(report_path, "\n".join(lines) + "\n", encoding="utf-8")
        return 0
    except Exception as exc:
        import traceback
        try:
            _atomic_write_text(sys.argv[sys.argv.index("--stem-benchmark") + 2], traceback.format_exc(), encoding="utf-8")
        finally:
            return 1


if __name__ == "__main__":
    if "--stem-benchmark" in sys.argv:
        sys.exit(run_packaged_stem_benchmark())
    if "--self-test" in sys.argv:
        sys.exit(run_packaged_self_test())
    r = TkinterDnD.Tk() if TkinterDnD is not None else tk.Tk()
    AutoCueApp(r)
    r.mainloop()
