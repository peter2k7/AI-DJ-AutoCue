import base64
from concurrent.futures import ThreadPoolExecutor
import glob
import json
import socket
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import tkinter as tk
from tkinter import colorchooser, filedialog, messagebox, simpledialog, ttk
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape as xml_escape
import numpy as np
import torch
import torchaudio
import allin1_infer
from mutagen import File as MutagenFile
from mutagen.id3 import ID3, GEOB, ID3NoHeaderError
from mutagen.flac import FLAC
from mutagen.aiff import AIFF

try:
    import torch_directml as _torch_dml
except Exception:
    _torch_dml = None

try:
    import onnxruntime as _ort
except Exception:
    _ort = None

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
except Exception:
    DND_FILES = None
    TkinterDnD = None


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
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps", "Apple Silicon GPU (MPS)", 1, 1
    try:
        torch.set_num_threads(threads)
    except Exception:
        pass
    rec_workers = 2 if threads >= 12 else 1
    return "cpu", f"CPU ({threads} threads)", 1, rec_workers

COMPUTE_DEVICE, COMPUTE_LABEL, RECOMMENDED_BATCH, RECOMMENDED_WORKERS = get_compute_device()
IS_DIRECTML = not isinstance(COMPUTE_DEVICE, str)

def find_ffmpeg():
    if getattr(sys, "frozen", False):
        bundled = os.path.join(sys._MEIPASS, "ffmpeg.exe" if os.name == "nt" else "ffmpeg")
        if os.path.exists(bundled):
            return bundled
    if os.name == "nt":
        ff = glob.glob(
            os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\*FFmpeg*\**\bin\ffmpeg.exe"),
            recursive=True,
        )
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
_DECODE_CACHE = {}
_DECODE_LOCK = threading.Lock()
_PREFETCH_POOL = ThreadPoolExecutor(max_workers=2)
_WAVEFORM_CACHE = {}
_WAVEFORM_LOCK = threading.Lock()
_WAVEFORM_POOL = ThreadPoolExecutor(max_workers=1)

def _raw_ffmpeg_decode(uri):
    sr = 44100
    si = subprocess.STARTUPINFO() if os.name == "nt" else None
    if si:
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    cmd = [
        FFMPEG_BIN, "-v", "error", "-i", str(uri),
        "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2", "-ar", str(sr), "-"
    ]
    raw = subprocess.check_output(cmd, startupinfo=si)
    audio = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).T.copy()
    return torch.from_numpy(audio), sr

def prefetch_audio(uri):
    key = os.path.abspath(str(uri))
    with _DECODE_LOCK:
        if key not in _DECODE_CACHE:
            _DECODE_CACHE[key] = _PREFETCH_POOL.submit(_raw_ffmpeg_decode, key)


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
        return [0.0] * bins
    absolute = np.abs(samples)
    edges = np.linspace(0, absolute.size, bins + 1, dtype=np.int64)
    peaks = np.empty(bins, dtype=np.float32)
    for index in range(bins):
        lo, hi = int(edges[index]), int(edges[index + 1])
        peaks[index] = float(absolute[lo:hi].max()) if hi > lo else 0.0
    ceiling = float(np.percentile(peaks, 99.5)) if peaks.size else 0.0
    if ceiling > 0:
        peaks = np.sqrt(np.clip(peaks / ceiling, 0.0, 1.0))
    return peaks.astype(np.float32).tolist()


def prefetch_waveform(uri):
    key = os.path.abspath(str(uri))
    with _WAVEFORM_LOCK:
        if key not in _WAVEFORM_CACHE:
            _WAVEFORM_CACHE[key] = _WAVEFORM_POOL.submit(_raw_waveform_peaks, key)
        return _WAVEFORM_CACHE[key]


def _ffmpeg_load(uri, *args, **kwargs):
    key = os.path.abspath(str(uri))
    with _DECODE_LOCK:
        fut = _DECODE_CACHE.pop(key, None)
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

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), "config.json")

def load_config():
    cfg = {"hf_token": os.environ.get("HF_TOKEN", ""), "cues": {}}
    if os.path.exists(CONFIG_PATH):
        try:
            data = json.load(open(CONFIG_PATH, "r", encoding="utf-8"))
            cfg["hf_token"] = data.get("hf_token", cfg["hf_token"]).strip()
            cfg["cues"] = data.get("cues", {})
            for opt_key in (
                "confidence", "color_mode", "max_minutes", "batch_size", "num_workers",
                "export_stems", "export_mp3_stems", "vdj_sync_overlay",
                "vdj_deck_count", "vdj_layout", "vdj_opacity", "vdj_opacity_levels", "vdj_zoom_levels",
                "vdj_scale_levels", "vdj_waveform_style", "vdj_fps", "vdj_poll_hz", "vdj_beat_marks", "vdj_beat_line_weight", "vdj_snap_cue_edits", "vdj_split_ratio",
                "vdj_window_geometries", "vdj_topmost", "vdj_port", "vdj_bearer", "vdj_cue_overrides", "vdj_cue_slots", "vdj_auto_turbo", "vdj_auto_generated", "vdj_link_deck_scales", "vdj_player_mode", "vdj_player_volume",
            ):
                if opt_key in data:
                    cfg[opt_key] = data[opt_key]
        except Exception:
            pass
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

def save_config(cfg):
    tok = cfg.get("hf_token", "").strip()
    os.environ["HF_TOKEN"] = tok
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
        if os.name == "nt" and tok:
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            subprocess.Popen(["setx", "HF_TOKEN", tok], startupinfo=si)
    except Exception:
        pass

def refine_labels(segments, cue_styles, profile="strict"):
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
        cues.append((seg.start, label, color))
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
    with open(xml_out_path, "w", encoding="utf-8", newline="\r\n") as f:
        f.write("\n".join(lines))
class _HTDemucsCoreModule(torch.nn.Module):
    def __init__(self, htd):
        super().__init__()
        self.htd = htd

    def forward(self, mag, mix):
        htd = self.htd
        x = mag
        B, C, Fq, T = x.shape
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        std = x.std(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) / (1e-5 + std)

        xt = mix
        meant = xt.mean(dim=(1, 2), keepdim=True)
        stdt = xt.std(dim=(1, 2), keepdim=True)
        xt = (xt - meant) / (1e-5 + stdt)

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
                x = x.reshape(b, c, f, t)
                xt = htd.channel_upsampler_t(xt)
            x, xt = htd.crosstransformer(x, xt)
            if htd.bottom_channels:
                x = x.reshape(b, c, f * t)
                x = htd.channel_downsampler(x)
                x = x.reshape(b, c, f, t)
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
        x = x.view(B, S, -1, Fq, T) * std[:, None] + mean[:, None]
        xt = xt.view(B, S, -1, mix.shape[-1]) * stdt[:, None] + meant[:, None]
        return x, xt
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
        z = htd._spec(mix_cpu)
        mag = htd._magnitude(z).contiguous()
        x_freq_np, xt_time_np = self.ort_sess.run(None, {"mag": mag.numpy(), "mix": mix_cpu.contiguous().numpy()})
        zout = htd._mask(z, torch.from_numpy(x_freq_np))
        out = htd._ispec(zout, training_length) + torch.from_numpy(xt_time_np)
        if length_pre_pad:
            out = out[..., :length_pre_pad]
        return out

_DEMUCS_STEM_MODEL = {"model": None, "device": None, "dml_onnx_active": False}

def _build_dml_onnx_wrapper(htd_cpu):
    if _ort is None or "DmlExecutionProvider" not in _ort.get_available_providers():
        return None
    cache_dir = os.path.join(os.environ.get("LOCALAPPDATA", tempfile.gettempdir()), "AI-DJ-AutoCue")
    os.makedirs(cache_dir, exist_ok=True)
    onnx_path = os.path.join(cache_dir, "htdemucs_core_v1.onnx")
    if not os.path.exists(onnx_path):
        training_length = int(htd_cpu.segment * htd_cpu.samplerate)
        dummy_mix = torch.zeros(1, htd_cpu.audio_channels, training_length, dtype=torch.float32)
        dummy_mag = htd_cpu._magnitude(htd_cpu._spec(dummy_mix))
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
        )
        os.replace(tmp_onnx, onnx_path)
    so = _ort.SessionOptions()
    so.enable_mem_pattern = False
    so.execution_mode = _ort.ExecutionMode.ORT_SEQUENTIAL
    sess = _ort.InferenceSession(onnx_path, sess_options=so, providers=["DmlExecutionProvider", "CPUExecutionProvider"])
    return _DmlOnnxHTDemucsWrapper(htd_cpu, sess)
def _get_demucs_stem_model(device="cuda"):
    dev = _resolve_torch_device(device)
    if _DEMUCS_STEM_MODEL["model"] is not None and str(_DEMUCS_STEM_MODEL["device"]) == str(dev):
        return _DEMUCS_STEM_MODEL["model"], dev
    from demucs_infer.pretrained import get_model
    mdl = get_model("htdemucs")
    mdl.eval()
    if IS_DIRECTML:
        try:
            dml_wrap = _build_dml_onnx_wrapper(mdl.cpu())
            if dml_wrap is not None:
                _DEMUCS_STEM_MODEL["model"] = dml_wrap
                _DEMUCS_STEM_MODEL["device"] = dev
                _DEMUCS_STEM_MODEL["dml_onnx_active"] = True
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
    if FFMPEG_BIN and FFMPEG_BIN.lower() != "ffmpeg":
        sibling = os.path.join(os.path.dirname(os.path.abspath(FFMPEG_BIN)), "ffprobe.exe" if os.name == "nt" else "ffprobe")
        if os.path.isfile(sibling):
            return sibling
    return shutil.which("ffprobe") or "ffprobe"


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


def export_all_stems(filepath, stem_provider=None, make_vdj=True, make_mp3=False, device="cuda", overwrite=False):
    vdj_out = filepath + ".vdjstems"
    track_dir = os.path.dirname(os.path.abspath(filepath))
    track_stem_name = os.path.splitext(os.path.basename(filepath))[0].rstrip(" .") or "Track"
    mp3_dir = os.path.join(track_dir, "Stems", track_stem_name)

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
            win = torch.hann_window(n_fft)
            stft = torch.stft(drums, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
            freqs = torch.fft.rfftfreq(n_fft, d=1.0 / sr).view(1, -1, 1)
            hihat_mask = (freqs >= 2400.0).float()
            hihat = torch.istft(stft * hihat_mask, n_fft=n_fft, hop_length=hop, window=win, length=drums.shape[1])
            kick = drums - hihat

    si = subprocess.STARTUPINFO() if os.name == "nt" else None
    if si:
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW

    tmp_dir = tempfile.mkdtemp(prefix="djstems_")
    done_tags = []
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
            try:
                cmd.extend(["-c:a", "aac", "-b:a", "320k", "-ar", str(source_rate), "-f", "matroska", tmp_vdj_out])
                subprocess.check_call(cmd, startupinfo=si)
                _stamp_vdj_matroska_signature(tmp_vdj_out)
                if not _vdj_stems_are_valid(tmp_vdj_out, filepath):
                    raise RuntimeError("Generated VirtualDJ stem sidecar failed compatibility validation")
                os.replace(tmp_vdj_out, vdj_out)
            finally:
                if os.path.exists(tmp_vdj_out):
                    os.remove(tmp_vdj_out)
            done_tags.append(".vdjstems")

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
                subprocess.check_call(cmd, startupinfo=si)
            done_tags.append("4xMP3")

        return "+".join(done_tags)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
def get_audio_meta(filepath, vdj_entry=None):
    meta = {"duration": 0.0, "bpm": 0.0, "grid_anchor": None, "title": "", "artist": "", "genre": ""}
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
        if tags is not None and not meta["genre"]:
            genre_value = tags.get("genre") or tags.get("TCON")
            if isinstance(genre_value, (list, tuple)):
                genre_value = genre_value[0] if genre_value else ""
            if hasattr(genre_value, "text"):
                genre_value = genre_value.text[0] if genre_value.text else ""
            meta["genre"] = str(genre_value or "")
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
class _SimpleSeg:
    def __init__(self, start, end, label, energy=0.0, rise=0.0, semantic_hint=None):
        self.start = float(start)
        self.end = float(end)
        self.label = label
        self.energy = float(energy)
        self.rise = float(rise)
        self.semantic_hint = semantic_hint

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
        dev = _resolve_torch_device(device)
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
    dev = _resolve_torch_device(device)
    mdl, classes = _get_turbo_cuenet(dev)
    if mdl is None:
        return None
    with torch.inference_mode():
        spec_dev = dev if str(dev) in ("cuda", "cpu") or str(dev).startswith("cuda") else torch.device("cpu")
        x = wav.mean(dim=0).to(spec_dev)
        duration = x.numel() / float(sr)
        if duration < 15.0:
            return _SimpleResult([_SimpleSeg(0.0, duration, "intro")])

        hop = 1024
        mel_tf = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr, n_fft=4096, hop_length=hop, n_mels=64, f_min=30.0, f_max=16000.0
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

        genre_id = torch.tensor([normalize_genre(genre)], dtype=torch.long, device=dev)
        try:
            sec_logits, bnd_logits = mdl(feats.to(dev), genre_id)
        except Exception:
            mdl = mdl.to("cpu")
            sec_logits, bnd_logits = mdl(feats.cpu(), genre_id.cpu())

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
            segments.append(_SimpleSeg(0.0, trim_sec, "start"))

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
            if i == 0:
                segments.append(_SimpleSeg(s_t, e_t, "intro", segment_energy, segment_rise, semantic_hint))
            else:
                segments.append(_SimpleSeg(s_t, e_t, raw_lbl, segment_energy, segment_rise, semantic_hint))
        return _SimpleResult(segments)
def turbo_analyze_track(filepath, device="cpu", bpm=0.0, grid_anchor=None, genre=""):
    wav, sr = torchaudio.load(filepath)
    net_res = _predict_with_turbo_cuenet(wav, sr, device, genre)
    if net_res is not None:
        return net_res, (wav, sr)

    dev = torch.device("cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    with torch.inference_mode():
        mono = wav.mean(dim=0).to(dev)
        duration = mono.numel() / float(sr)
        if duration < 15.0:
            return _SimpleResult([_SimpleSeg(0.0, duration, "intro")]), (wav, sr)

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

        eff_bpm = bpm if (bpm and 60.0 <= bpm <= 200.0) else 128.0
        bar_sec = (60.0 / eff_bpm) * 4.0
        phrase_sec = bar_sec * 4.0
        anchor = float(grid_anchor) if grid_anchor is not None else (trim_sec if trim_sec >= 1.0 else 0.0)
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
            segments.append(_SimpleSeg(0.0, trim_sec, "start"))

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
            segments.append(_SimpleSeg(s_t, e_t, lbl, segment_energy, riser))

        return _SimpleResult(segments), (wav, sr)
def _hex_to_vdj_argb(hc):
    hc = hc.lstrip("#")
    r, g, b = int(hc[0:2], 16), int(hc[2:4], 16), int(hc[4:6], 16)
    return 0xFF000000 | (r << 16) | (g << 8) | b

def inject_xml(xml_text, raw_fp, pois):
    esc = raw_fp.replace("&", "&amp;").replace('"', "&quot;").replace("'", "&apos;")
    pat = re.compile(rf'(<Song\b[^>]*\bFilePath="{re.escape(esc)}"[^>]*>)(.*?)(</Song>)', re.DOTALL)
    def repl(m):
        body = re.sub(r'\s*<Poi\b[^>]*\bType="cue"[^>]*/>\s*', "\n  ", m.group(2))
        lines = "\n".join(
            f'  <Poi Name="{xml_escape(str(n), {chr(34): "&quot;", chr(39): "&apos;"})}" Pos="{p:.4f}" Num="{i}" Color="{_hex_to_vdj_argb(c)}" Type="cue" />'
            for i, (p, n, c) in enumerate(pois, 1)
        )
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


def normalize_genre(genre):
    text = str(genre or "").strip().casefold()
    for family_index, family in enumerate(GENRE_FAMILIES):
        if text == family.casefold():
            return family_index
    for alias in sorted(GENRE_ALIASES, key=len, reverse=True):
        if alias in text:
            return GENRE_ALIASES[alias]
    return 0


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


class CueEditorDialog(tk.Toplevel):
    def __init__(self, parent, cfg, on_saved):
        super().__init__(parent)
        self.title("Customize Cue Labels & Colors")
        self.geometry("420x500")
        self.configure(bg="#18181b")
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()
        self.cfg = cfg
        self.on_saved = on_saved
        self.rows = {}

        frm = ttk.Frame(self, padding=16)
        frm.pack(fill="both", expand=True)
        ttk.Label(frm, text="Edit Cue Names & Colors", style="H.TLabel").pack(anchor="w", pady=(0, 8))

        for key, (def_name, _) in DEFAULT_CUE_STYLES.items():
            cur_name, cur_col = self.cfg["cues"].get(key, DEFAULT_CUE_STYLES[key])
            row = ttk.Frame(frm)
            row.pack(fill="x", pady=3)
            ttk.Label(row, text=f"{def_name}:", width=10).pack(side="left")
            name_var = tk.StringVar(value=cur_name)
            ttk.Entry(row, textvariable=name_var, width=18).pack(side="left", padx=(0, 8))
            col_var = tk.StringVar(value=cur_col)
            btn = tk.Button(
                row, text=cur_col, bg=cur_col, fg="#000000", width=10, relief="flat",
                command=lambda k=key: self.pick_color(k),
            )
            btn.pack(side="left")
            self.rows[key] = (name_var, col_var, btn)

        btns = ttk.Frame(frm)
        btns.pack(fill="x", pady=(14, 0))
        ttk.Button(btns, text="Save Cues", command=self.save).pack(side="left", padx=(0, 6))
        ttk.Button(btns, text="Reset Defaults", command=self.reset_defaults).pack(side="left")

    def pick_color(self, key):
        _, col_var, btn = self.rows[key]
        chosen = colorchooser.askcolor(color=col_var.get(), title=f"Choose Color for {key.capitalize()}")[1]
        if chosen:
            hc = chosen.upper()
            col_var.set(hc)
            btn.config(text=hc, bg=hc)

    def reset_defaults(self):
        for key, (def_name, def_col) in DEFAULT_CUE_STYLES.items():
            name_var, col_var, btn = self.rows[key]
            name_var.set(def_name)
            col_var.set(def_col)
            btn.config(text=def_col, bg=def_col)

    def save(self):
        for key, (name_var, col_var, _) in self.rows.items():
            def_name, def_col = DEFAULT_CUE_STYLES[key]
            self.cfg["cues"][key] = [name_var.get().strip() or def_name, col_var.get() or def_col]
        save_config(self.cfg)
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
            return {
                "filepath": filepath,
                "cues": [(position, name, color) for position, name, color, _slot in cue_entries],
                "cue_slots": [slot for _position, _name, _color, slot in cue_entries],
                "vdj_source_has_cues": bool(cue_entries),
                "duration": duration,
                "bpm": bpm,
                "grid_anchor": grid_anchor,
                "genre": genre,
            }
    except (ET.ParseError, OSError, ValueError):
        return None
    return None


class SectionBarOverlay(tk.Toplevel):
    def __init__(self, parent, tracks, on_close, cfg, deck_filter=None, on_track_loaded=None, on_files_dropped=None, on_player_export=None):
        super().__init__(parent)
        self.deck_filter = deck_filter
        self.on_track_loaded = on_track_loaded
        self.on_files_dropped = on_files_dropped
        self.on_player_export = on_player_export
        self.player_mode = bool(cfg.get("vdj_player_mode", False))
        self.local_player = None
        self.local_player_ipc = None
        self.local_player_io = None
        self.local_player_lock = threading.RLock()
        self.local_player_ipc_write_lock = threading.Lock()
        self.local_player_ipc_stop = threading.Event()
        self.local_player_playing = False
        self.local_player_volume = max(0.0, min(1.0, float(cfg.get("vdj_player_volume", 0.85))))
        self.local_player_path = ""
        self.local_play_start_position = 0.0
        self.local_play_started_at = 0.0
        self.title("AI DJ Cue Player" if self.player_mode else (f"AI DJ Deck {deck_filter} Section Bar" if deck_filter else "AI DJ Section Bar"))
        self.geometry("980x280")
        self.minsize(560, 240)
        self.configure(bg="#09090b")
        self.attributes("-topmost", bool(cfg.get("vdj_topmost", True)))
        self.on_close = on_close
        self.cfg = cfg
        self.tracks = list(tracks)
        self.track_cache = {}
        stored_overrides = cfg.get("vdj_cue_overrides", {})
        self.cue_overrides = {
            os.path.normcase(os.path.abspath(str(path))): list(cues)
            for path, cues in stored_overrides.items()
            if isinstance(stored_overrides, dict) and isinstance(cues, list)
        } if isinstance(stored_overrides, dict) else {}
        stored_slots = cfg.get("vdj_cue_slots", {})
        self.cue_slot_overrides = {
            os.path.normcase(os.path.abspath(str(path))): [int(slot) for slot in slots]
            for path, slots in stored_slots.items()
            if isinstance(stored_slots, dict) and isinstance(slots, list)
        } if isinstance(stored_slots, dict) else {}
        self.pad_style_syncs = {}
        self.cue_sync_pool = ThreadPoolExecutor(max_workers=1)
        self.current_index = max(0, len(self.tracks) - 1)
        self.vdj_states = []
        self.vdj_sync_stop = threading.Event()
        self.vdj_poll_generation = 0
        self.playhead_geometry = {}
        self.last_scroll_refresh_at = 0.0
        self.resizing_lanes = False
        self.drag_cue_index = None
        self.drag_cue_deck = None
        self.drag_preview_position = None
        self.drag_start_x = 0
        self.drag_start_y = 0
        self.drag_moved = False
        self.pending_deck_control = None
        self.click_seek_deck = None
        self.click_seek_geometry = None
        self.seek_preview_position = None
        self.pending_play_states = {}
        self.last_scrub_sent_at = 0.0
        self.scrub_future = None
        self.transport_pool = ThreadPoolExecutor(max_workers=1)
        self.deck_split_ratio = max(0.2, min(0.8, float(cfg.get("vdj_split_ratio", 0.5))))
        self.title_status = ""
        self.last_title = ""
        self.protocol("WM_DELETE_WINDOW", self.close)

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

        self.canvas = tk.Canvas(self, bg="#09090b", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True, padx=6, pady=(0, 3))
        self.canvas.bind("<Configure>", lambda _event: self.draw())
        self.canvas.bind("<Motion>", self.show_hover_time)
        self.canvas.bind("<ButtonPress-1>", self.start_lane_resize)
        self.canvas.bind("<B1-Motion>", self.resize_lane)
        self.canvas.bind("<ButtonRelease-1>", self.finish_lane_resize)
        self.canvas.bind("<Button-3>", self.right_click_canvas)
        self.canvas.bind("<Leave>", self.leave_canvas)
        if DND_FILES is not None and self.on_files_dropped is not None:
            try:
                self.drop_target_register(DND_FILES)
                self.dnd_bind("<<Drop>>", lambda event: self.on_files_dropped(event.data))
            except tk.TclError:
                pass
        self._refresh_selector()
        if self.player_mode:
            self.geometry("980x210")
            geometries = self.cfg.get("vdj_window_geometries", {})
            if isinstance(geometries, dict) and geometries.get("player"):
                try:
                    self.geometry(str(geometries["player"]))
                except tk.TclError:
                    pass
            self._load_local_player_track()
        else:
            self.configure_vdj_sync(start_polling=False)
            if self.vdj_sync_var.get():
                self._start_vdj_polling()
        self.after(self._animation_delay(), self._animate_playheads)
        self.draw()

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
                            return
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
            self.local_player = subprocess.Popen(
                [
                    MPV_BIN, "--no-video", "--no-terminal", "--idle=yes",
                    f"--input-ipc-server={self.local_player_ipc}",
                    f"--volume={int(round(self.local_player_volume * 100.0))}",
                    "--pause", filepath,
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                startupinfo=si,
            )
            self._connect_mpv_ipc()
            self.local_player_path = filepath
            self.local_play_start_position = 0.0
            self.local_play_started_at = 0.0

    def _restart_local_playback(self, position):
        track = self.vdj_states[0].get("track") if self.vdj_states else None
        if track is None:
            return
        self._ensure_local_mpv_player(str(track.get("filepath", "")))
        self._mpv_command("seek", float(position), "absolute+exact")
        self._mpv_command("set_property", "pause", False)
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

    def _flush_player_cues_to_database(self):
        if not self.player_mode or not self.vdj_states:
            return True
        track = self.vdj_states[0].get("track")
        if not isinstance(track, dict) or not track.get("player_db_dirty"):
            return True
        filepath = str(track.get("filepath", ""))
        if self.on_player_export is not None:
            try:
                self.on_player_export(track)
            except Exception as exc:
                self.draw_status(f"Player export failed: {exc}")
        db_path = get_db_path(filepath)
        if not db_path or not os.path.exists(db_path):
            self.draw_status("Player cues saved locally; VirtualDJ database was not found")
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
                self.draw_status("Player cues saved locally; track is not yet present in VirtualDJ database")
                return False
            updated_text, updated = inject_xml(xml_text, raw_path, self._resolved_track_cues(track))
            if not updated:
                self.draw_status("Player cues saved locally; VirtualDJ database entry was not updated")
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
            self.draw_status("Player cues saved to VirtualDJ database")
            return True
        except (OSError, ET.ParseError, ValueError) as exc:
            self.draw_status(f"Player database save failed: {exc}")
            return False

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
            return
        state = self.vdj_states[0]
        duration = float(state.get("duration", 0.0) or 0.0)
        if self.local_player_playing and self.local_player is not None and self.local_player.poll() is not None:
            self.local_player_playing = False
            self.draw_status("MPV playback stopped unexpectedly")
            self.after(0, self.draw)
        state["position"] = min(duration, self._local_player_position()) if duration > 0 else self._local_player_position()
        state["velocity"] = 1.0 if self.local_player_playing else 0.0
        state["playing"] = self.local_player_playing
        state["sampled_at"] = time.monotonic()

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

    def save_window_geometry(self):
        geometries = self.cfg.get("vdj_window_geometries", {})
        if not isinstance(geometries, dict):
            geometries = {}
        key = "player" if self.player_mode else (str(self.deck_filter) if self.deck_filter is not None else "combined")
        geometries[key] = self.geometry()
        self.cfg["vdj_window_geometries"] = geometries
        save_config(self.cfg)

    def close(self):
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
            self.geometry(f"{width}x{height}+{40 + column * 620}+{120 + row * 150}")
            self.minsize(240, 82)
        elif self.vdj_sync_var.get() and self.vdj_layout_var.get() == "Side by side":
            width, height = 1180, 175
            self.geometry(f"{width}x{height}")
            self.minsize(420, 82)
        else:
            width = 980
            height = 90 + (84 * len(deck_numbers) if self.vdj_sync_var.get() else 0)
            self.geometry(f"{width}x{height}")
            self.minsize(420, 82 if self.vdj_sync_var.get() else 110)
        geometries = self.cfg.get("vdj_window_geometries", {})
        key = str(self.deck_filter) if self.deck_filter is not None else "combined"
        if isinstance(geometries, dict) and geometries.get(key):
            try:
                self.geometry(str(geometries[key]))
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
                        if duration_sec <= 0 and track is not None:
                            duration_sec = float(track.get("duration", 0.0) or 0.0)
                        if duration_sec <= 0 and current_path:
                            try:
                                media = MutagenFile(current_path)
                                duration_sec = float(getattr(getattr(media, "info", None), "length", 0.0) or 0.0)
                            except Exception:
                                pass
                        meta = (current_path, duration_sec, time.monotonic(), track)
                        metadata[deck] = meta
                        old_meta = previous.get(deck, {}).get("filepath") if previous.get(deck) else None
                        if current_path != old_meta and current_path:
                            track_changed = True
                            loaded_changes.append((deck, current_path, track))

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
                poll_hz = max(30, min(60, int(self.vdj_poll_hz_var.get())))
            except (ValueError, tk.TclError):
                poll_hz = 1
            remaining = max(0.0, (1.0 / poll_hz) - (time.monotonic() - cycle_started))
            self.vdj_sync_stop.wait(remaining)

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
        try:
            fps = 60 if int(self.vdj_fps_var.get()) >= 60 else 30
        except (AttributeError, ValueError, tk.TclError):
            fps = 60
        return max(16, round(1000 / fps))

    def _animate_playheads(self):
        if not self.winfo_exists():
            return
        waveform_changed = self._attach_completed_waveforms()
        if waveform_changed:
            self.draw()
        if (self.player_mode or self.vdj_sync_var.get()) and self.vdj_states:
            if self.player_mode:
                self._tick_local_player()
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
                if abs(geometry.get("scene_offset", 0.0)) >= 7.0 or drift_pixels >= 8.0 or abs(dynamic_duration - geometry.get("view_duration", dynamic_duration)) > 0.01:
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
        key = os.path.normcase(os.path.abspath(filepath))
        track = next(
            (item for item in self.tracks if os.path.normcase(os.path.abspath(item["filepath"])) == key),
            None,
        )
        if track is None:
            if key not in self.track_cache:
                self.track_cache[key] = read_vdj_section_track(filepath)
            track = self.track_cache[key]
        if track is not None:
            if "vdj_source_has_cues" not in track:
                track["vdj_source_has_cues"] = bool(track.get("cues"))
            override = self.cue_overrides.get(key)
            auto_generated = self.cfg.get("vdj_auto_generated", {})
            is_auto_generated = isinstance(auto_generated, dict) and any(
                os.path.normcase(os.path.abspath(str(saved_path))) == key
                for saved_path in auto_generated
            )
            allow_override = (
                not self.cfg.get("vdj_auto_turbo", False)
                or track.get("vdj_source_has_cues", False)
                or is_auto_generated
            )
            if override is not None and allow_override:
                track["cues"] = list(override)
                saved_slots = self.cue_slot_overrides.get(key)
                if saved_slots and len(saved_slots) == len(override):
                    expected_slots = list(range(1, len(override) + 1))
                    track["cue_slots"] = list(expected_slots)
                    if saved_slots != expected_slots:
                        track["cue_slot_reindex"] = True
                        self.cue_slot_overrides[key] = expected_slots
                        stored_slot_map = self.cfg.get("vdj_cue_slots")
                        if isinstance(stored_slot_map, dict):
                            for saved_path in stored_slot_map:
                                if os.path.normcase(os.path.abspath(str(saved_path))) == key:
                                    stored_slot_map[saved_path] = expected_slots
                                    save_config(self.cfg)
                                    break
            track["cues"] = resolve_cue_colors(
                track.get("cues", []), self.cfg.get("cues", {}), self.cfg.get("color_mode", "section")
            )
            prefetch_waveform(track["filepath"])
        return track

    def toggle_topmost(self):
        self.attributes("-topmost", bool(self.pin_var.get()))

    def add_track(self, track):
        override_key = os.path.normcase(os.path.abspath(track["filepath"]))
        self.cue_overrides.pop(override_key, None)
        self.cue_slot_overrides.pop(override_key, None)
        auto_generated = self.cfg.get("vdj_auto_generated", {})
        if isinstance(auto_generated, dict):
            for saved_path in list(auto_generated):
                if os.path.normcase(os.path.abspath(str(saved_path))) == override_key:
                    auto_generated.pop(saved_path, None)
                    save_config(self.cfg)
        stored = self.cfg.get("vdj_cue_overrides", {})
        stored_slots = self.cfg.get("vdj_cue_slots", {})
        changed = False
        if isinstance(stored, dict):
            for saved_path in list(stored):
                if os.path.normcase(os.path.abspath(str(saved_path))) == override_key:
                    stored.pop(saved_path, None)
                    changed = True
        if isinstance(stored_slots, dict):
            for saved_path in list(stored_slots):
                if os.path.normcase(os.path.abspath(str(saved_path))) == override_key:
                    stored_slots.pop(saved_path, None)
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
        self.attributes("-topmost", self.pin_var.get())
        self.local_player_volume = max(0.0, min(1.0, float(cfg.get("vdj_player_volume", 0.85))))
        self.vdj_sync_var.set(bool(cfg.get("vdj_sync_overlay", False)))
        self.deck_count_var.set(str(max(1, min(4, int(cfg.get("vdj_deck_count", 2))))))
        self.vdj_layout_var.set(cfg.get("vdj_layout", "Stacked"))
        self.vdj_port_var.set(str(cfg.get("vdj_port", 80)))
        self.vdj_token_var.set(str(cfg.get("vdj_bearer", "")))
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
        self._update_window_title()

    def _update_window_title(self):
        filepath = ""
        if self.player_mode:
            if self.vdj_states:
                filepath = self.vdj_states[0].get("filepath", "")
            elif self.tracks and 0 <= self.current_index < len(self.tracks):
                filepath = self.tracks[self.current_index].get("filepath", "")
            base = "AI DJ Cue Player"
        elif self.deck_filter is not None:
            state = next((item for item in self.vdj_states if item.get("deck") == self.deck_filter), None)
            if state:
                filepath = state.get("filepath", "")
            base = f"AI DJ Deck {self.deck_filter} Section Bar"
        else:
            if self.vdj_sync_var.get() and self.vdj_states:
                base = "AI DJ Multi-Deck Section Bar"
            elif self.tracks and 0 <= self.current_index < len(self.tracks):
                filepath = self.tracks[self.current_index].get("filepath", "")
                base = "AI DJ Section Bar"
            else:
                base = "AI DJ Section Bar"
        filename = os.path.basename(filepath) if filepath else ""
        title = f"{base} — {filename}" if filename else base
        status = self.title_status.strip()
        if status and (status.startswith("VirtualDJ sync unavailable") or status.startswith("Drag to") or status.startswith("Deck ")):
            title += f" — {status}"
        if title != self.last_title:
            self.last_title = title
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
        return resolve_cue_colors(
            track.get("cues", []), self.cfg.get("cues", {}), self.cfg.get("color_mode", "section")
        )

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
        for slot, (position, name, color) in slot_cues:
            command = (
                f"deck {deck} set_cue {slot} {int(round(float(position) * 1000.0))}ms & "
                f"deck {deck} cue_name {slot} {self._vdj_string(name)} & "
                f"deck {deck} cue_color {slot} {self._vdj_string(color)}"
            )
            response = self._vdj_execute(port, token, command).strip().lower()
            if response == "false":
                raise RuntimeError("VirtualDJ rejected writing cue points")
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
        if track is None or not filepath or not track.get("cues"):
            return
        cues = self._resolved_track_cues(track)
        slot_cues = tuple(self._resolved_track_cues_with_slots(track))
        signature = (
            self.cfg.get("color_mode", "section"),
            slot_cues,
            tuple((key, tuple(style)) for key, style in self.cfg.get("cues", {}).items()),
        )
        sync_key = (int(state.get("deck", 0)), os.path.normcase(os.path.abspath(filepath)))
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

    def _store_cue_override(self, filepath, cues, cue_slots=None):
        key = os.path.normcase(os.path.abspath(filepath))
        normalized = list(resolve_cue_colors(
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
        return normalized

    def _queue_cue_sync(self, deck, track, clear=False):
        slot_cues = self._resolved_track_cues_with_slots(track)
        snapshot = {
            "cues": [cue for _slot, cue in slot_cues],
            "cue_slots": [slot for slot, _cue in slot_cues],
        }
        track["cues"] = list(snapshot["cues"])
        track["cue_slots"] = list(snapshot["cue_slots"])
        filepath = track.get("filepath")
        if filepath:
            snapshot["cues"] = self._store_cue_override(filepath, snapshot["cues"], snapshot["cue_slots"])
        if self.player_mode:
            track["player_db_dirty"] = True
            self.draw()
            self.draw_status("Player cues saved")
            return

        def commit():
            try:
                self._sync_track_cues_to_vdj(deck, snapshot, clear=clear)
                self.after(0, lambda: self.draw_status(f"Deck {deck} cues synchronized"))
            except (OSError, RuntimeError, TimeoutError, urllib.error.URLError, urllib.error.HTTPError) as exc:
                self.after(0, lambda message=str(exc): self.draw_status(f"Cue update failed: {message}"))

        self.cue_sync_pool.submit(commit)

    def _state_at_pointer(self, event):
        for index, state in enumerate(self.vdj_states):
            x0, x1, y0, y1 = self._lane_bounds(index, len(self.vdj_states))
            if x0 <= event.x <= x1 and y0 <= event.y <= y1:
                return state, index, x0, x1, y0, y1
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
        return None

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
        if not self.vdj_sync_var.get() and not self.player_mode:
            return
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
            cue = cues[cue_index]
            if not messagebox.askyesno("Delete Cue", f"Delete cue {cue_index + 1} ({cue[1]}) at {self._time_text(cue[0])}?", parent=self):
                return
            cues.pop(cue_index)
            cue_slots = list(range(1, len(cues) + 1))
            track["cue_slots"] = cue_slots
            track["cues"] = sorted(cues, key=lambda item: float(item[0]))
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
            new_name = simpledialog.askstring("Add Cue", f"Add cue at {self._time_text(position)}:", initialvalue="Cue", parent=self)
            if new_name is None or not new_name.strip():
                return
            insert_at = next((idx for idx, cue in enumerate(cues) if float(cue[0]) > position), len(cues))
            previous_name = cues[max(0, insert_at - 1)][1] if cues else "Cue"
            cue_color = cues[max(0, insert_at - 1)][2] if cues else "#38BDF8"
            requested_name = new_name.strip()
            if requested_name.casefold() in ("cue", "new cue", ""):
                requested_name = previous_name
            cue_name, cue_color = self._cue_style_for_name(requested_name, cue_color, cues)
            cues.insert(insert_at, (position, cue_name, cue_color))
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
            track = state.get("track") if state else None
            cues = sorted(track.get("cues", []), key=lambda cue: float(cue[0])) if track else []
            slot_cues = self._resolved_track_cues_with_slots(track) if track else []
            if 0 <= cue_index < len(cues) and cue_index < len(slot_cues):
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
        cue_hit = self._cue_at_pointer(event)
        if cue_hit is not None:
            self.drag_cue_deck, self.drag_cue_index = cue_hit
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
        if self.drag_cue_index is not None:
            self.canvas.config(cursor="sb_h_double_arrow")

    def resize_lane(self, event):
        if abs(event.x - self.drag_start_x) + abs(event.y - self.drag_start_y) >= 4:
            self.drag_moved = True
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
                self.cue_overrides[os.path.normcase(os.path.abspath(track["filepath"]))] = list(cues)
            self.drag_preview_position = position
            self.draw()
            return
        if not self.resizing_lanes:
            return
        width = max(1, self.canvas.winfo_width())
        self.deck_split_ratio = max(0.2, min(0.8, event.x / width))
        self.draw()

    def finish_lane_resize(self, event=None):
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
            track = state.get("track") if state else None
            if track and 0 <= cue_index < len(track.get("cues", [])):
                cues = sorted(track["cues"], key=lambda cue: float(cue[0]))
                should_sync = was_dragged
                if not was_dragged:
                    cue = cues[cue_index]
                    new_name = simpledialog.askstring("Rename Cue", f"Cue {cue_index + 1} at {self._time_text(cue[0])} name:", initialvalue=cue[1], parent=self)
                    if new_name is not None:
                        new_name, new_color = self._cue_style_for_name(new_name, cue[2], cues)
                        cues[cue_index] = (cue[0], new_name, new_color)
                        track["cues"] = cues
                        should_sync = True
                if should_sync:
                    self._queue_cue_sync(cue_deck, track, clear=was_dragged)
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

    def leave_canvas(self, _event=None):
        if self.drag_cue_index is not None:
            self.finish_lane_resize()
            return
        if not self.resizing_lanes:
            self.canvas.config(cursor="crosshair")
            self.draw_status("move over the bar to inspect time")

    def show_hover_time(self, event):
        if self.drag_cue_index is not None or self.resizing_lanes:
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
                self.draw_status(f"Click to jump to {cues[cue_index][1]} at {self._time_text(cues[cue_index][0])}")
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
        show_title = not very_compact or self.deck_filter is None
        title_size = 10 if self.deck_filter is None else max(8, min(11, round(9 * visual_scale)))
        title_width = len(lane_title) * title_size * 0.62
        header_tag = f"lane-header-{deck_id if deck_id is not None else 'preview'}"
        if show_title:
            self.canvas.create_text(bar_x0, title_y, anchor="w", text=lane_title, fill="#d4d4d8", font=("Segoe UI", title_size, "bold"), tags=(header_tag,))
        if deck_id is not None:
            state = next((entry for entry in self.vdj_states if entry.get("deck") == deck_id), None)
            playing = bool(state and state.get("playing"))
            control_tag = f"deck-control-{deck_id}"
            control_width = (84 if not very_compact else 72) if self.player_mode else (40 if not very_compact else 34)
            control_left = bar_x0 + (title_width + 8 if show_title else 0)
            control_right = min(bar_x1, control_left + control_width)
            control_top = y0 + 1
            control_bottom = control_top + (22 if very_compact else 26)
            control_fill = "#2563eb" if self.player_mode else "#18181b"
            control_outline = "#60a5fa" if self.player_mode else "#52525b"
            control_text = ("PAUSE" if playing else "PLAY") if self.player_mode else ("II" if playing else ">")
            self.canvas.create_rectangle(control_left, control_top, control_right, control_bottom, fill=control_fill, outline=control_outline, width=1, tags=(control_tag,))
            self.canvas.create_text((control_left + control_right) / 2, (control_top + control_bottom) / 2, text=control_text, fill="#ffffff", font=("Segoe UI", 8 if self.player_mode else 9, "bold"), tags=(control_tag,))
            if self.deck_filter is None and item and item.get("filepath"):
                self.canvas.create_text(control_right + 8, title_y, anchor="w", text=f"—  {os.path.basename(item['filepath'])}", fill="#a1a1aa", font=("Segoe UI", max(7, title_size - 1), "normal"), tags=(header_tag,))
        elif item and item.get("filepath") and show_title:
            self.canvas.create_text(bar_x0 + title_width + 10, title_y, anchor="w", text=f"—  {os.path.basename(item['filepath'])}", fill="#a1a1aa", font=("Segoe UI", max(7, title_size - 1), "normal"), tags=(header_tag,))
        if not item:
            self.canvas.create_text(x0 + width / 2, (top + bottom) / 2, text="Load a track to start cueing", fill="#52525b", font=("Segoe UI", 9))
            return
        if not item.get("cues") and not self.player_mode:
            self.canvas.create_text(x0 + width / 2, (top + bottom) / 2, text="No analyzed cues for this loaded track", fill="#52525b", font=("Segoe UI", 9))
            return

        cues = self._resolved_track_cues(item)
        duration = max(float(live_duration), float(item.get("duration", 0.0)), max((p for p, _, _ in cues), default=0.0) + 0.1)
        view_start = max(0.0, min(duration, float(timeline_start)))
        view_duration = float(timeline_duration) if timeline_duration > 0 else duration - view_start
        if view_duration <= 0:
            return
        view_end = min(duration, view_start + view_duration)
        bar_width = bar_x1 - bar_x0
        overscan_seconds = (8.0 / max(1.0, bar_width)) * view_duration
        render_start = max(0.0, view_start - overscan_seconds)
        render_end = min(duration, view_end + overscan_seconds)
        def draw_region(region_start, region_end, label, color, index, draw_marker):
            visible_start = max(region_start, render_start)
            visible_end = min(region_end, render_end)
            if visible_end <= visible_start:
                return
            sx = bar_x0 + ((visible_start - view_start) / view_duration) * bar_width
            ex = bar_x0 + ((visible_end - view_start) / view_duration) * bar_width
            self.canvas.create_rectangle(sx, top, ex, bottom, fill=self._shade(color), outline=color, width=1)
            waveform = item.get("waveform")
            mid = (top + bottom) / 2
            max_half = max(3.0, (bottom - top) * 0.40)
            flat_bottom = self.cfg.get("vdj_waveform_style", "Centered") == "Flat bottom"
            if waveform:
                slot_seconds = max(0.001, (view_duration / max(1.0, bar_width)) * 5.0)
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
                    amplitude = max(waveform[f0:f1]) if f1 > f0 else 0.0
                    lifted = float(amplitude) ** 0.75
                    half = min(max_half, max(2.0, lifted * max_half))
                    gx = bar_x0 + ((bar_time - view_start) / view_duration) * bar_width
                    peak_top = max(top, bottom - (half * 2.0)) if flat_bottom else mid - half
                    peak_bottom = bottom if flat_bottom else mid + half
                    self.canvas.create_line(gx, peak_top, gx, peak_bottom, fill=self._shade(color, 0.38), width=4, capstyle="round")
                    self.canvas.create_line(gx, peak_top, gx, peak_bottom, fill=color, width=3, capstyle="round")
            else:
                for gx in range(int(sx + 5), int(ex), 8):
                    phase = ((gx - int(sx)) * 7 + index * 11) % 17
                    half = max(3, min(max_half, 4 + phase * 0.32))
                    if flat_bottom:
                        self.canvas.create_line(gx, max(top, bottom - (half * 2.0)), gx, bottom, fill=color, width=2, capstyle="round")
                    else:
                        self.canvas.create_line(gx, mid - half, gx, mid + half, fill=color, width=2, capstyle="round")
            if draw_marker:
                marker_y = top - 6
                marker_tag = f"cue-marker-{deck_id}-{index}" if deck_id is not None else f"cue-marker-preview-{index}"
                self.canvas.create_polygon(sx, marker_y, sx - 5, marker_y - 7, sx + 5, marker_y - 7, fill=color, outline="", tags=(marker_tag,))
                self.canvas.create_line(sx, marker_y, sx, bottom, fill=color, width=2, tags=(marker_tag,))
            visible_left = max(bar_x0, sx)
            visible_right = min(bar_x1, ex)
            available = visible_right - visible_left
            label_x = (sx + ex) / 2.0
            if available >= 24 and label and bar_x0 <= label_x <= bar_x1:
                shown = label if available >= len(label) * 7 else label[:max(2, int(available / 7) - 1)] + "..."
                label_size = max(10, min(16, round((12 if very_compact else (13 if compact else 14)) * visual_scale)))
                label_tag = f"cue-label-{deck_id}-{index}" if deck_id is not None and index >= 0 else "preview-cue-label"
                self.canvas.create_text(label_x, bottom + (8 if compact else 11), anchor="center", text=shown, fill=color, font=("Segoe UI", label_size, "bold"), tags=(label_tag,))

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
        if self.cfg.get("vdj_beat_marks", True) and 30.0 <= bpm <= 300.0 and grid_anchor is not None:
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
                    line_options = {
                        "fill": self._beat_mark_color(region_color),
                        "width": line_weight + (1 if is_bar else 0),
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
            self.canvas.create_text(badge_x, top - 21, text=self._time_text(live_position), fill="#FAFAFA", font=("Segoe UI", 7, "bold"), tags=(time_text_tag,))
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
            self.canvas.create_text(bar_x0, time_y, anchor="w", text=self._time_text(view_start), fill="#71717a", font=("Segoe UI", 6 if compact else 7), tags=(header_tag,))
            self.canvas.create_text(bar_x1, time_y, anchor="e", text=self._time_text(view_end), fill="#71717a", font=("Segoe UI", 6 if compact else 7), tags=(header_tag,))
        if deck_id is not None:
            self.canvas.tag_raise(f"deck-control-{deck_id}")

    def draw(self):
        if not self.winfo_exists() or not hasattr(self, "canvas"):
            return
        self.canvas.delete("all")
        self.playhead_geometry = {}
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


class AutoCueApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI DJ Auto-Cue (VirtualDJ, Serato & rekordbox)")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.geometry("1000x840")
        self.root.minsize(980, 720)
        self.root.configure(bg="#18181b")
        self.stop_event = threading.Event()
        self.cfg = load_config()
        self.section_overlay = None
        self.section_overlays = []
        self.overlay_tracks = []
        self.player_rekordbox_tracks = {}
        self.auto_turbo_inflight = set()
        self.training_mode_var = None
        self.training_scopes = []

        st = ttk.Style()
        st.theme_use("clam")
        st.configure("TFrame", background="#18181b")
        st.configure("TLabel", background="#18181b", foreground="#f4f4f5", font=("Segoe UI", 10))
        st.configure("H.TLabel", font=("Segoe UI", 14, "bold"), foreground="#38bdf8")
        st.configure("TCheckbutton", background="#18181b", foreground="#f4f4f5", font=("Segoe UI", 10))
        st.configure("TRadiobutton", background="#18181b", foreground="#f4f4f5", font=("Segoe UI", 10))
        st.configure(
            "Horizontal.TProgressbar",
            troughcolor="#27272a",
            background="#38bdf8",
            bordercolor="#18181b",
            lightcolor="#38bdf8",
            darkcolor="#38bdf8",
        )

        main = ttk.Frame(root, padding=16)
        main.pack(fill="both", expand=True)
        ttk.Label(main, text="AI DJ Auto-Cue Generator", style="H.TLabel").pack(anchor="w")
        ttk.Label(main, text=f"{COMPUTE_LABEL} - VirtualDJ, Serato & rekordbox").pack(anchor="w", pady=(0, 10))

        pf = ttk.Frame(main)
        pf.pack(fill="x", pady=4)
        self.path_var = tk.StringVar()
        ttk.Entry(pf, textvariable=self.path_var).pack(side="left", fill="x", expand=True, padx=(0, 6))
        ttk.Button(pf, text="Folder", command=self.pick_folder).pack(side="left", padx=2)
        ttk.Button(pf, text="File", command=self.pick_file).pack(side="left")

        hf = ttk.Frame(main)
        hf.pack(fill="x", pady=(4, 8))
        ttk.Label(hf, text="HF Token (optional):").pack(side="left", padx=(0, 6))
        self.hf_var = tk.StringVar(value=self.cfg.get("hf_token", ""))
        ttk.Entry(hf, textvariable=self.hf_var, show="*").pack(side="left", fill="x", expand=True, padx=(0, 6))
        ttk.Button(hf, text="Save Token", command=self.on_save_token).pack(side="left", padx=(0, 4))
        ttk.Button(hf, text="Customize Cues", command=self.open_cue_editor).pack(side="left")
        cf = ttk.Frame(main)
        cf.pack(fill="x", pady=(2, 6))
        ttk.Label(cf, text="Confidence:").pack(side="left", padx=(0, 4))
        self.conf_var = tk.StringVar(value=self.cfg.get("confidence", "turbo"))
        conf_cb = ttk.Combobox(cf, textvariable=self.conf_var, values=["strict", "balanced", "fast", "turbo"], state="readonly", width=9)
        conf_cb.pack(side="left")

        ttk.Label(cf, text="Max min (0=off):").pack(side="left", padx=(10, 4))
        self.max_min_var = tk.StringVar(value=str(self.cfg.get("max_minutes", 10)))
        ttk.Entry(cf, textvariable=self.max_min_var, width=5).pack(side="left")

        ttk.Label(cf, text=f"Batch (rec {RECOMMENDED_BATCH}):").pack(side="left", padx=(10, 4))
        self.batch_var = tk.StringVar(value=str(self.cfg.get("batch_size", RECOMMENDED_BATCH)))
        ttk.Entry(cf, textvariable=self.batch_var, width=3).pack(side="left")

        ttk.Label(cf, text=f"Workers (rec {RECOMMENDED_WORKERS}):").pack(side="left", padx=(10, 4))
        self.workers_var = tk.StringVar(value=str(self.cfg.get("num_workers", RECOMMENDED_WORKERS)))
        ttk.Entry(cf, textvariable=self.workers_var, width=3).pack(side="left")

        mf = ttk.Frame(main)
        mf.pack(fill="x", pady=(2, 6))
        ttk.Label(mf, text="Cue colors:").pack(side="left", padx=(0, 6))
        self.color_mode_var = tk.StringVar(value=self.cfg.get("color_mode", "section"))
        ttk.Radiobutton(
            mf, text="By section (same label = same color)", variable=self.color_mode_var,
            value="section", command=self.refresh_preview_bar
        ).pack(side="left", padx=(0, 10))
        ttk.Radiobutton(
            mf, text="By pad slot (each cue differs)", variable=self.color_mode_var,
            value="slot", command=self.refresh_preview_bar
        ).pack(side="left")

        self.preview_frame = ttk.Frame(main)
        self.preview_frame.pack(fill="x", pady=(4, 10))
        self.preview_btns = []
        for idx in range(8):
            b = tk.Button(
                self.preview_frame, text="", font=("Segoe UI", 9, "bold"),
                fg="#000000", relief="flat", height=1
            )
            b.pack(side="left", fill="x", expand=True, padx=2)
            self.preview_btns.append(b)
        self.refresh_preview_bar()

        overlay_row = ttk.Frame(main)
        overlay_row.pack(fill="x", pady=(0, 6))
        self.overlay_var = tk.BooleanVar(value=bool(self.cfg.get("show_overlay", False)))
        ttk.Checkbutton(
            overlay_row, text="Show live section-bar companion overlay",
            variable=self.overlay_var, command=self.toggle_section_overlay,
        ).pack(side="left")
        self.overlay_auto_turbo_var = tk.BooleanVar(value=bool(self.cfg.get("vdj_auto_turbo", False)))
        ttk.Checkbutton(
            overlay_row, text="Auto Turbo on uncued load",
            variable=self.overlay_auto_turbo_var, command=self.save_overlay_display_settings,
        ).pack(side="left", padx=(12, 0))
        self.overlay_topmost_var = tk.BooleanVar(value=bool(self.cfg.get("vdj_topmost", True)))
        ttk.Checkbutton(
            overlay_row, text="Overlay always on top", variable=self.overlay_topmost_var,
            command=self.save_overlay_display_settings,
        ).pack(side="right")
        self.overlay_snap_cues_var = tk.BooleanVar(value=bool(self.cfg.get("vdj_snap_cue_edits", False)))
        ttk.Checkbutton(
            overlay_row, text="Snap cue edits to beat grid", variable=self.overlay_snap_cues_var,
            command=self.save_overlay_display_settings,
        ).pack(side="right", padx=(0, 12))
        self.overlay_beat_marks_var = tk.BooleanVar(value=bool(self.cfg.get("vdj_beat_marks", True)))
        ttk.Checkbutton(
            overlay_row, text="Beat marks", variable=self.overlay_beat_marks_var,
            command=self.save_overlay_display_settings,
        ).pack(side="right", padx=(0, 12))

        ttk.Label(main, text="Overlay Settings", style="H.TLabel").pack(anchor="w", pady=(2, 2))
        os1 = ttk.Frame(main)
        os1.pack(fill="x", pady=2)
        self.vdj_overlay_sync_var = tk.BooleanVar(value=bool(self.cfg.get("vdj_sync_overlay", False)))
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

        os2 = ttk.Frame(main)
        os2.pack(fill="x", pady=2)
        ttk.Label(os2, text="Opacity:").pack(side="left")
        opacity_levels = self.cfg.get("vdj_opacity_levels", {})
        if not isinstance(opacity_levels, dict):
            opacity_levels = {}
        self.overlay_opacity_var = tk.DoubleVar(value=max(55.0, min(100.0, float(opacity_levels.get("1", self.cfg.get("vdj_opacity", 100.0))))))
        ttk.Scale(os2, from_=55, to=100, variable=self.overlay_opacity_var, orient="horizontal", length=90, command=self.save_overlay_opacity).pack(side="left", padx=(4, 2))
        self.overlay_opacity_label = ttk.Label(os2, text=f"{int(self.overlay_opacity_var.get())}%", width=4)
        self.overlay_opacity_label.pack(side="left")
        ttk.Label(os2, text="FPS:").pack(side="left", padx=(12, 4))
        self.overlay_fps_var = tk.StringVar(value=str(self.cfg.get("vdj_fps", 60)))
        overlay_fps = ttk.Combobox(os2, textvariable=self.overlay_fps_var, values=["30", "60"], state="readonly", width=4)
        overlay_fps.pack(side="left")
        overlay_fps.bind("<<ComboboxSelected>>", lambda _e: self.save_overlay_display_settings())
        ttk.Label(os2, text="Poll Hz:").pack(side="left", padx=(10, 4))
        self.overlay_poll_hz_var = tk.StringVar(value=str(max(30, min(60, int(self.cfg.get("vdj_poll_hz", 60))))))
        overlay_poll = ttk.Combobox(os2, textvariable=self.overlay_poll_hz_var, values=["30", "45", "60"], state="readonly", width=4)
        overlay_poll.pack(side="left")
        overlay_poll.bind("<<ComboboxSelected>>", lambda _e: self.save_overlay_display_settings())
        ttk.Label(os2, text="Waveform:").pack(side="left", padx=(10, 4))
        self.overlay_waveform_style_var = tk.StringVar(value=self.cfg.get("vdj_waveform_style", "Centered"))
        overlay_waveform_style = ttk.Combobox(os2, textvariable=self.overlay_waveform_style_var, values=["Centered", "Flat bottom"], state="readonly", width=10)
        overlay_waveform_style.pack(side="left")
        overlay_waveform_style.bind("<<ComboboxSelected>>", lambda _e: self.save_overlay_display_settings())
        ttk.Label(os2, text="Beat width:").pack(side="left", padx=(10, 4))
        self.overlay_beat_weight_var = tk.StringVar(value=str(max(1, min(3, int(self.cfg.get("vdj_beat_line_weight", 1))))))
        overlay_beat_weight = ttk.Combobox(os2, textvariable=self.overlay_beat_weight_var, values=["1", "2", "3"], state="readonly", width=3)
        overlay_beat_weight.pack(side="left")
        overlay_beat_weight.bind("<<ComboboxSelected>>", lambda _e: self.save_overlay_display_settings())
        ttk.Label(os2, text="Zoom deck:").pack(side="left", padx=(10, 4))
        self.overlay_zoom_deck_var = tk.StringVar(value="1")
        self.overlay_zoom_deck_box = ttk.Combobox(os2, textvariable=self.overlay_zoom_deck_var, values=[str(i) for i in range(1, int(self.overlay_decks_var.get()) + 1)], state="readonly", width=3)
        self.overlay_zoom_deck_box.pack(side="left")
        self.overlay_zoom_deck_box.bind("<<ComboboxSelected>>", lambda _e: self.load_overlay_zoom())
        self.overlay_zoom_deck_box.configure(postcommand=self.refresh_overlay_zoom_decks)
        levels = self.cfg.get("vdj_zoom_levels", {})
        if not isinstance(levels, dict):
            levels = {}
        self.overlay_zoom_var = tk.DoubleVar(value=max(1.0, min(8.0, float(levels.get("1", 1.0)))))
        ttk.Scale(os2, from_=1.0, to=8.0, variable=self.overlay_zoom_var, orient="horizontal", length=130, command=self.save_overlay_zoom).pack(side="left", padx=(8, 2))
        self.overlay_zoom_text_var = tk.StringVar(value=f"{self.overlay_zoom_var.get():.2f}")
        zoom_entry = ttk.Entry(os2, textvariable=self.overlay_zoom_text_var, width=5)
        zoom_entry.pack(side="left")
        zoom_entry.bind("<Return>", self.commit_overlay_zoom_text)
        zoom_entry.bind("<FocusOut>", self.commit_overlay_zoom_text)
        ttk.Label(os2, text="x").pack(side="left", padx=(2, 0))

        os3 = ttk.Frame(main)
        os3.pack(fill="x", pady=(2, 6))
        ttk.Label(os3, text="Visual scale:").pack(side="left")
        scale_levels = self.cfg.get("vdj_scale_levels", {})
        if not isinstance(scale_levels, dict):
            scale_levels = {}
        self.overlay_scale_var = tk.DoubleVar(value=max(0.6, min(1.4, float(scale_levels.get("1", 1.0)))))
        ttk.Scale(os3, from_=0.6, to=1.4, variable=self.overlay_scale_var, orient="horizontal", length=85, command=self.save_overlay_scale).pack(side="left", padx=(5, 2))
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
        ttk.Label(os3, text="Overlay track:").pack(side="left", padx=(0, 6))
        self.overlay_track_var = tk.StringVar()
        self.overlay_track_combo = ttk.Combobox(os3, textvariable=self.overlay_track_var, state="readonly")
        self.overlay_track_combo.pack(side="left", fill="x", expand=True)
        self.overlay_track_combo.bind("<<ComboboxSelected>>", self.select_overlay_track)

        player_row = ttk.Frame(main)
        player_row.pack(fill="x", pady=(0, 2))
        player_controls = ttk.Frame(player_row)
        player_controls.pack(side="right")
        self.overlay_player_mode_var = tk.BooleanVar(value=bool(self.cfg.get("vdj_player_mode", False)))
        ttk.Checkbutton(
            player_controls, text="Standalone player mode (one overlay)",
            variable=self.overlay_player_mode_var, command=self.toggle_player_mode,
        ).pack(side="left", padx=(0, 8))
        ttk.Button(player_controls, text="Open Cue Player", command=self.open_cue_player).pack(side="left")
        ttk.Label(player_controls, text="Volume:").pack(side="left", padx=(10, 4))
        self.player_volume_var = tk.DoubleVar(value=max(0.0, min(1.0, float(self.cfg.get("vdj_player_volume", 0.85)))))
        self.player_volume_label = ttk.Label(player_controls, text=f"{int(round(self.player_volume_var.get() * 100))}%", width=4)
        ttk.Scale(
            player_controls, from_=0.0, to=1.0, variable=self.player_volume_var,
            orient="horizontal", length=90, command=self.save_player_volume,
        ).pack(side="left", padx=(0, 3))
        self.player_volume_label.pack(side="left")

        self.training_mode_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            main,
            text="Training mode - use only selected corrected VirtualDJ tracks (no scanning or overwriting)",
            variable=self.training_mode_var,
            command=self.toggle_training_mode,
        ).pack(anchor="w", pady=(2, 2))
        training_pick = ttk.Frame(main)
        training_pick.pack(fill="x", pady=(0, 4))
        ttk.Button(training_pick, text="Training Folder", command=self.pick_training_folder).pack(side="left")
        ttk.Button(training_pick, text="Training Files", command=self.pick_training_files).pack(side="left", padx=(6, 0))
        ttk.Button(training_pick, text="Clear", command=self.clear_training_scope).pack(side="left", padx=(6, 0))
        ttk.Label(training_pick, text="Training genre:").pack(side="left", padx=(10, 4))
        self.training_genre_var = tk.StringVar(value="Auto-detect")
        self.training_genre_box = ttk.Combobox(
            training_pick, textvariable=self.training_genre_var,
            values=["Auto-detect"] + GENRE_FAMILIES[1:], state="disabled", width=22,
        )
        self.training_genre_box.pack(side="left")
        self.training_scope_var = tk.StringVar(value="No training scope selected")
        ttk.Label(training_pick, textvariable=self.training_scope_var).pack(side="left", padx=(10, 0))

        self.vdj_var = tk.BooleanVar(value=True)
        self.ser_var = tk.BooleanVar(value=True)
        self.rbx_var = tk.BooleanVar(value=False)
        self.stems_var = tk.BooleanVar(value=bool(self.cfg.get("export_stems", False)))
        self.mp3_stems_var = tk.BooleanVar(value=bool(self.cfg.get("export_mp3_stems", False)))
        self.ovr_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(main, text="VirtualDJ (database.xml - Close VDJ first)", variable=self.vdj_var).pack(anchor="w")
        ttk.Checkbutton(main, text="Serato DJ Pro (Embedded MP3/FLAC/AIFF tags)", variable=self.ser_var).pack(anchor="w")
        ttk.Checkbutton(main, text="rekordbox (Export ai_autocue_rekordbox.xml in target folder)", variable=self.rbx_var).pack(anchor="w")
        ttk.Checkbutton(main, text="Export VirtualDJ 5-Stem files (.vdjstems next to audio)", variable=self.stems_var).pack(anchor="w")
        ttk.Checkbutton(main, text="Export 4-Stem 320kbps MP3s (Stems/<Track>/ for Serato & rekordbox)", variable=self.mp3_stems_var).pack(anchor="w")
        ttk.Checkbutton(main, text="Overwrite existing cues / stems", variable=self.ovr_var).pack(anchor="w")

        bf = ttk.Frame(main)
        bf.pack(fill="x", pady=8)
        self.sbtn = ttk.Button(bf, text="Start AI Cue Scan", command=self.start)
        self.sbtn.pack(side="left", padx=(0, 6))
        self.xbtn = ttk.Button(bf, text="Stop", command=self.request_stop, state="disabled")
        self.xbtn.pack(side="left")
        self.trainbtn = ttk.Button(bf, text="Fine-tune Turbo from corrected VDJ cues", command=self.fine_tune_from_vdj)
        self.trainbtn.pack(side="left", padx=(12, 0))

        self.prog = ttk.Progressbar(main, mode="determinate")
        self.prog.pack(fill="x", pady=6)
        self.logbox = tk.Text(main, height=10, bg="#09090b", fg="#a1a1aa", font=("Consolas", 9), relief="flat")
        self.logbox.pack(fill="both", expand=True)
        if DND_FILES is not None:
            try:
                self.root.drop_target_register(DND_FILES)
                self.root.dnd_bind("<<Drop>>", lambda event: self.load_dropped_player_file(event.data))
            except tk.TclError:
                pass

    def refresh_preview_bar(self):
        sample_keys = ["trim", "verse", "chorus", "verse", "chorus", "buildup", "chorus", "outro"]
        mode = self.color_mode_var.get()
        for idx, key in enumerate(sample_keys):
            label, sec_col = self.cfg["cues"].get(key, DEFAULT_CUE_STYLES[key])
            col = PAD_SLOT_COLORS[idx] if mode == "slot" else sec_col
            self.preview_btns[idx].config(text=label, bg=col)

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
        if self.overlay_var.get() and self._active_section_overlays():
            self._destroy_section_overlays()
            self.open_section_overlay()

    def save_overlay_display_settings(self, _value=None):
        self.cfg["vdj_topmost"] = bool(self.overlay_topmost_var.get())
        self.cfg["vdj_opacity"] = max(55.0, min(100.0, float(self.overlay_opacity_var.get())))
        self.cfg["vdj_fps"] = 60 if int(self.overlay_fps_var.get()) >= 60 else 30
        self.cfg["vdj_poll_hz"] = max(30, min(60, int(self.overlay_poll_hz_var.get())))
        self.cfg["vdj_waveform_style"] = self.overlay_waveform_style_var.get()
        self.cfg["vdj_snap_cue_edits"] = bool(self.overlay_snap_cues_var.get())
        self.cfg["vdj_auto_turbo"] = bool(self.overlay_auto_turbo_var.get())
        self.cfg["vdj_link_deck_scales"] = bool(self.overlay_link_deck_scales_var.get())
        self.cfg["vdj_beat_marks"] = bool(self.overlay_beat_marks_var.get())
        self.cfg["vdj_beat_line_weight"] = max(1, min(3, int(self.overlay_beat_weight_var.get())))
        save_config(self.cfg)
        for _deck, overlay in self._active_section_overlays():
            overlay.apply_settings(self.cfg, restart=False)

    def save_overlay_opacity(self, _value=None):
        opacity = max(55.0, min(100.0, float(self.overlay_opacity_var.get())))
        self.overlay_opacity_var.set(opacity)
        self.overlay_opacity_label.config(text=f"{int(round(opacity))}%")
        levels = self.cfg.get("vdj_opacity_levels", {})
        if not isinstance(levels, dict):
            levels = {}
        target_decks = self._configured_deck_keys() if self.overlay_link_deck_scales_var.get() else [self.overlay_zoom_deck_var.get()]
        for deck_key in target_decks:
            levels[deck_key] = round(opacity, 1)
        self.cfg["vdj_opacity_levels"] = levels
        self.cfg["vdj_opacity"] = opacity
        save_config(self.cfg)
        for _deck, overlay in self._active_section_overlays():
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
        self.overlay_opacity_label.config(text=f"{int(round(opacity))}%")

    def _configured_deck_keys(self):
        try:
            deck_count = max(1, min(4, int(self.overlay_decks_var.get() or 2)))
        except ValueError:
            deck_count = max(1, min(4, int(self.cfg.get("vdj_deck_count", 2))))
        return [str(index) for index in range(1, deck_count + 1)]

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
        target_decks = self._configured_deck_keys() if self.overlay_link_deck_scales_var.get() else [self.overlay_zoom_deck_var.get()]
        for deck_key in target_decks:
            levels[deck_key] = round(zoom, 2)
        self.cfg["vdj_zoom_levels"] = levels
        save_config(self.cfg)
        for _deck, overlay in self._active_section_overlays():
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
        target_decks = self._configured_deck_keys() if self.overlay_link_deck_scales_var.get() else [self.overlay_zoom_deck_var.get()]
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

    def close(self):
        self.stop_event.set()
        self._destroy_section_overlays()
        self.root.destroy()

    def _destroy_section_overlays(self):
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
        self.player_volume_label.config(text=f"{int(round(volume * 100))}%")
        self.cfg["vdj_player_volume"] = round(volume, 3)
        save_config(self.cfg)
        for _deck, overlay in self._active_section_overlays():
            if overlay.player_mode:
                overlay.local_player_volume = volume
                if overlay.local_player_io is not None:
                    overlay._mpv_command("set_property", "volume", int(round(volume * 100.0)))

    def toggle_player_mode(self):
        self.cfg["vdj_player_mode"] = bool(self.overlay_player_mode_var.get())
        save_config(self.cfg)
        if self._active_section_overlays():
            self._destroy_section_overlays()
            self.open_section_overlay()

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

    def open_cue_player(self, filepath=None):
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
                self.overlay_tracks.append(loaded)
                player_track = loaded
            self.refresh_overlay_track_choices()
            self.overlay_track_var.set(f"{len(self.overlay_tracks)}. {os.path.basename(selected_path)}")
        if not self.overlay_tracks:
            messagebox.showinfo("Cue Player", "Choose an audio file or scan a track first.", parent=self.root)
            return
        self.overlay_player_mode_var.set(True)
        self.cfg["vdj_player_mode"] = True
        self.cfg["show_overlay"] = True
        self.overlay_var.set(True)
        save_config(self.cfg)
        self._destroy_section_overlays()
        self.open_section_overlay()
        if player_track is not None and self.overlay_auto_turbo_var.get():
            self.root.after(
                150,
                lambda path=selected_path, track=player_track:
                self.handle_vdj_track_loaded(1, path, track),
            )

    def toggle_section_overlay(self):
        if self.overlay_var.get():
            self.open_section_overlay()
        else:
            self._destroy_section_overlays()
        self.cfg["show_overlay"] = bool(self.overlay_var.get())
        save_config(self.cfg)

    def publish_overlay_track(self, filepath, cues, duration, bpm=0.0, grid_anchor=None, cue_slots=None, genre=""):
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
        existing = next((i for i, item in enumerate(self.overlay_tracks) if item["filepath"] == filepath), None)
        if existing is None:
            self.overlay_tracks.append(track)
        else:
            self.overlay_tracks[existing] = track
        self.refresh_overlay_track_choices()
        if self.overlay_var.get():
            self.open_section_overlay()
        track_key = os.path.normcase(os.path.abspath(filepath))
        for _deck, overlay in self._active_section_overlays():
            overlay.add_track(track)
            for state in overlay.vdj_states:
                if os.path.normcase(os.path.abspath(str(state.get("filepath", "")))) != track_key:
                    continue
                active_deck = int(state.get("deck", 0))
                state["track"] = track
                overlay._queue_cue_sync(active_deck, track, clear=True)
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
        overlay._queue_cue_sync(deck, track, clear=clear)

    def handle_vdj_track_loaded(self, deck, filepath, loaded_track=None):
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
                    overlay._queue_cue_sync(deck, loaded_track, clear=True)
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
                    overlay._queue_cue_sync(deck, {"cues": []}, clear=True)
        if key in self.auto_turbo_inflight:
            return
        try:
            if str(self.sbtn["state"]) == "disabled":
                return
            max_minutes = max(0.0, float(self.max_min_var.get().strip() or 0))
        except (ValueError, tk.TclError):
            max_minutes = float(self.cfg.get("max_minutes", 10.0) or 0.0)

        bpm = float((loaded_track or {}).get("bpm", 0.0) or 0.0)
        grid_anchor = (loaded_track or {}).get("grid_anchor")
        genre = (loaded_track or {}).get("genre", "")
        self.auto_turbo_inflight.add(key)
        self.log(f"Auto Turbo: scanning newly loaded uncued track on Deck {deck}: {os.path.basename(filepath)}")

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
                    overlay._queue_cue_sync(active_deck, track, clear=False)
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

        def run():
            try:
                metadata = get_audio_meta(filepath)
                duration = float(metadata.get("duration", 0.0) or (loaded_track or {}).get("duration", 0.0) or 0.0)
                if max_minutes > 0 and duration > max_minutes * 60.0:
                    self.log(f"Auto Turbo: skipped {os.path.basename(filepath)} ({duration / 60.0:.1f} min exceeds limit)")
                    return
                result, audio_cache = turbo_analyze_track(filepath, device=COMPUTE_DEVICE, bpm=bpm, grid_anchor=grid_anchor, genre=genre)
                if result is None or not result.segments:
                    raise RuntimeError("Turbo returned no segments")
                if duration <= 0 and audio_cache is not None:
                    wav, sr = audio_cache
                    duration = float(wav.shape[-1]) / float(sr)
                generated_cues = list(refine_labels(result.segments, self.cfg["cues"], "turbo"))
                if not generated_cues:
                    raise RuntimeError("Turbo returned no cue points")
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
                self.root.after(0, lambda message=str(exc): self.log(f"Auto Turbo failed for {os.path.basename(filepath)}: {message}"))
            finally:
                self.auto_turbo_inflight.discard(key)

        threading.Thread(target=run, daemon=True).start()

    def toggle_training_mode(self):
        training = bool(self.training_mode_var.get())
        self.sbtn.config(text="Train Turbo from selected cues" if training else "Start AI Cue Scan")
        if hasattr(self, "training_genre_box"):
            self.training_genre_box.config(state="readonly" if training else "disabled")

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
            for line in process.stdout:
                self.log(line.rstrip())
            code = process.wait()
            if code == 0:
                with _MODEL_CACHE_LOCK:
                    _MODEL_CACHE.clear()
                _TURBO_NET_CACHE["loaded"] = False
                _TURBO_NET_CACHE["model"] = None
                _TURBO_NET_CACHE["classes"] = None
            self.root.after(0, lambda: self.trainbtn.config(state="normal"))
            self.log("Turbo fine-tuning complete. The updated model is ready for the next scan." if code == 0 else f"Turbo fine-tuning failed with exit code {code}.")

        threading.Thread(target=run_training, daemon=True).start()

    def on_save_token(self):
        self.cfg["hf_token"] = self.hf_var.get().strip()
        save_config(self.cfg)
        self.log("Saved HF_TOKEN to config.json and Windows environment.")

    def pick_folder(self):
        d = filedialog.askdirectory()
        if d:
            self.path_var.set(os.path.normpath(d))

    def pick_file(self):
        f = filedialog.askopenfilename(filetypes=[("Audio", "*.mp3 *.flac *.aif *.aiff *.wav *.m4a")])
        if f:
            self.path_var.set(os.path.normpath(f))

    def log(self, msg):
        self.root.after(0, lambda: (self.logbox.insert("end", msg + "\n"), self.logbox.see("end")))

    def request_stop(self):
        self.stop_event.set()
        self.xbtn.config(state="disabled")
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
        try:
            n_workers = max(1, min(8, int(self.workers_var.get().strip() or RECOMMENDED_WORKERS)))
        except ValueError:
            n_workers = RECOMMENDED_WORKERS
        self.workers_var.set(str(n_workers))

        self.cfg["hf_token"] = self.hf_var.get().strip()
        self.cfg["confidence"] = self.conf_var.get()
        self.cfg["color_mode"] = self.color_mode_var.get()
        self.cfg["max_minutes"] = max_m
        self.cfg["batch_size"] = b_size
        self.cfg["num_workers"] = n_workers
        self.cfg["export_stems"] = bool(self.stems_var.get())
        self.cfg["export_mp3_stems"] = bool(self.mp3_stems_var.get())
        self.cfg["show_overlay"] = bool(self.overlay_var.get())
        save_config(self.cfg)
        self.stop_event.clear()
        self.sbtn.config(state="disabled")
        self.xbtn.config(state="normal")
        self.logbox.delete("1.0", "end")
        threading.Thread(target=self.worker, args=(t,), daemon=True).start()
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
        num_workers = max(1, int(self.cfg.get("num_workers", RECOMMENDED_WORKERS)))
        profile = self.conf_var.get()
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
        self.log(f"Hardware: {COMPUTE_LABEL} | Batch: {batch_size} (rec {RECOMMENDED_BATCH}) | Workers: {num_workers} (rec {RECOMMENDED_WORKERS}) | Mode: {model_name}{stem_tag}")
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
            self.root.after(0, lambda: (self.sbtn.config(state="normal"), self.xbtn.config(state="disabled")))
            return

        est_sec, eta_str = estimate_scan_stats(total, profile if do_cues else "fast")
        if do_any_stems and do_cues and profile == "turbo":
            est_sec += 8.0
            eta_str = estimate_scan_stats(total, "fast")[1]
        self.log(f"Estimated speed: ~{est_sec:.1f}s/track | Est. total time for {total} track(s): ~{eta_str}")
        stem_provider = None
        infer_dev = "cpu" if IS_DIRECTML else COMPUTE_DEVICE
        if do_cues and profile != "turbo":
            self.log("Loading Demucs + AI models into memory once...")
            stem_provider = allin1_infer.DemucsProvider(model_name="htdemucs", device=infer_dev, demucs_overlap=0.1, demucs_fp16=(infer_dev == "cuda"))
        if do_any_stems:
            self.log("Loading htdemucs stem separation model into memory once...")
            _get_demucs_stem_model(COMPUTE_DEVICE)
            if _DEMUCS_STEM_MODEL.get("dml_onnx_active"):
                self.log("DirectML ONNX GPU acceleration enabled for htdemucs stem separation!")

        batch_start = time.perf_counter()
        processed = 0
        unsaved_vdj = 0
        use_slot_colors = (self.color_mode_var.get() == "slot")
        trim_label = self.cfg["cues"]["trim"][0]
        io_lock = threading.Lock()
        gpu_lock = threading.Lock()
        def _process_results(chunk, results, elapsed):
            nonlocal processed, unsaved_vdj, xml_text
            per_track = elapsed / max(1, len(chunk))
            with io_lock:
                for (fp, ent, meta), item_res in zip(chunk, results):
                    processed += 1
                    if isinstance(item_res, Exception):
                        self.log(f"  -> Error ({os.path.basename(fp)}): {item_res}")
                        self.root.after(0, lambda v=processed: self.prog.config(value=v))
                        continue

                    res, audio_cache = item_res
                    cues = refine_labels(res.segments, self.cfg["cues"], profile) if (do_cues and res is not None) else []
                    snapped_cues = [
                        (
                            p if (ent is None or n == trim_label) else snap_grid(p, ent[1], n, trim_label, audio_cache),
                            n,
                            PAD_SLOT_COLORS[idx % len(PAD_SLOT_COLORS)] if use_slot_colors else c,
                        )
                        for idx, (p, n, c) in enumerate(cues[:12])
                    ] if cues else []

                    stem_note = ""
                    if do_any_stems:
                        try:
                            with gpu_lock:
                                st_status = export_all_stems(fp, stem_provider, make_vdj=do_vdj_stems, make_mp3=do_mp3_stems, device=COMPUTE_DEVICE, overwrite=bool(self.ovr_var.get()))
                            stem_note = f" | Stems: {st_status}"
                        except Exception as e:
                            stem_note = f" | Stems error: {e}"

                    if snapped_cues:
                        overlay_duration = float(meta.get("duration", 0.0) or 0.0)
                        if overlay_duration <= 0 and res is not None and res.segments:
                            overlay_duration = max(seg.end for seg in res.segments)
                        self.root.after(
                            0,
                            lambda path=fp, track_cues=list(snapped_cues), track_duration=overlay_duration,
                            track_bpm=meta.get("bpm", 0.0), track_anchor=meta.get("grid_anchor"), track_genre=meta.get("genre", ""):
                            self.publish_overlay_track(path, track_cues, track_duration, track_bpm, track_anchor, genre=track_genre),
                        )

                        if self.ser_var.get() and fp.lower().endswith((".mp3", ".flac", ".aif", ".aiff")):
                            try:
                                write_serato_cues(fp, snapped_cues)
                            except Exception as e:
                                self.log(f"  -> Serato tag error ({os.path.basename(fp)}): {e}")

                        if self.vdj_var.get() and ent:
                            xml_text, ok = inject_xml(xml_text, ent[0], snapped_cues)
                            if ok:
                                unsaved_vdj += 1

                        if self.rbx_var.get():
                            rbx_tracks.append({
                                "filepath": fp,
                                "title": meta["title"],
                                "artist": meta["artist"],
                                "duration": meta["duration"],
                                "bpm": meta["bpm"],
                                "grid_anchor": meta["grid_anchor"],
                                "cues": snapped_cues,
                            })

                    avg_speed = (time.perf_counter() - batch_start) / max(1, processed)
                    cue_summary = f": {[c[1] for c in snapped_cues]}" if do_cues else ""
                    self.log(
                        f"  -> [{processed}/{total}] {os.path.basename(fp)} "
                        f"({per_track:.1f}s | avg {avg_speed:.1f}s/track){cue_summary}{stem_note}"
                    )
                    self.root.after(0, lambda v=processed: self.prog.config(value=v))

        def _analyze_chunk(chunk):
            if self.stop_event.is_set():
                return chunk, None, 0.0
            t0 = time.perf_counter()
            paths = [item[0] for item in chunk]
            metas = [item[2] for item in chunk]
            try:
                with gpu_lock:
                    res = self._run_batch_inference(paths, stem_provider, metas)
            except Exception:
                res = []
                for p, m in zip(paths, metas):
                    try:
                        with gpu_lock:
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
                _, results, elapsed = _analyze_chunk(chunk)
                if self.stop_event.is_set() or results is None:
                    self.log("Stopped by user.")
                    break
                _process_results(chunk, results, elapsed)
                if unsaved_vdj >= 5 or (c_idx + 1) >= len(chunks):
                    if unsaved_vdj > 0 and db_path:
                        with open(db_path, "w", encoding="utf-8-sig", newline="\r\n") as f:
                            f.write(xml_text)
                        unsaved_vdj = 0
        else:
            window_size = num_workers * 2
            with ThreadPoolExecutor(max_workers=num_workers) as pool:
                for w_start in range(0, len(chunks), window_size):
                    if self.stop_event.is_set():
                        self.log("Stopped by user.")
                        break
                    win_chunks = chunks[w_start:w_start + window_size]
                    futures = [pool.submit(_analyze_chunk, ch) for ch in win_chunks]
                    for fut in futures:
                        ch, results, elapsed = fut.result()
                        if results is None:
                            continue
                        _process_results(ch, results, elapsed)
                    if unsaved_vdj >= 5 or (w_start + window_size) >= len(chunks):
                        if unsaved_vdj > 0 and db_path:
                            with open(db_path, "w", encoding="utf-8-sig", newline="\r\n") as f:
                                f.write(xml_text)
                            unsaved_vdj = 0

        if unsaved_vdj > 0 and db_path:
            with open(db_path, "w", encoding="utf-8-sig", newline="\r\n") as f:
                f.write(xml_text)
            self.log(f"Saved VirtualDJ database.xml ({unsaved_vdj} remaining track(s) flushed).")

        with _DECODE_LOCK:
            _DECODE_CACHE.clear()

        if self.rbx_var.get() and rbx_tracks:
            out_dir = os.path.dirname(target) if os.path.isfile(target) else target
            rbx_path = os.path.join(out_dir, "ai_autocue_rekordbox.xml")
            write_rekordbox_xml(rbx_path, rbx_tracks)
            self.log(f"Exported rekordbox XML ({len(rbx_tracks)} track(s)): {rbx_path}")

        if not self.stop_event.is_set():
            total_elapsed = time.perf_counter() - batch_start
            avg_speed = total_elapsed / max(1, processed)
            self.log(f"Done! Processed {processed} track(s) in {total_elapsed:.1f}s ({avg_speed:.1f}s/track)")
        self.root.after(0, lambda: (self.sbtn.config(state="normal"), self.xbtn.config(state="disabled")))

if __name__ == "__main__":
    r = TkinterDnD.Tk() if TkinterDnD is not None else tk.Tk()
    AutoCueApp(r)
    r.mainloop()
