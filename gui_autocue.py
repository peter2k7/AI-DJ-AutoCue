import base64
from concurrent.futures import ThreadPoolExecutor
import glob
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import tkinter as tk
from tkinter import colorchooser, filedialog, messagebox, ttk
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

FFMPEG_BIN = find_ffmpeg()
_DECODE_CACHE = {}
_DECODE_LOCK = threading.Lock()
_PREFETCH_POOL = ThreadPoolExecutor(max_workers=2)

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
    "buildup": ["Buildup", "#FFAA00"],
    "drop":    ["Drop",    "#FF3300"],
    "break":   ["Break",   "#AA55FF"],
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
            for opt_key in ("confidence", "color_mode", "max_minutes", "batch_size", "num_workers", "export_stems", "export_mp3_stems"):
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

        if raw in ("bridge", "break") and next_raw in ("chorus", "inst"):
            key = "buildup"
        elif raw == "inst" and prev_raw == "chorus" and seg_len <= 16.0:
            key = "post"
        else:
            key = raw_to_key.get(raw)

        if key and key in cue_styles:
            label, color = cue_styles[key]
        else:
            label, color = raw.capitalize(), "#CCCCCC"

        if cues and cues[-1][1] == label and key != "trim":
            continue
        if cues and cues[-1][1] == trim_name and (seg.start - cues[-1][0]) < 0.35:
            cues.pop()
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
def export_all_stems(filepath, stem_provider=None, make_vdj=True, make_mp3=False, device="cuda", overwrite=False):
    vdj_out = filepath + ".vdjstems"
    track_dir = os.path.dirname(os.path.abspath(filepath))
    track_stem_name = os.path.splitext(os.path.basename(filepath))[0].rstrip(" .") or "Track"
    mp3_dir = os.path.join(track_dir, "Stems", track_stem_name)

    need_vdj = make_vdj and (overwrite or not os.path.exists(vdj_out))
    need_mp3 = make_mp3 and (overwrite or not os.path.exists(os.path.join(mp3_dir, "vocals.mp3")))
    if not need_vdj and not need_mp3:
        return "skipped"

    wav, sr = torchaudio.load(filepath)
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
                cmd.extend([f"-metadata:s:a:{idx}", f"title={title}"])
            cmd.extend(["-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-f", "matroska", vdj_out])
            subprocess.check_call(cmd, startupinfo=si)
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
    meta = {"duration": 0.0, "bpm": 0.0, "grid_anchor": None, "title": "", "artist": ""}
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
    if meta["duration"] <= 0:
        try:
            audio = MutagenFile(filepath)
            if audio is not None and getattr(audio, "info", None) is not None:
                meta["duration"] = float(audio.info.length)
        except Exception:
            pass
    return meta

def get_db_path(target):
    abs_target = os.path.abspath(target)
    if os.name == "nt":
        drv = os.path.splitdrive(abs_target)[0]
        ddb = os.path.join(drv + "\\", "VirtualDJ", "database.xml")
        if drv and os.path.exists(ddb):
            return ddb
        return os.path.expanduser(r"~\Documents\VirtualDJ\database.xml")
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
    def __init__(self, start, end, label):
        self.start = float(start)
        self.end = float(end)
        self.label = label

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
    def __init__(self, in_features=70, hidden_dim=160, num_classes=9):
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
        self.sec_head = torch.nn.Linear(hidden_dim, num_classes)
        self.bnd_head = torch.nn.Linear(hidden_dim, 1)

    def forward(self, x):
        h = self.blocks(self.stem(x))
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
        mdl = _TurboCueNet(
            in_features=int(ckpt.get("in_features", 70)),
            hidden_dim=int(ckpt.get("hidden_dim", 160)),
            num_classes=len(classes),
        ).to(dev)
        mdl.load_state_dict(ckpt["state_dict"])
        mdl.eval()
        _TURBO_NET_CACHE["model"] = mdl
        _TURBO_NET_CACHE["classes"] = classes
        return mdl, classes
    except Exception:
        return None, None
def _predict_with_turbo_cuenet(wav, sr, device):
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

        try:
            sec_logits, bnd_logits = mdl(feats.to(dev))
        except Exception:
            mdl = mdl.to("cpu")
            sec_logits, bnd_logits = mdl(feats.cpu())

        sec_probs = torch.softmax(sec_logits.squeeze(0), dim=0).cpu().numpy()
        bnd_probs = torch.sigmoid(bnd_logits.squeeze(0)).cpu().numpy()

        min_gap = int(round(fps * 8.0))
        first_cut_f = int(round((trim_sec if has_trim else 0.0) * fps)) + min_gap
        cand_peaks = []
        for idx in range(max(min_gap, first_cut_f), len(bnd_probs) - min_gap):
            win = bnd_probs[max(0, idx - min_gap):min(len(bnd_probs), idx + min_gap)]
            if bnd_probs[idx] >= win.max() and bnd_probs[idx] >= 0.15:
                cand_peaks.append(idx)

        peaks = []
        for idx in cand_peaks:
            if bnd_probs[idx] >= 0.35 and (not peaks or (idx - peaks[-1]) >= min_gap):
                peaks.append(idx)

        target_min = 5 if duration >= 150.0 else (3 if duration >= 75.0 else 1)
        if len(peaks) < target_min and cand_peaks:
            for idx in sorted(cand_peaks, key=lambda i: bnd_probs[i], reverse=True):
                if all(abs(idx - p) >= min_gap for p in peaks):
                    peaks.append(idx)
                    if len(peaks) >= target_min:
                        break
            peaks.sort()

        if len(peaks) > 7:
            top_idx = sorted(np.argsort(bnd_probs[peaks])[-7:])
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

        for i in range(len(cuts) - 1):
            s_t, e_t = cuts[i], cuts[i + 1]
            f0, f1 = int(s_t * fps), max(int(s_t * fps) + 1, int(e_t * fps))
            avg_probs = sec_probs[:, f0:f1].mean(axis=1).copy()
            avg_probs[0] = 0.0

            if 0 < i < len(cuts) - 2 and med_body > 0:
                seg_e = float(rms_cpu[f0:f1].mean() * 0.5 + mid_cpu[f0:f1].mean() * 0.3 + bass_cpu[f0:f1].mean() * 0.2)
                if seg_e >= med_body * 1.03:
                    avg_probs[chorus_idx] *= 1.35
                elif seg_e <= med_body * 0.97:
                    avg_probs[verse_idx] *= 1.35

            cls_name = classes[int(np.argmax(avg_probs))]
            raw_lbl = net_to_raw.get(cls_name, "verse")
            if i == 0:
                segments.append(_SimpleSeg(s_t, e_t, "intro"))
            else:
                segments.append(_SimpleSeg(s_t, e_t, raw_lbl))
        return _SimpleResult(segments)
def turbo_analyze_track(filepath, device="cpu", bpm=0.0, grid_anchor=None):
    wav, sr = torchaudio.load(filepath)
    net_res = _predict_with_turbo_cuenet(wav, sr, device)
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
                if len(chosen_cuts) >= 7:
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
            segments.append(_SimpleSeg(s_t, e_t, lbl))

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
            f'  <Poi Name="{n}" Pos="{p:.4f}" Num="{i}" Color="{_hex_to_vdj_argb(c)}" Type="cue" />'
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
    "#FFFFFF", "#00FF66", "#FFAA00", "#00FF66",
    "#FFAA00", "#FF8800", "#FFAA00", "#00BFFF",
]
class CueEditorDialog(tk.Toplevel):
    def __init__(self, parent, cfg, on_saved):
        super().__init__(parent)
        self.title("Customize Cue Labels & Colors")
        self.geometry("420x420")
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
class AutoCueApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI DJ Auto-Cue (VirtualDJ, Serato & rekordbox)")
        self.root.geometry("720x660")
        self.root.configure(bg="#18181b")
        self.stop_event = threading.Event()
        self.cfg = load_config()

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
        self.conf_var = tk.StringVar(value=self.cfg.get("confidence", "strict"))
        conf_cb = ttk.Combobox(cf, textvariable=self.conf_var, values=["strict", "balanced", "fast", "turbo"], state="readonly", width=9)
        conf_cb.pack(side="left")

        ttk.Label(cf, text="Max min (0=off):").pack(side="left", padx=(10, 4))
        self.max_min_var = tk.StringVar(value=str(self.cfg.get("max_minutes", 15)))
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

        self.prog = ttk.Progressbar(main, mode="determinate")
        self.prog.pack(fill="x", pady=6)
        self.logbox = tk.Text(main, height=10, bg="#09090b", fg="#a1a1aa", font=("Consolas", 9), relief="flat")
        self.logbox.pack(fill="both", expand=True)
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
            self.log("Saved custom cue labels and colors to config.json.")
        CueEditorDialog(self.root, self.cfg, _after_save)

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
        t = self.path_var.get().strip()
        if not t or not os.path.exists(t):
            messagebox.showerror("Error", "Select a valid file or folder first.")
            return
        if not (self.vdj_var.get() or self.ser_var.get() or self.rbx_var.get() or self.stems_var.get() or self.mp3_stems_var.get()):
            messagebox.showerror("Error", "Select at least one Cue export or Stem export option.")
            return
        try:
            max_m = max(0.0, float(self.max_min_var.get().strip() or 0))
        except ValueError:
            max_m = 15.0
            self.max_min_var.set("15")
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
        save_config(self.cfg)
        self.stop_event.clear()
        self.sbtn.config(state="disabled")
        self.xbtn.config(state="normal")
        self.logbox.delete("1.0", "end")
        threading.Thread(target=self.worker, args=(t,), daemon=True).start()
    def _run_batch_inference(self, paths, stem_provider, metas=None):
        do_cues = bool(self.vdj_var.get() or self.ser_var.get() or self.rbx_var.get())
        if not do_cues:
            return [(None, None) for _ in paths]
        profile = self.conf_var.get()
        if profile == "turbo":
            metas = metas or [{} for _ in paths]
            return [turbo_analyze_track(p, device=COMPUTE_DEVICE, bpm=m.get("bpm", 0.0), grid_anchor=m.get("grid_anchor")) for p, m in zip(paths, metas)]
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
        do_cues = bool(self.vdj_var.get() or self.ser_var.get() or self.rbx_var.get())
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

        max_min = float(self.cfg.get("max_minutes", 15))
        max_sec = max_min * 60.0
        queue = []
        skipped_done, skipped_long = 0, 0
        for fp in all_files:
            ent = lookup.get(os.path.normcase(os.path.abspath(fp)))
            has_vdj_cues = bool(ent and any(p.get("Type") == "cue" for p in ent[1].findall("Poi")))
            stem_folder_name = os.path.splitext(os.path.basename(fp))[0].rstrip(" .") or "Track"
            vdj_stem_ok = (not do_vdj_stems) or os.path.exists(fp + ".vdjstems")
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
                            PAD_SLOT_COLORS[idx] if use_slot_colors else c,
                        )
                        for idx, (p, n, c) in enumerate(cues[:8])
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
    r = tk.Tk()
    AutoCueApp(r)
    r.mainloop()



