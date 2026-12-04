import base64
import glob
import json
import os
import re
import shutil
import struct
import subprocess
import sys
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

if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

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

def _ffmpeg_load(uri, *args, **kwargs):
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

torchaudio.load = _ffmpeg_load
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
PAD_CUE_COLORS = (
    "#E11D48", "#F59E0B", "#2563EB", "#EAB308",
    "#16A34A", "#DB2777", "#0891B2", "#7C3AED",
)
CONFIDENCE_PROFILES = {
    "fast": {
        "min_duration_sec": 6.0,
        "min_model_prob": 0.30,
        "min_model_margin": 0.04,
        "min_blend_margin": 0.08,
        "w_model": 0.50,
        "w_repetition": 0.30,
        "w_energy": 0.20,
    },
    "balanced": {
        "min_duration_sec": 8.0,
        "min_model_prob": 0.35,
        "min_model_margin": 0.06,
        "min_blend_margin": 0.12,
        "w_model": 0.55,
        "w_repetition": 0.25,
        "w_energy": 0.20,
    },
    "strict": {
        "min_duration_sec": 10.0,
        "min_model_prob": 0.42,
        "min_model_margin": 0.09,
        "min_blend_margin": 0.16,
        "w_model": 0.65,
        "w_repetition": 0.20,
        "w_energy": 0.15,
    },
}

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), "config.json")

def load_config():
    cfg = {
        "hf_token": os.environ.get("HF_TOKEN", ""),
        "cues": {},
        "confidence_profile": "balanced",
        "cue_color_mode": "section",
    }
    if os.path.exists(CONFIG_PATH):
        try:
            data = json.load(open(CONFIG_PATH, "r", encoding="utf-8"))
            cfg["hf_token"] = data.get("hf_token", cfg["hf_token"]).strip()
            cfg["cues"] = data.get("cues", {})
            cfg["confidence_profile"] = str(data.get("confidence_profile", cfg["confidence_profile"])).strip().lower()
            cfg["cue_color_mode"] = str(data.get("cue_color_mode", cfg["cue_color_mode"])).strip().lower()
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
    if cfg["confidence_profile"] not in CONFIDENCE_PROFILES:
        cfg["confidence_profile"] = "balanced"
    if cfg["cue_color_mode"] not in ("section", "slot"):
        cfg["cue_color_mode"] = "section"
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

def normalize_scores(values):
    values = np.asarray(values, dtype=np.float32)
    if len(values) == 0:
        return values
    low = float(values.min())
    high = float(values.max())
    if high - low < 1e-8:
        return np.ones_like(values, dtype=np.float32) * 0.5
    return (values - low) / (high - low)


def flatten_embeddings(embeddings, frame_count):
    if embeddings is None:
        return None
    embeddings = np.asarray(embeddings)
    if embeddings.size == 0:
        return None

    time_axis = None
    for axis, size in enumerate(embeddings.shape):
        if size == frame_count:
            time_axis = axis
            break

    if time_axis is None:
        return None

    embeddings = np.moveaxis(embeddings, time_axis, 0)
    if embeddings.ndim == 1:
        return embeddings.reshape(-1, 1).astype(np.float32, copy=False)
    flattened = embeddings.reshape(embeddings.shape[0], -1)
    return flattened.astype(np.float32, copy=False)


def get_segment_embedding_similarity(segments, embeddings, fps):
    if embeddings is None or len(segments) == 0:
        return np.ones(len(segments), dtype=np.float32) * 0.5

    vectors = []
    for seg in segments:
        start_frame = max(0, int(round(seg.start * fps)))
        end_frame = min(len(embeddings), int(round(seg.end * fps)))
        if end_frame <= start_frame:
            start_frame = min(start_frame, max(0, len(embeddings) - 1))
            end_frame = min(len(embeddings), start_frame + 1)
        vector = embeddings[start_frame:end_frame].mean(axis=0)
        norm = float(np.linalg.norm(vector))
        vectors.append(vector / norm if norm > 1e-8 else vector)

    similarities = []
    for i, vector in enumerate(vectors):
        if len(vectors) < 2:
            similarities.append(0.5)
            continue
        others = [j for j in range(len(vectors)) if j != i]
        scores = [float(np.dot(vector, vectors[j])) for j in others]
        similarities.append(max(scores))

    return normalize_scores(similarities)


def get_segment_rms_energy(filepath, segments):
    try:
        audio, sr = torchaudio.load(filepath)
        if audio.ndim == 2:
            mono = audio.mean(dim=0).cpu().numpy()
        else:
            mono = audio.cpu().numpy()
    except Exception:
        return np.ones(len(segments), dtype=np.float32) * 0.5

    mono = np.asarray(mono, dtype=np.float32).reshape(-1)
    if len(mono) == 0:
        return np.ones(len(segments), dtype=np.float32) * 0.5

    rms_values = []
    window = max(1, int(sr * 0.5))
    for seg in segments:
        start = max(0, int(round(seg.start * sr)))
        end = min(len(mono), int(round(seg.end * sr)))
        if end <= start:
            rms_values.append(0.0)
            continue
        samples = mono[start:end]
        if len(samples) >= window:
            usable = len(samples) - (len(samples) % window)
            blocks = samples[:usable].reshape(-1, window)
            rms = np.sqrt(np.mean(blocks * blocks, axis=1) + 1e-12)
        else:
            rms = np.asarray([np.sqrt(np.mean(samples * samples) + 1e-12)])
        rms_values.append(float(np.mean(rms)))

    return normalize_scores(rms_values)


def correct_verse_chorus_labels(segments, analysis_result, filepath, profile="balanced"):
    candidates = [seg for seg in segments if seg.label in ("verse", "chorus")]
    if not candidates:
        return segments

    activations = getattr(analysis_result, "activations", None) or {}
    label_activation = activations.get("label")
    fps = getattr(analysis_result, "activation_fps", None)
    embeddings = getattr(analysis_result, "embeddings", None)

    labels = getattr(allin1_infer, "HARMONIX_LABELS", (
        "start", "end", "intro", "outro", "break", "bridge",
        "inst", "solo", "verse", "chorus",
    ))

    label_matrix = None
    if isinstance(label_activation, np.ndarray):
        label_matrix = np.asarray(label_activation, dtype=np.float32)
        if label_matrix.ndim == 2:
            if label_matrix.shape[0] == len(labels):
                pass
            elif label_matrix.shape[1] == len(labels):
                label_matrix = label_matrix.T
            else:
                label_matrix = None

    if fps is None:
        fps = 100.0

    if label_matrix is not None and label_matrix.ndim == 2:
        embedding_frame_count = label_matrix.shape[1]
    else:
        track_end = max((seg.end for seg in segments), default=0.0)
        embedding_frame_count = int(round(track_end * fps))

    flattened_embeddings = flatten_embeddings(
        embeddings,
        embedding_frame_count,
    )
    repetition = get_segment_embedding_similarity(segments, flattened_embeddings, fps)
    energy = get_segment_rms_energy(filepath, segments)

    verse_index = labels.index("verse")
    chorus_index = labels.index("chorus")
    corrected = list(segments)
    profile_key = profile if profile in CONFIDENCE_PROFILES else "balanced"
    settings = CONFIDENCE_PROFILES[profile_key]

    for i, seg in enumerate(segments):
        if seg.label not in ("verse", "chorus"):
            continue
        duration = seg.end - seg.start
        if duration < settings["min_duration_sec"]:
            continue

        if label_matrix is not None:
            start_frame = max(0, int(round(seg.start * fps)))
            end_frame = min(label_matrix.shape[1], int(round(seg.end * fps)))
            if end_frame > start_frame:
                model_verse = float(label_matrix[verse_index, start_frame:end_frame].mean())
                model_chorus = float(label_matrix[chorus_index, start_frame:end_frame].mean())
            else:
                model_verse = 0.5
                model_chorus = 0.5
        else:
            model_verse = 0.5
            model_chorus = 0.5

        if max(model_verse, model_chorus) < settings["min_model_prob"]:
            continue

        model_margin = abs(model_chorus - model_verse)
        if model_margin < settings["min_model_margin"]:
            continue

        w_model = settings["w_model"]
        w_rep = settings["w_repetition"]
        w_energy = settings["w_energy"]
        verse_score = w_model * model_verse + w_rep * (1.0 - repetition[i]) + w_energy * (1.0 - energy[i])
        chorus_score = w_model * model_chorus + w_rep * repetition[i] + w_energy * energy[i]

        if abs(chorus_score - verse_score) < settings["min_blend_margin"]:
            continue
        seg.label = "chorus" if chorus_score > verse_score else "verse"

    return corrected


def dedupe_cues_by_position(cues, tolerance_sec=0.05):
    if not cues:
        return cues

    priority = {
        "Intro": 9,
        "Verse": 8,
        "Chorus": 8,
        "Buildup": 7,
        "Drop": 7,
        "Break": 6,
        "Post": 5,
        "Outro": 4,
        "Trim": 1,
    }

    out = []
    for pos, name, color in sorted(cues, key=lambda x: x[0]):
        if not out:
            out.append((pos, name, color))
            continue

        prev_pos, prev_name, prev_color = out[-1]
        if abs(pos - prev_pos) <= tolerance_sec:
            keep_new = priority.get(name, 0) >= priority.get(prev_name, 0)
            if keep_new:
                out[-1] = (pos, name, color)
            continue

        out.append((pos, name, color))

    return out


def harmonize_cue_colors_by_label(cues):
    if not cues:
        return cues

    canonical_color = {}
    out = []
    for pos, name, color in cues:
        key = str(name).strip().casefold()
        if key and key not in canonical_color:
            canonical_color[key] = color
        out.append((pos, name, canonical_color.get(key, color)))
    return out


def apply_cue_color_mode(cues, mode):
    if mode == "slot":
        return [
            (pos, name, PAD_CUE_COLORS[i % len(PAD_CUE_COLORS)])
            for i, (pos, name, _color) in enumerate(cues)
        ]
    return harmonize_cue_colors_by_label(cues)


def refine_labels(segments, cue_styles):
    raw_to_key = {
        "start": "trim", "intro": "intro", "verse": "verse",
        "bridge": "break", "break": "break", "chorus": "chorus",
        "inst": "drop", "outro": "outro",
    }
    cues = []
    for i, seg in enumerate(segments):
        raw = seg.label
        prev_raw = segments[i - 1].label if i > 0 else None
        next_raw = segments[i + 1].label if i + 1 < len(segments) else None
        if raw == "end":
            continue
        elif raw in ("bridge", "break") and next_raw in ("chorus", "inst"):
            key = "buildup"
        elif raw == "inst" and prev_raw == "chorus" and (seg.end - seg.start) <= 16.0:
            key = "post"
        else:
            key = raw_to_key.get(raw)

        if key and key in cue_styles:
            label, color = cue_styles[key]
        else:
            label, color = raw.capitalize(), "#CCCCCC"

        if cues and cues[-1][1] == label and key != "trim":
            continue
        cues.append((seg.start, label, color))

    if len(cues) >= 2:
        first_pos, first_label, _ = cues[0]
        second_pos, second_label, _ = cues[1]
        if first_label == cue_styles["trim"][0] and second_label == cue_styles["intro"][0] and (second_pos - first_pos) <= 8.0:
            cues = cues[1:]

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
def write_rekordbox_xml(xml_out_path, tracks_data):
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<DJ_PLAYLISTS Version="1.0.0">',
        '  <PRODUCT Name="AI-DJ-AutoCue" Version="1.1.0" Company="peter2k7" />',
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
        gp = next((p for p in song.findall("Poi") if p.get("Type") == "beatgrid"), None)
        if gp is not None and gp.get("Pos"):
            try:
                meta["grid_anchor"] = float(gp.get("Pos"))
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
        # Check external macOS drives (/Volumes/<DriveName>/VirtualDJ/database.xml)
        parts = abs_target.split(os.sep)
        if len(parts) > 2 and parts[1] == "Volumes":
            vol_db = os.path.join(os.sep, "Volumes", parts[2], "VirtualDJ", "database.xml")
            if os.path.exists(vol_db):
                return vol_db
        return os.path.expanduser("~/Library/Application Support/VirtualDJ/database.xml")


def snap_grid(pos, song_elem):
    scan = song_elem.find("Scan")
    gp = next((p for p in song_elem.findall("Poi") if p.get("Type") == "beatgrid"), None)
    if scan is None or gp is None or not scan.get("Bpm") or not gp.get("Pos"):
        return pos
    bar = float(scan.get("Bpm")) * 4.0
    anc = float(gp.get("Pos"))
    return max(0.0, anc + round((pos - anc) / bar) * bar)

def vdj_color_value(color):
    if isinstance(color, str):
        hc = color.strip()
        if hc.startswith("#") and len(hc) == 7:
            r = int(hc[1:3], 16)
            g = int(hc[3:5], 16)
            b = int(hc[5:7], 16)
            return str((255 << 24) | (r << 16) | (g << 8) | b)
        if hc.isdigit():
            return hc
    return str(color)


def song_has_aisec_loops(song_elem):
    for poi in song_elem.findall("Poi"):
        if poi.get("Type") == "loop" and (poi.get("Name") or "").startswith("[AISEC]"):
            return True
    return False


def remove_aisec_loops(xml_text, raw_fp):
    esc = raw_fp.replace("&", "&amp;").replace('"', "&quot;").replace("'", "&apos;")
    pat = re.compile(rf'(<Song\b[^>]*\bFilePath="{re.escape(esc)}"[^>]*>)(.*?)(</Song>)', re.DOTALL)
    def repl(m):
        body = re.sub(r'\s*<Poi\b[^>]*\bType="loop"[^>]*\bName="\[AISEC\][^"]*"[^>]*/>\s*', "\n  ", m.group(2))
        return f"{m.group(1)}{body.rstrip()}\n {m.group(3)}"
    return pat.subn(repl, xml_text, count=1)


def inject_xml(xml_text, raw_fp, pois):
    esc = raw_fp.replace("&", "&amp;").replace('"', "&quot;").replace("'", "&apos;")
    pat = re.compile(rf'(<Song\b[^>]*\bFilePath="{re.escape(esc)}"[^>]*>)(.*?)(</Song>)', re.DOTALL)
    def repl(m):
        body = re.sub(r'\s*<Poi\b[^>]*\bType="cue"[^>]*/>\s*', "\n  ", m.group(2))
        body = re.sub(r'\s*<Poi\b[^>]*\bType="loop"[^>]*\bName="\[AISEC\][^"]*"[^>]*/>\s*', "\n  ", body)
        lines = "\n".join(
            f'  <Poi Name="{xml_escape(n)}" Pos="{p:.3f}" Type="cue" Num="{i}" Color="{vdj_color_value(c)}" />'
            for i, (p, n, c) in enumerate(pois, 1)
        )
        return f"{m.group(1)}{body.rstrip()}\n{lines}\n {m.group(3)}"
    return pat.subn(repl, xml_text, count=1)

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
        self.root.geometry("650x600")
        self.root.configure(bg="#18181b")
        self.stop_event = threading.Event()
        self.cfg = load_config()

        st = ttk.Style()
        st.theme_use("clam")
        st.configure("TFrame", background="#18181b")
        st.configure("TLabel", background="#18181b", foreground="#f4f4f5", font=("Segoe UI", 10))
        st.configure("H.TLabel", font=("Segoe UI", 14, "bold"), foreground="#38bdf8")
        st.configure("TCheckbutton", background="#18181b", foreground="#f4f4f5", font=("Segoe UI", 10))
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
        ttk.Label(main, text="Customizable AI cue points for VirtualDJ, Serato DJ Pro & rekordbox").pack(anchor="w", pady=(0, 10))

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

        pfm = ttk.Frame(main)
        pfm.pack(fill="x", pady=(0, 8))
        ttk.Label(pfm, text="Confidence profile:").pack(side="left", padx=(0, 6))
        self.conf_profile_var = tk.StringVar(value=self.cfg.get("confidence_profile", "balanced"))
        ttk.Combobox(
            pfm,
            textvariable=self.conf_profile_var,
            values=list(CONFIDENCE_PROFILES.keys()),
            state="readonly",
            width=12,
        ).pack(side="left")

        color_frame = ttk.Frame(main)
        color_frame.pack(fill="x", pady=(0, 8))
        ttk.Label(color_frame, text="Cue colors:").pack(side="left", padx=(0, 6))
        self.cue_color_mode_var = tk.StringVar(value=self.cfg.get("cue_color_mode", "section"))
        ttk.Radiobutton(
            color_frame,
            text="By section (same label = same color)",
            variable=self.cue_color_mode_var,
            value="section",
            command=self.update_color_preview,
        ).pack(side="left")
        ttk.Radiobutton(
            color_frame,
            text="By pad slot (each cue differs)",
            variable=self.cue_color_mode_var,
            value="slot",
            command=self.update_color_preview,
        ).pack(side="left", padx=(10, 0))
        self.color_preview = tk.Canvas(
            main,
            height=34,
            bg="#18181b",
            highlightthickness=0,
        )
        self.color_preview.pack(fill="x", pady=(0, 8))
        self.color_preview.bind("<Configure>", lambda _event: self.update_color_preview())
        self.root.after(0, self.update_color_preview)

        self.vdj_var = tk.BooleanVar(value=True)
        self.ser_var = tk.BooleanVar(value=True)
        self.rbx_var = tk.BooleanVar(value=False)
        self.ovr_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(main, text="VirtualDJ (database.xml - Close VDJ first)", variable=self.vdj_var).pack(anchor="w")
        ttk.Checkbutton(main, text="Serato DJ Pro (Embedded MP3/FLAC/AIFF tags)", variable=self.ser_var).pack(anchor="w")
        ttk.Checkbutton(main, text="rekordbox (Export ai_autocue_rekordbox.xml in target folder)", variable=self.rbx_var).pack(anchor="w")
        ttk.Checkbutton(main, text="Overwrite existing cues", variable=self.ovr_var).pack(anchor="w")

        bf = ttk.Frame(main)
        bf.pack(fill="x", pady=8)
        self.sbtn = ttk.Button(bf, text="Start AI Cue Scan", command=self.start)
        self.sbtn.pack(side="left", padx=(0, 6))
        self.xbtn = ttk.Button(bf, text="Stop", command=self.request_stop, state="disabled")
        self.xbtn.pack(side="left")

        self.prog = ttk.Progressbar(main, mode="determinate")
        self.prog.pack(fill="x", pady=6)
        self.logbox = tk.Text(main, height=11, bg="#09090b", fg="#a1a1aa", font=("Consolas", 9), relief="flat")
        self.logbox.pack(fill="both", expand=True)

    def open_cue_editor(self):
        def saved():
            self.update_color_preview()
            self.log("Saved custom cue labels and colors to config.json.")
        CueEditorDialog(self.root, self.cfg, saved)

    def update_color_preview(self):
        if not hasattr(self, "color_preview"):
            return
        width = max(320, self.color_preview.winfo_width())
        self.color_preview.delete("all")
        preview = [
            (0, "Trim", self.cfg["cues"]["trim"][1]),
            (1, "Verse", self.cfg["cues"]["verse"][1]),
            (2, "Chorus", self.cfg["cues"]["chorus"][1]),
            (3, "Verse", self.cfg["cues"]["verse"][1]),
            (4, "Chorus", self.cfg["cues"]["chorus"][1]),
            (5, "Buildup", self.cfg["cues"]["buildup"][1]),
            (6, "Chorus", self.cfg["cues"]["chorus"][1]),
            (7, "Outro", self.cfg["cues"]["outro"][1]),
        ]
        preview = apply_cue_color_mode(preview, self.cue_color_mode_var.get())
        gap = 4
        box_width = (width - gap * (len(preview) - 1)) / len(preview)
        for i, (_, name, color) in enumerate(preview):
            x1 = i * (box_width + gap)
            self.color_preview.create_rectangle(x1, 0, x1 + box_width, 30, fill=color, outline=color)
            self.color_preview.create_text(
                x1 + box_width / 2,
                15,
                text=name,
                fill="#000000",
                font=("Segoe UI", 8, "bold"),
            )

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
        self.log("Stop requested — finishing current track cleanly, then stopping...")

    def start(self):
        t = self.path_var.get().strip()
        if not t or not os.path.exists(t):
            messagebox.showerror("Error", "Select a valid file or folder first.")
            return
        selected_profile = self.conf_profile_var.get().strip().lower()
        selected_color_mode = self.cue_color_mode_var.get().strip().lower()
        if selected_profile not in CONFIDENCE_PROFILES:
            selected_profile = "balanced"
            self.conf_profile_var.set(selected_profile)
        if selected_color_mode not in ("section", "slot"):
            selected_color_mode = "section"
            self.cue_color_mode_var.set(selected_color_mode)

        needs_save = False
        if self.hf_var.get().strip() != self.cfg.get("hf_token", ""):
            self.cfg["hf_token"] = self.hf_var.get().strip()
            needs_save = True
        if selected_profile != self.cfg.get("confidence_profile", "balanced"):
            self.cfg["confidence_profile"] = selected_profile
            needs_save = True
        if selected_color_mode != self.cfg.get("cue_color_mode", "section"):
            self.cfg["cue_color_mode"] = selected_color_mode
            needs_save = True
        if needs_save:
            save_config(self.cfg)
        self.stop_event.clear()
        self.sbtn.config(state="disabled")
        self.xbtn.config(state="normal")
        self.logbox.delete("1.0", "end")
        threading.Thread(target=self.worker, args=(t,), daemon=True).start()

    def worker(self, target):
        exts = (".mp3", ".flac", ".aif", ".aiff", ".wav", ".m4a")
        files = [target] if os.path.isfile(target) else [
            os.path.join(r, f) for r, _, fs in os.walk(target) for f in fs if f.lower().endswith(exts)
        ]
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

        self.root.after(0, lambda: self.prog.config(maximum=max(1, len(files)), value=0))
        batch_start = time.perf_counter()

        for i, fp in enumerate(files, 1):
            if self.stop_event.is_set():
                self.log("Stopped by user.")
                break

            ent = lookup.get(os.path.normcase(os.path.abspath(fp)))
            if not self.ovr_var.get() and self.vdj_var.get() and ent and not self.ser_var.get() and not self.rbx_var.get():
                has_cues = any(p.get("Type") == "cue" for p in ent[1].findall("Poi"))
                has_aisec = song_has_aisec_loops(ent[1])
                if has_aisec:
                    xml_text, cleaned = remove_aisec_loops(xml_text, ent[0])
                    if cleaned:
                        with open(db_path, "w", encoding="utf-8-sig", newline="\r\n") as f:
                            f.write(xml_text)
                        self.log(f"[{i}/{len(files)}] Cleaned legacy [AISEC] loops: {os.path.basename(fp)}")
                if has_cues:
                    self.log(f"[{i}/{len(files)}] Skipping (already has cues): {os.path.basename(fp)}")
                    self.root.after(0, lambda v=i: self.prog.config(value=v))
                    continue

            meta = get_audio_meta(fp, ent)
            if meta["duration"] > 15 * 60:
                self.log(f"[{i}/{len(files)}] Skipping (> 15 min mix/file): {os.path.basename(fp)}")
                self.root.after(0, lambda v=i: self.prog.config(value=v))
                continue

            song_start = time.perf_counter()
            self.log(f"[{i}/{len(files)}] Analyzing: {os.path.basename(fp)}...")
            try:
                analysis = allin1_infer.analyze(
                    fp,
                    include_activations=True,
                    include_embeddings=True,
                )
                corrected_segments = correct_verse_chorus_labels(
                    analysis.segments,
                    analysis,
                    fp,
                    profile=self.conf_profile_var.get().strip().lower(),
                )
                cues = refine_labels(corrected_segments, self.cfg["cues"])
                if self.stop_event.is_set():
                    self.log("Stopped by user (discarded partial track).")
                    break
                if not cues:
                    continue

                snapped_cues = [
                    (p if (ent is None or n == self.cfg["cues"]["trim"][0]) else snap_grid(p, ent[1]), n, c)
                    for p, n, c in cues[:8]
                ]
                snapped_cues = dedupe_cues_by_position(snapped_cues)
                snapped_cues = apply_cue_color_mode(
                    snapped_cues,
                    self.cue_color_mode_var.get().strip().lower(),
                )
                snapped_cues = snapped_cues[:8]

                if self.ser_var.get() and fp.lower().endswith((".mp3", ".flac", ".aif", ".aiff")):
                    write_serato_cues(fp, snapped_cues)
                    self.log(f"  -> Serato tags saved: {[c[1] for c in snapped_cues]}")

                if self.vdj_var.get() and ent:
                    xml_text, ok = inject_xml(xml_text, ent[0], snapped_cues)
                    if ok:
                        with open(db_path, "w", encoding="utf-8-sig", newline="\r\n") as f:
                            f.write(xml_text)
                        self.log(f"  -> VDJ DB saved: {[p[1] for p in snapped_cues]}")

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

                elapsed = time.perf_counter() - song_start
                self.log(f"  -> Completed in {elapsed:.1f}s")
            except Exception as e:
                self.log(f"  -> Error: {e}")
            self.root.after(0, lambda v=i: self.prog.config(value=v))

        if self.rbx_var.get() and rbx_tracks:
            out_dir = os.path.dirname(target) if os.path.isfile(target) else target
            rbx_path = os.path.join(out_dir, "ai_autocue_rekordbox.xml")
            write_rekordbox_xml(rbx_path, rbx_tracks)
            self.log(f"Exported rekordbox XML ({len(rbx_tracks)} track(s)): {rbx_path}")

        if not self.stop_event.is_set():
            total_elapsed = time.perf_counter() - batch_start
            self.log(f"Done! Total time: {total_elapsed:.1f}s")
        self.root.after(0, lambda: (self.sbtn.config(state="normal"), self.xbtn.config(state="disabled")))

if __name__ == "__main__":
    r = tk.Tk()
    AutoCueApp(r)
    r.mainloop()
