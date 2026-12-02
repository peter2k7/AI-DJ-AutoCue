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
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import xml.etree.ElementTree as ET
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
        bundled = os.path.join(sys._MEIPASS, "ffmpeg.exe")
        if os.path.exists(bundled):
            return bundled
    ff = glob.glob(
        os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\*FFmpeg*\**\bin\ffmpeg.exe"),
        recursive=True,
    )
    return ff[0] if ff else "ffmpeg"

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

LABEL_MAP = {
    "start":  ("Trim",   "#FFFFFF"),
    "intro":  ("Intro",  "#00FF66"),
    "verse":  ("Verse",  "#3399FF"),
    "bridge": ("Break",  "#AA55FF"),
    "break":  ("Break",  "#AA55FF"),
    "chorus": ("Chorus", "#FF3366"),
    "inst":   ("Drop",   "#FF3300"),
    "outro":  ("Outro",  "#00FFFF"),
}

def refine_labels(segments):
    cues = []
    for i, seg in enumerate(segments):
        raw = seg.label
        prev_raw = segments[i - 1].label if i > 0 else None
        next_raw = segments[i + 1].label if i + 1 < len(segments) else None
        if raw == "end":
            continue
        elif raw in ("bridge", "break") and next_raw in ("chorus", "inst"):
            label, color = "Buildup", "#FFAA00"
        elif raw == "inst" and prev_raw == "chorus" and (seg.end - seg.start) <= 16.0:
            label, color = "Post", "#FF88CC"
        else:
            label, color = LABEL_MAP.get(raw, (raw.capitalize(), "#CCCCCC"))
        if cues and cues[-1][1] == label and label != "Trim":
            continue
        cues.append((seg.start, label, color))
    return cues
def build_serato_markers_v1(cues):
    slots = bytearray()
    for idx in range(14):
        if idx < min(len(cues), 5):
            ms = max(0, int(round(cues[idx][0] * 1000)))
            hc = cues[idx][2]
            r, g, b = int(hc[1:3], 16), int(hc[3:5], 16), int(hc[5:7], 16)
            slots += struct.pack(
                ">B3sB3s6sBBBB", 0, ms.to_bytes(3, "big"), 0x7F,
                b"\x7F\x7F\x7F", b"\x00" * 6, 0, r, g, b
            ) + b"\x01\x00"
        else:
            slots += b"\x7F" * 8 + b"\x00" * 12
    return b"\x02\x05" + struct.pack(">I", 14) + bytes(slots) + b"\x00\xFF\xFF\xFF"

def build_serato_markers2(cues):
    entries = bytearray(b"\x01\x01")
    for idx, (pos_sec, name, hc) in enumerate(cues[:8]):
        ms = max(0, int(round(pos_sec * 1000)))
        r, g, b = int(hc[1:3], 16), int(hc[3:5], 16), int(hc[5:7], 16)
        nb = name.encode("utf-8") + b"\x00"
        payload = struct.pack(">BBIBBBBHH", 0, idx, ms, 0, r, g, b, 0, 0) + nb
        entries += b"CUE\x00" + struct.pack(">I", len(payload)) + payload
    entries += b"COLOR\x00" + struct.pack(">I", 4) + b"\x00\xFF\xFF\xFF\x00"
    b64 = base64.b64encode(bytes(entries))
    return b"\x01\x01" + b"\n".join(b64[i:i + 72] for i in range(0, len(b64), 72))

def write_serato_cues(filepath, cues):
    ext = os.path.splitext(filepath)[1].lower()
    v1, v2 = build_serato_markers_v1(cues), build_serato_markers2(cues)
    if ext == ".mp3":
        try:
            tags = ID3(filepath)
        except ID3NoHeaderError:
            tags = ID3()
        tags.delall("GEOB:Serato Markers_")
        tags.delall("GEOB:Serato Markers2")
        tags.add(GEOB(encoding=0, mime="application/octet-stream", desc="Serato Markers_", data=v1))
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
        a.tags.add(GEOB(encoding=0, mime="application/octet-stream", desc="Serato Markers_", data=v1))
        a.tags.add(GEOB(encoding=0, mime="application/octet-stream", desc="Serato Markers2", data=v2))
        a.save()

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), "config.json")

def load_hf_token():
    if os.path.exists(CONFIG_PATH):
        try:
            tok = json.load(open(CONFIG_PATH, "r", encoding="utf-8")).get("hf_token", "").strip()
            if tok:
                os.environ["HF_TOKEN"] = tok
            return tok
        except Exception:
            pass
    return os.environ.get("HF_TOKEN", "")

def save_hf_token(token):
    tok = token.strip()
    os.environ["HF_TOKEN"] = tok
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump({"hf_token": tok}, f)
        if os.name == "nt":
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            subprocess.Popen(["setx", "HF_TOKEN", tok], startupinfo=si)
    except Exception:
        pass

def get_audio_duration_sec(filepath, vdj_entry=None):
    if vdj_entry is not None:
        infos = vdj_entry[1].find("Infos")
        if infos is not None and infos.get("SongLength"):
            try:
                return float(infos.get("SongLength"))
            except ValueError:
                pass
    try:
        audio = MutagenFile(filepath)
        if audio is not None and getattr(audio, "info", None) is not None:
            return float(audio.info.length)
    except Exception:
        pass
    return 0.0

def get_db_path(target):
    drv = os.path.splitdrive(os.path.abspath(target))[0]
    ddb = os.path.join(drv + "\\", "VirtualDJ", "database.xml")
    return ddb if (drv and os.path.exists(ddb)) else os.path.expanduser(r"~\Documents\VirtualDJ\database.xml")

def snap_grid(pos, song_elem):
    scan = song_elem.find("Scan")
    gp = next((p for p in song_elem.findall("Poi") if p.get("Type") == "beatgrid"), None)
    if scan is None or gp is None or not scan.get("Bpm") or not gp.get("Pos"):
        return pos
    bar = float(scan.get("Bpm")) * 4.0
    anc = float(gp.get("Pos"))
    return max(0.0, anc + round((pos - anc) / bar) * bar)

def inject_xml(xml_text, raw_fp, pois):
    esc = raw_fp.replace("&", "&amp;").replace('"', "&quot;").replace("'", "&apos;")
    pat = re.compile(rf'(<Song\b[^>]*\bFilePath="{re.escape(esc)}"[^>]*>)(.*?)(</Song>)', re.DOTALL)
    def repl(m):
        body = re.sub(r'\s*<Poi\b[^>]*\bType="cue"[^>]*/>\s*', "\n  ", m.group(2))
        lines = "\n".join(
            f'  <Poi Name="{n}" Pos="{p:.3f}" Type="cue" Num="{i}" Color="{c}" />'
            for i, (p, n, c) in enumerate(pois, 1)
        )
        return f"{m.group(1)}{body.rstrip()}\n{lines}\n {m.group(3)}"
    return pat.subn(repl, xml_text, count=1)
class AutoCueApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI DJ Auto-Cue (VirtualDJ & Serato)")
        self.root.geometry("640x500")
        self.root.configure(bg="#18181b")
        self.stop_event = threading.Event()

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
        ttk.Label(main, text="Trim, Intro, Verse, Buildup, Drop, Break, Chorus, Post & Outro").pack(anchor="w", pady=(0, 10))

        pf = ttk.Frame(main)
        pf.pack(fill="x", pady=4)
        self.path_var = tk.StringVar()
        ttk.Entry(pf, textvariable=self.path_var).pack(side="left", fill="x", expand=True, padx=(0, 6))
        ttk.Button(pf, text="Folder", command=self.pick_folder).pack(side="left", padx=2)
        ttk.Button(pf, text="File", command=self.pick_file).pack(side="left")

        hf = ttk.Frame(main)
        hf.pack(fill="x", pady=(4, 8))
        ttk.Label(hf, text="HF Token (optional):").pack(side="left", padx=(0, 6))
        self.hf_var = tk.StringVar(value=load_hf_token())
        ttk.Entry(hf, textvariable=self.hf_var, show="*").pack(side="left", fill="x", expand=True, padx=(0, 6))
        ttk.Button(hf, text="Save Token", command=self.on_save_token).pack(side="left")

        self.vdj_var = tk.BooleanVar(value=True)
        self.ser_var = tk.BooleanVar(value=True)
        self.ovr_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(main, text="VirtualDJ (database.xml - Close VDJ first)", variable=self.vdj_var).pack(anchor="w")
        ttk.Checkbutton(main, text="Serato DJ Pro (Embedded MP3/FLAC/AIFF tags)", variable=self.ser_var).pack(anchor="w")
        ttk.Checkbutton(main, text="Overwrite existing cues", variable=self.ovr_var).pack(anchor="w")

        bf = ttk.Frame(main)
        bf.pack(fill="x", pady=8)
        self.sbtn = ttk.Button(bf, text="Start AI Cue Scan", command=self.start)
        self.sbtn.pack(side="left", padx=(0, 6))
        self.xbtn = ttk.Button(bf, text="Stop", command=self.request_stop, state="disabled")
        self.xbtn.pack(side="left")

        self.prog = ttk.Progressbar(main, mode="determinate")
        self.prog.pack(fill="x", pady=6)
        self.logbox = tk.Text(main, height=12, bg="#09090b", fg="#a1a1aa", font=("Consolas", 9), relief="flat")
        self.logbox.pack(fill="both", expand=True)

    def on_save_token(self):
        save_hf_token(self.hf_var.get())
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
        if self.hf_var.get().strip():
            save_hf_token(self.hf_var.get())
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

        if db_path and os.path.exists(db_path):
            shutil.copy2(db_path, db_path + ".bak")
            self.log(f"Backed up VDJ DB: {db_path}.bak")
            with open(db_path, "r", encoding="utf-8-sig") as f:
                xml_text = f.read()
            drv = os.path.splitdrive(db_path)[0]
            for s in ET.fromstring(xml_text).findall("Song"):
                rp = s.get("FilePath")
                if rp:
                    fp = drv + rp if rp.startswith("\\") else rp
                    lookup[os.path.normcase(os.path.abspath(fp))] = (rp, s)

        self.root.after(0, lambda: self.prog.config(maximum=max(1, len(files)), value=0))
        batch_start = time.perf_counter()

        for i, fp in enumerate(files, 1):
            if self.stop_event.is_set():
                self.log("Stopped by user.")
                break

            ent = lookup.get(os.path.normcase(os.path.abspath(fp)))
            if not self.ovr_var.get() and self.vdj_var.get() and ent and not self.ser_var.get():
                if any(p.get("Type") == "cue" for p in ent[1].findall("Poi")):
                    self.log(f"[{i}/{len(files)}] Skipping (already has cues): {os.path.basename(fp)}")
                    self.root.after(0, lambda v=i: self.prog.config(value=v))
                    continue

            dur_sec = get_audio_duration_sec(fp, ent)
            if dur_sec > 15 * 60:
                self.log(f"[{i}/{len(files)}] Skipping (> 15 min mix/file): {os.path.basename(fp)}")
                self.root.after(0, lambda v=i: self.prog.config(value=v))
                continue

            song_start = time.perf_counter()
            self.log(f"[{i}/{len(files)}] Analyzing: {os.path.basename(fp)}...")
            try:
                cues = refine_labels(allin1_infer.analyze(fp).segments)
                if self.stop_event.is_set():
                    self.log("Stopped by user (discarded partial track).")
                    break
                if not cues:
                    continue
                if self.ser_var.get() and fp.lower().endswith((".mp3", ".flac", ".aif", ".aiff")):
                    write_serato_cues(fp, cues)
                    self.log(f"  -> Serato tags saved: {[c[1] for c in cues[:8]]}")
                if self.vdj_var.get() and ent:
                    pois = [(p if n == "Trim" else snap_grid(p, ent[1]), n, c) for p, n, c in cues[:8]]
                    xml_text, ok = inject_xml(xml_text, ent[0], pois)
                    if ok:
                        with open(db_path, "w", encoding="utf-8-sig", newline="\r\n") as f:
                            f.write(xml_text)
                        self.log(f"  -> VDJ DB saved: {[p[1] for p in pois]}")
                elapsed = time.perf_counter() - song_start
                self.log(f"  -> Completed in {elapsed:.1f}s")
            except Exception as e:
                self.log(f"  -> Error: {e}")
            self.root.after(0, lambda v=i: self.prog.config(value=v))

        if not self.stop_event.is_set():
            total_elapsed = time.perf_counter() - batch_start
            self.log(f"Done! Total time: {total_elapsed:.1f}s")
        self.root.after(0, lambda: (self.sbtn.config(state="normal"), self.xbtn.config(state="disabled")))

if __name__ == "__main__":
    r = tk.Tk()
    AutoCueApp(r)
    r.mainloop()
