import argparse
import glob
import hashlib
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

CUE_CLASSES = ["trim", "intro", "verse", "buildup", "drop", "break", "chorus", "post", "outro"]
LABEL_TO_IDX = {name: i for i, name in enumerate(CUE_CLASSES)}
NUM_CLASSES = len(CUE_CLASSES)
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
    for index, family in enumerate(GENRE_FAMILIES):
        if text == family.casefold():
            return index
    for alias in sorted(GENRE_ALIASES, key=len, reverse=True):
        if alias in text:
            return GENRE_ALIASES[alias]
    return 0

def find_ffmpeg():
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

def decode_audio(filepath, sr=44100):
    si = subprocess.STARTUPINFO() if os.name == "nt" else None
    if si:
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    cmd = [
        FFMPEG_BIN, "-v", "error", "-i", str(filepath),
        "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", str(sr), "-"
    ]
    raw = subprocess.check_output(cmd, startupinfo=si)
    mono = np.frombuffer(raw, dtype=np.float32).copy()
    return torch.from_numpy(mono), sr

def extract_features(filepath, device="cuda"):
    mono, sr = decode_audio(filepath, sr=44100)
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    with torch.inference_mode():
        x = mono.to(dev)
        hop = 1024  # ~43.07 frames/sec
        mel_tf = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr, n_fft=4096, hop_length=hop, n_mels=64, f_min=30.0, f_max=16000.0
        ).to(dev)
        raw_mel = torch.log1p(mel_tf(x))  # [64, T]
        T = raw_mel.shape[1]
        flux = torch.norm(F.pad(torch.clamp(raw_mel[:, 1:] - raw_mel[:, :-1], min=0.0), (1, 0)), dim=0, keepdim=True)
        rms = torch.sqrt(
            F.avg_pool1d(x.view(1, 1, -1) ** 2, kernel_size=2048, stride=hop, padding=1024).squeeze()[:T] + 1e-12
        )
        bass = raw_mel[:7, :].mean(dim=0, keepdim=True)
        mid = raw_mel[12:38, :].mean(dim=0, keepdim=True)
        high = raw_mel[44:, :].mean(dim=0, keepdim=True)
        perc = F.pad(torch.clamp(raw_mel[:, 1:] - raw_mel[:, :-1], min=0.0).mean(dim=0, keepdim=True), (1, 0))

        def norm(t):
            return (t - t.mean(dim=-1, keepdim=True)) / (t.std(dim=-1, keepdim=True) + 1e-6)

        feats = torch.cat([
            norm(raw_mel), norm(flux), norm(rms.unsqueeze(0)),
            norm(bass), norm(mid), norm(high), norm(perc),
        ], dim=0).cpu()  # [70, T]
    return feats, sr / float(hop)

class ResBlock1D(nn.Module):
    def __init__(self, channels, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=5, padding=2 * dilation, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=5, padding=2 * dilation, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x):
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.gelu(x + h)

class TurboCueNet(nn.Module):
    def __init__(self, in_features=70, hidden_dim=160, num_classes=NUM_CLASSES, num_genres=len(GENRE_FAMILIES)):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_features, hidden_dim, kernel_size=7, padding=3),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            ResBlock1D(hidden_dim, dilation=1),
            ResBlock1D(hidden_dim, dilation=2),
            ResBlock1D(hidden_dim, dilation=4),
            ResBlock1D(hidden_dim, dilation=8),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.15,
        )
        self.genre_embedding = nn.Embedding(num_genres, hidden_dim)
        nn.init.zeros_(self.genre_embedding.weight)
        self.sec_head = nn.Linear(hidden_dim, num_classes)
        self.bnd_head = nn.Linear(hidden_dim, 1)

    def forward(self, x, genre_id=None):
        h = self.blocks(self.stem(x))
        if genre_id is not None:
            h = h + self.genre_embedding(genre_id).view(-1, h.shape[1], 1)
        h_seq, _ = self.gru(h.transpose(1, 2))  # [B, T, H]
        sec_logits = self.sec_head(h_seq).transpose(1, 2)  # [B, C, T]
        bnd_logits = self.bnd_head(h_seq).squeeze(-1)      # [B, T]
        return sec_logits, bnd_logits
def parse_vdj_training_tracks(db_path, min_cues=4, scope=None, genre_filter="Auto-detect"):
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"VirtualDJ database not found: {db_path}")
    with open(db_path, "r", encoding="utf-8-sig") as f:
        root = ET.fromstring(f.read())
    drv = os.path.splitdrive(os.path.abspath(db_path))[0]
    samples = []
    scoped_paths = []
    for raw_scope in scope or []:
        scoped_paths.append(os.path.normcase(os.path.abspath(raw_scope)))

    def in_scope(filepath):
        if not scoped_paths:
            return True
        absolute = os.path.normcase(os.path.abspath(filepath))
        for root in scoped_paths:
            if absolute == root or absolute.startswith(root.rstrip("\\/") + os.sep):
                return True
        return False

    alias_map = {
        "trim": "trim", "start": "trim",
        "intro": "intro",
        "verse": "verse", "groove": "verse",
        "buildup": "buildup", "build": "buildup", "riser": "buildup",
        "drop": "drop", "inst": "drop", "instrumental": "drop",
        "break": "break", "bridge": "break", "breakdown": "break",
        "chorus": "chorus", "hook": "chorus", "vocal": "chorus",
        "post": "post", "post-chorus": "post",
        "outro": "outro", "end": "outro",
    }

    for song in root.findall("Song"):
        rp = song.get("FilePath")
        if not rp:
            continue
        fp = (drv + rp) if (os.name == "nt" and rp.startswith("\\")) else rp
        if not os.path.exists(fp) or not in_scope(fp):
            continue
        tags = song.find("Tags")
        raw_genre = tags.get("Genre", "") if tags is not None else ""
        genre_id = normalize_genre(raw_genre)
        if genre_filter and genre_filter != "Auto-detect" and GENRE_FAMILIES[genre_id] != genre_filter:
            continue
        infos = song.find("Infos")
        dur = float(infos.get("SongLength", 0)) if infos is not None else 0.0
        if dur < 30.0 or dur > 900.0:
            continue

        cues = []
        for p in song.findall("Poi"):
            if p.get("Type") != "cue" or not p.get("Pos"):
                continue
            raw_name = (p.get("Name") or "").strip().lower()
            mapped = alias_map.get(raw_name)
            if mapped is None:
                for k, v in alias_map.items():
                    if k in raw_name:
                        mapped = v
                        break
            if mapped is not None:
                cues.append((float(p.get("Pos")), LABEL_TO_IDX[mapped]))

        cues.sort(key=lambda x: x[0])
        if len(cues) >= min_cues:
            samples.append((fp, dur, cues, genre_id))
    return samples

def build_targets(num_frames, fps, cues):
    sec_target = torch.full((num_frames,), fill_value=LABEL_TO_IDX["verse"], dtype=torch.long)
    bnd_target = torch.zeros((num_frames,), dtype=torch.float32)

    for idx, (pos_sec, cls_id) in enumerate(cues):
        f0 = max(0, min(num_frames - 1, int(round(pos_sec * fps))))
        f1 = num_frames if (idx + 1 >= len(cues)) else max(f0 + 1, min(num_frames, int(round(cues[idx + 1][0] * fps))))
        sec_target[f0:f1] = cls_id

        # Smooth Gaussian boundary target (+/- 0.75s window)
        rad = max(2, int(round(fps * 0.75)))
        for offset in range(-rad, rad + 1):
            fi = f0 + offset
            if 0 <= fi < num_frames:
                val = float(np.exp(-0.5 * (offset / (rad * 0.45)) ** 2))
                if val > bnd_target[fi]:
                    bnd_target[fi] = val
    return sec_target, bnd_target

def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training TurboCueNet on: {device.upper()}")
    samples = parse_vdj_training_tracks(args.db, min_cues=args.min_cues, scope=args.scope, genre_filter=args.genre)
    print(f"Found {len(samples)} labeled tracks in {args.db}")
    if len(samples) < 10:
        print("Need at least 10 cued tracks in VirtualDJ database.xml to train. Scan a folder with 'strict' or 'balanced' first!")
        return

    cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_cache")
    os.makedirs(cache_dir, exist_ok=True)

    dataset = []
    t0 = time.perf_counter()
    for i, (fp, dur, cues, genre_id) in enumerate(samples, 1):
        h = hashlib.md5(os.path.abspath(fp).encode("utf-8")).hexdigest()
        cpath = os.path.join(cache_dir, f"{h}.pt")
        cached = None
        if os.path.exists(cpath):
            cached = torch.load(cpath, weights_only=True)
        if cached is not None and int(cached[0].shape[0]) == 70:
            feats, fps = cached
        else:
            try:
                feats, fps = extract_features(fp, device=device)
                torch.save((feats, fps), cpath)
            except Exception as e:
                print(f"  [Skip] {os.path.basename(fp)}: {e}")
                continue
        sec_y, bnd_y = build_targets(feats.shape[1], fps, cues)
        dataset.append((feats, sec_y, bnd_y, genre_id))
        if i % 25 == 0 or i == len(samples):
            print(f"  Cached/loaded {i}/{len(samples)} tracks ({time.perf_counter() - t0:.1f}s)")

    model = TurboCueNet(in_features=70, hidden_dim=160, num_classes=NUM_CLASSES).to(device)
    checkpoint_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "turbo_cuenet.pt")
    if os.path.exists(checkpoint_path):
        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if int(checkpoint.get("in_features", 70)) == 70 and int(checkpoint.get("hidden_dim", 160)) == 160:
                model.load_state_dict(checkpoint["state_dict"], strict=False)
                print(f"Loaded existing TurboCueNet for fine-tuning: {checkpoint_path}")
        except Exception as exc:
            print(f"[Warning] Could not resume existing checkpoint: {exc}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    bce_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([8.0], device=device))

    print(f"\nStarting training for {args.epochs} epochs on {len(dataset)} tracks...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = np.random.permutation(len(dataset))
        tot_loss, correct, total_frames = 0.0, 0, 0
        for idx in perm:
            feats, sec_y, bnd_y, genre_id = dataset[idx]
            x = feats.unsqueeze(0).to(device)
            gid = torch.tensor([genre_id], dtype=torch.long, device=device)
            sy = sec_y.unsqueeze(0).to(device)
            by = bnd_y.unsqueeze(0).to(device)

            optimizer.zero_grad()
            sec_logits, bnd_logits = model(x, gid)
            loss_sec = F.cross_entropy(sec_logits, sy)
            loss_bnd = bce_loss(bnd_logits, by)
            loss = loss_sec + (1.5 * loss_bnd)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            tot_loss += float(loss.item())
            preds = sec_logits.argmax(dim=1)
            correct += int((preds == sy).sum().item())
            total_frames += sy.numel()

        scheduler.step()
        acc = 100.0 * correct / max(1, total_frames)
        if epoch % 5 == 0 or epoch == 1 or epoch == args.epochs:
            print(f"Epoch {epoch:02d}/{args.epochs} | Loss: {tot_loss / len(dataset):.4f} | Frame Accuracy: {acc:.1f}%")

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "turbo_cuenet.pt")
    torch.save({
        "state_dict": model.state_dict(),
        "classes": CUE_CLASSES,
        "genre_families": GENRE_FAMILIES,
        "in_features": 70,
        "hidden_dim": 160,
    }, out_path)
    print(f"\nSaved trained model weights to: {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train TurboCueNet from VirtualDJ database cues")
    parser.add_argument("--db", default=r"D:\VirtualDJ\database.xml", help="Path to VirtualDJ database.xml")
    parser.add_argument("--epochs", type=int, default=35, help="Number of training epochs")
    parser.add_argument("--min-cues", type=int, default=4, help="Minimum cues per song to include in training")
    parser.add_argument("--scope", action="append", default=[], help="Restrict training to this audio file or folder (repeatable)")
    parser.add_argument("--genre", default="Auto-detect", help="Train only one genre family, or use Auto-detect")
    train(parser.parse_args())
