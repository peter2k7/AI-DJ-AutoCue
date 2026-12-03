# AI DJ Auto-Cue (VirtualDJ & Serato)

<img width="738" height="625" alt="image" src="https://github.com/user-attachments/assets/ead89491-4743-4c33-bf10-156b95952c9f" />

Automatically analyzes your music using AI music structure detection and places color-coded, beatgrid-aligned DJ cue points:
- **Trim** (White)
- **Intro** (Green)
- **Verse** (Blue)
- **Buildup** (Orange)
- **Drop** (Red)
- **Break** (Purple)
- **Chorus** (Pink)
- **Post** (Light Pink)
- **Outro** (Cyan)

## Snapshot of Virtual DJ
<img width="904" height="520" alt="image" src="https://github.com/user-attachments/assets/040f4803-2443-43ae-a2d0-6ffd97390077" />

## Snapshot of Serato Pro
<img width="1907" height="392" alt="image" src="https://github.com/user-attachments/assets/795b26d3-90bc-4b41-bdf8-16a64a88ba71" />

## Features
- **VirtualDJ Support:** Writes cue points and labels directly into `database.xml` (automatically creates a `.bak` backup first) and snaps cues to your 4-beat bar grid.
- **Serato DJ Pro Support:** Embeds `Serato Markers_` and `Serato Markers2` tags directly into `.mp3`, `.flac`, and `.aiff` files.
- **Desktop GUI:** Simple dark-mode interface with folder/file picker, progress bar, optional Hugging Face token saver, and clean stop button.

## Added Rekordbox support and you can customize colors and labels
<img width="1131" height="601" alt="image" src="https://github.com/user-attachments/assets/4c30fda0-842e-4876-9211-0444ba332201" />

## Requirements
- **Windows 10 / 11 (64-bit)**
- **Python 3.10 – 3.13 (64-bit)** ([Download from python.org](https://python.org) — check **"Add Python to PATH"** during setup)
- *(Optional)* NVIDIA GPU with CUDA for ~3-second track analysis (also works on CPU)

## Quick Installation
1. Click the green **Code** button at the top of this page and select **Download ZIP** (or clone the repo).
2. Extract the ZIP folder anywhere on your PC.
3. Double-click **`install.bat`** and wait for dependencies (FFmpeg, PyTorch, `all-in-one-infer`, `mutagen`) to finish installing.
4. Double-click **`run.bat`** to open the **AI DJ Auto-Cue** app!

## How to Use
1. **Close VirtualDJ** before scanning if you have the **VirtualDJ (`database.xml`)** checkbox enabled (so VirtualDJ doesn't overwrite the database on exit).
2. Make sure your tracks have already been scanned/analyzed in VirtualDJ at least once so a beatgrid exists.
3. Click **Folder** (or **File**) to pick your music, optionally paste a free [Hugging Face Read Token](https://huggingface.co) and click **Save Token**, and click **Start AI Cue Scan**.
4. Reopen VirtualDJ (or load your tracks in Serato DJ Pro) to see your cues! *NOTE: Set getCueFromTags in Options of VDJ to 'Always' 
