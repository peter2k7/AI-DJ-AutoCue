# AI DJ Auto-Cue (VirtualDJ & Serato) v1.9.1

<img width="1002" height="872" alt="image" src="https://github.com/user-attachments/assets/20fe0738-45a1-4d81-9681-037b02c42015" />










Automatically analyzes your music using AI music structure detection and places color-coded, beatgrid-aligned DJ cue points:
- **Trim** (White)
- **Intro** (Green)
- **Verse** (Blue)
- **Groove** (Teal)
- **Buildup** (Orange)
- **Drop** (Red)
- **Break** (Purple)
- **Breakdown** (Fuschia)
- **Chorus** (Pink)
- **Post** (Light Pink)
- **Outro** (Cyan)
- or customize colors and labels see Rekordbox support snapshot below

## Download Standalone Apps (No Python Required)
  **[Download Latest Release (`v1.9.1`)](https://github.com)**
  - **Windows:** Download `AI-DJ-AutoCue-Windows-x64.zip`, extract it, and run `AI-DJ-AutoCue.exe` *(if SmartScreen prompts, click **More info -> Run anyway**)*.
  - **macOS (Apple Silicon):** Download `AI-DJ-AutoCue-macOS-arm64.zip`, unzip it, and open `AI-DJ-AutoCue.app` *(if Gatekeeper prompts, right-click -> **Open -> Open**)*.


## Acknowledgments

- **`TurboCueNet` & `turbo-spectral`:** Custom PyTorch neural architecture and spectral novelty engine built with [PyTorch](https://pytorch.org) and [torchaudio](https://pytorch.org).
- **Deep-Learning Structure & Stem Models:** Powered by [All-In-One Music Structure Analysis](https://github.com) (`allin1-infer`, Taejun Kim & Juhan Nam) and Meta's [Demucs](https://github.com) (`htdemucs`).
- **Audio, Playback & Tag Processing:** [mpv](https://mpv.io/) provides persistent low-latency playback and instant IPC seeking, [FFmpeg](https://ffmpeg.org) handles waveform/model decoding, and [Mutagen](https://readthedocs.io) handles tags.
- **Drag & Drop:** [tkinterdnd2](https://pypi.org/project/tkinterdnd2/) supplies native file-drop support for the main window and cue overlay.
- Please review their licensing terms



## Snapshot of Virtual DJ
<img width="826" height="283" alt="image" src="https://github.com/user-attachments/assets/1dc51102-9c04-4602-a9d0-6abfce7adbfc" />


## Snapshot of Serato Pro
<img width="1020" height="224" alt="image" src="https://github.com/user-attachments/assets/dd74385f-d060-46f7-844d-8a8136fb5b5c" />


## Rekordbox support and you can customize colors and labels
<img width="1500" height="930" alt="image" src="https://github.com/user-attachments/assets/447403f7-d740-4c19-9c23-92b97be01bc6" />



## Features
- **VirtualDJ Support:** Writes up to 12 cue points and labels directly into `database.xml` (automatically creates a `.bak` backup first), preserves repeated Verse/Chorus sections, and snaps cues to your 4-beat bar grid. Serato and rekordbox exports remain capped at their 8-point format workflow.
- **Section-Bar Companion Overlay:** Open compact, canvas-only section timelines with real waveform detail and smoothly moving playheads. Left-click a cue marker to rename it, drag it to move it, right-click a marker to delete it, or right-click empty waveform space to add a cue. New custom labels receive distinct reusable colors, edits synchronize to VirtualDJ, and zoom/visual scale/opacity can be linked across decks.
- **Standalone Cue Player:** Enable player mode to open one audio overlay without VirtualDJ. mpv provides stable play/pause, volume, and instant cue seeking; files can be dropped directly onto the main window or overlay. Cue labels are clickable, edits flush to VirtualDJ database.xml and checked Serato/rekordbox targets, and the player remains one persistent process.
- **Auto Turbo on Track Load:** Network Control can analyze uncued tracks automatically. Existing saved cues are preserved and empty pads are filled unless **Overwrite existing cues / stems** is enabled.
- **Serato DJ Pro Support:** Embeds `Serato Markers2` tags with full cue names and RGB colors directly into `.mp3`, `.flac`, and `.aiff` files.
- **rekordbox XML Export:** Generates an `ai_autocue_rekordbox.xml` (`DJ_PLAYLISTS`) file ready to import into rekordbox 5, 6, or 7 with hotcues, RGB colors, and BPM grids.
- **Customizable Cue Labels & Colors:** Click **Customize Cues** inside the app to rename any cue type or pick custom hex colors via a visual color picker.
- **Confidence Profiles:** Choose `fast`, `balanced`, or `strict`; Turbo additionally compares mel-spectrum repetition and vocal-like energy so Groove is assigned to genuinely low-vocal instrumental repetition rather than all repeated Chorus/Verse regions.
- **Cue Color Modes:** Choose consistent **section colors** (all Labeled cues share one color) or distinct **pad-slot colors**, with a live preview in the app.
- **Smart Mix Protection & Timers:** Turbo is the default analysis profile and automatically skips files longer than 10 minutes (such as long DJ mixes/podcasts), scans nested subfolders recursively, and displays per-song and total batch elapsed times.
- **Cross-Platform Desktop GUI:** Dark-mode interface with folder/file picker, progress bar, optional Hugging Face token saver, and clean stop button.

### Performance & Scan Controls

AI DJ Auto-Cue automatically detects your hardware (NVIDIA CUDA GPU VRAM, Apple Silicon MPS, or CPU thread count) at startup and fills in recommended defaults—while letting you adjust them anytime:

- **4 Speed & Accuracy Profiles:**
  - **`turbo` (`TurboCueNet`):** Custom-trained PyTorch 1D-ResNet + BiGRU neural network (`turbo_cuenet.pt`) running at **~0.5 seconds per track** on GPU (`~1.5s` on CPU) with automatic fallback to `turbo-spectral`.
  - **`fast` (`harmonix-fold0`):** Demucs source separation + single-fold Harmonix deep-learning structure model.
  - **`balanced` (`harmonix-all`):** Full 8-model Harmonix ensemble + Demucs source separation (`>= 4s` minimum section length).
  - **`strict` (`harmonix-all`):** Full 8-model Harmonix ensemble with clean DJ macro-section filtering (`>= 8s` minimum section length).
- **Multi-DJ Cue & Color Sync:**
  - **VirtualDJ (`database.xml`):** Writes `<Poi Type="cue">` points with automatic `.bak` backup, 5-track incremental saves, and **32-bit unsigned ARGB** colors (`By section` or `By pad slot`).
  - **Serato DJ Pro:** Embeds `Serato Markers2` (`CUE` + `COLOR`) directly into **MP3 (ID3 GEOB)**, **FLAC**, and **AIFF** tags while preserving original file timestamps (`os.utime`).
  - **rekordbox:** Exports a ready-to-import `ai_autocue_rekordbox.xml` playlist with `<TEMPO>` beatgrid anchors and RGB `<POSITION_MARK>` hot cues.
- **Beatgrid & Sub-Bass Drop Snapping:**
  - Snaps detected transitions onto VirtualDJ's beatgrid (`beatgrid` / `cutStart` / `Phase`) and aligns `Drop` and `Chorus` cues onto the exact bar where sub-bass energy surges.
- **Pre-Computed DJ Stems Export:**
  - **VirtualDJ 5-Stem (`.vdjstems`):** Generates native 5-stream Matroska AAC sidecars (`vocal`, `hihat`, `bass`, `instruments`, `kick`) using the original track's sample rate, clearing stream-default flags, and stamping the exact Windows VirtualDJ `2026.9746.stems2` signature observed on native prepared stems. Existing invalid sidecars are regenerated automatically; close and reopen VirtualDJ so it refreshes prepared-stem cache indicators.
  - **Universal 4-Stem 320kbps MP3s:** Exports `Stems/<TrackName>/vocals.mp3`, `drums.mp3`, `bass.mp3`, and `melody.mp3` for mashups, acapellas, and instrumentals in Serato DJ Pro, rekordbox, or any DAW.
- **Customizable Cue Labels & Colors:**
  - Rename any of the 11 cue types (`Trim`, `Intro`, `Verse`, `Groove`, `Buildup`, `Drop`, `Break`, `Breakdown`, `Chorus`, `Post`, `Outro`) and pick custom hex colors with a live 8-pad preview bar.
- **Live Overlays linked to Virtual DJ**
  - View, rename, add, delete, drag, and scrub section cue points in real time. Click a bottom cue label to jump directly to that cue, with a running timestamp above the playhead.
  - Play/pause controls, edge-to-edge smooth scrolling, pronounced waveform bars, and stable cue labels.
  - Two waveform types: Centered and Flat Bottom.
  - Link zoom, visual scale, and opacity across all configured decks.
  - Enable **Auto Turbo on uncued load** to preserve existing cues and fill empty pads, or enable overwrite mode for a full replacement.
- **Standalone Cue Player Mode**
  - No VirtualDJ connection required; opens one overlay for local cue editing.
  - Drag audio files onto either the main window or overlay, then play, pause, seek, scrub, and adjust volume through the persistent mpv engine.
  - Cue changes persist to VirtualDJ `database.xml`, Serato tags, and rekordbox XML according to the checked export targets.
  - Zoom feature and resizable windows.

    <img width="1915" height="992" alt="t456MzBvmJ" src="https://github.com/user-attachments/assets/0495ab77-4fbf-4b40-b0ed-aec38f1e4686" />

    <img width="1002" height="872" alt="Vqh3cBQIK4" src="https://github.com/user-attachments/assets/5a06723d-bbc5-46da-806f-f53f5e6c502a" />



  - Play/Pause buttons in Overlay

    <img width="1715" height="401" alt="image" src="https://github.com/user-attachments/assets/94749608-d07e-49ea-a00b-40e337ee819b" />

  - Scrub feature: click and drag horizontally through the waveform.
    <img width="1916" height="732" alt="image" src="https://github.com/user-attachments/assets/f0df709b-971e-4ae5-b1b1-aeb288c9541c" />

- ### Analysis Engines & Confidence Profiles

Choose between deep-learning neural structure analysis or ultra-fast GPU spectral novelty detection directly from the **Confidence** dropdown:

- **`turbo` (~0.5s – 1.5s per track):** Ultra-fast pure-PyTorch GPU/CPU spectral novelty and sub-bass energy detector. Skips heavy stem separation to scan thousands of tracks in minutes while locking `Intro`, `Buildup`, `Drop`, `Break`, `Chorus`, and `Outro` cues onto 4-bar DJ phrase boundaries and sub-bass kick entries.
- **`fast` (~20s – 25s per track):** Single-model deep-learning pass (`harmonix-fold0`) using Demucs 4-stem separation + All-In-One structure detection, keeping all detected structural transitions.
- **`balanced` (~25s – 60s per track):** Full 8-model deep-learning ensemble (`harmonix-all`), filtering out micro-transitions shorter than 4 seconds for clean mix points.
- **`strict` (~25s – 90s per track):** Full 8-model deep-learning ensemble (`harmonix-all`), filtering out transitions shorter than 8 seconds so only major song sections (`Intro`, `Verse`, `Buildup`, `Drop`, `Chorus`, `Outro`) are tagged.
- ** Note: Times based on NVIDIA RTX 3070 GPU; CPU-only times are ~3x slower.

> **Tip:** All modes automatically snap cue points to your VirtualDJ beatgrid's 4-bar phrase boundaries (`16 beats`) and align `Drop` / `Chorus` cues to the exact sub-bass downbeat when beatgrid metadata is available.

## Training / Fine-Tuning `TurboCueNet` (`train_turbo_model.py`)

The trainer resumes the existing 70-input-feature, 160-unit, four-residual-block architecture and adds backward-compatible genre conditioning. Old checkpoints continue to work with a zero-initialized genre embedding. Training mode includes an **Auto-detect** option plus DJ-oriented genre families: Electronic/Dance, Hip-Hop/Rap, Pop, R&B/Soul/Funk, Rock/Metal, Latin, Reggae/Dancehall/Afro, Country/Folk, Gospel/Worship, Jazz/Blues, and Classical/Cinematic. Raw genre tags and common subgenre aliases are normalized into those families; unknown tags use the shared Other model.

The equivalent source-code command is:

```bash
python train_turbo_model.py --db "D:\VirtualDJ\database.xml" --epochs 35 --min-cues 6 --genre "Auto-detect"
```

Choose a named `--genre` value to fine-tune only that family. At inference time, Auto-Cue reads VirtualDJ or embedded genre metadata and applies the matching conditioning automatically.

Retraining needs at least 10 valid tracks with corrected cues. Restart AI Auto-Cue after training so the new checkpoint is loaded.


<img width="1002" height="872" alt="3GzRacB3b8" src="https://github.com/user-attachments/assets/a76e6008-d225-4589-a2c0-a35ae2ca3dc0" />


---

## Requirements
- **Windows 10 / 11 (64-bit)** or **macOS (Apple Silicon M1–M4 & Intel)**
- **Python 3.10 – 3.13** ([Download from python.org](https://python.org) — on Windows, check **"Add Python to PATH"** during setup)
- *(Optional)* NVIDIA GPU (Windows CUDA) or Apple Silicon GPU (macOS MPS) for fast ~3-second track analysis (also runs on CPU)

---

## Quick Installation (Windows)
1. Click the green **Code** button at the top of this page and select **Download ZIP** (or download the latest release from **Releases**).
2. Extract the ZIP folder anywhere on your PC.
3. Double-click **`install.bat`** and wait for FFmpeg, PyTorch (auto-detects NVIDIA GPUs), `all-in-one-infer`, and `mutagen` to finish installing.
4. Double-click **`run.bat`** anytime to launch **AI DJ Auto-Cue**!

---

## Quick Installation (macOS — Apple Silicon & Intel)
1. Click **Code -> Download ZIP** (or download from **Releases**) and extract the folder.
2. Open **Terminal**, type `cd ` (with a space), drag the extracted folder into the Terminal window, and press **Enter**.
3. Run the installer once:
   ```bash
   chmod +x install.sh run.command && ./install.sh
   ```
   *(If Homebrew is installed, `install.sh` automatically checks/installs FFmpeg; otherwise install FFmpeg first via `brew install ffmpeg`.)*
4. Double-click **`run.command`** in Finder anytime to launch **AI DJ Auto-Cue**!
   *(Tip: If macOS Gatekeeper warns on first double-click, right-click `run.command` -> **Open** once).*

---

## How to Use
1. **VirtualDJ Users:** Close VirtualDJ completely before scanning so it doesn't overwrite `database.xml` on exit, and ensure tracks have been scanned in VirtualDJ at least once so a beatgrid exists.
2. Click **Folder** (scans all nested subfolders automatically) or **File** to select your music.
3. *(Optional)* Click **Customize Cues** to edit cue names/colors, or paste a free [Hugging Face Read Token](https://huggingface.co) and click **Save Token**.
4. Select your target DJ software (**VirtualDJ**, **Serato DJ Pro**, and/or **rekordbox**), or enable only **Show live section-bar companion overlay** for analysis without writing cue files. Toggling that checkbox opens/closes the overlay; then click **Start AI Cue Scan**. The overlay track selector lets you switch among tracks scanned in the current session.
5. **Live VirtualDJ overlay:** Enable Network Control and **Sync VirtualDJ decks** in Overlay Settings. Polling runs at **30–60 Hz** and rendering at **30–60 FPS**. Drag cue markers to move them; right-click a marker to rename/delete it or right-click empty waveform space to add a cue. Use the linked-deck toggle to keep zoom, visual scale, and opacity matched across available decks.
6. **Standalone player:** Enable **Standalone player mode** or click **Open Cue Player**, then choose a file or drop an audio file onto the main window/overlay. Use PLAY/PAUSE and drag the waveform to scrub. Cue edits are saved to the checked VirtualDJ, Serato, and rekordbox targets when switching tracks or closing.
7. **Importing into DJ Software:**
   - **VirtualDJ:** Reopen VirtualDJ to see your color-coded hotcues on the waveform.  *NOTE: Set getCueFromTags in Options of VDJ to 'Always'
   - **Serato DJ Pro:** Click **Rescan ID3 Tags** in the Files panel (or load tracks onto a deck).
   - **rekordbox:** Go to **File > Import > Import Collection in XML format** and select `ai_autocue_rekordbox.xml` inside your scanned folder.

Would love feedback
