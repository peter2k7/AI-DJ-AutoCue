# AI DJ Auto-Cue (VirtualDJ & Serato) v1.3.6

<img width="722" height="825" alt="image" src="https://github.com/user-attachments/assets/f87e5b0b-9fbe-4017-b90a-5f560f561c3e" />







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
- or customize colors and labels see Rekordbox support snapshot below

### Acknowledgments

- **`turbo` (`turbo-spectral`) Engine:** Custom GPU/CPU spectral novelty and sub-bass energy detector built natively with [PyTorch](https://pytorch.org) and [torchaudio](https://pytorch.org), inspired by checkerboard self-similarity novelty methods in Music Information Retrieval (Foote, 2000).
- **Deep-Learning Structure Analysis (`strict` / `balanced` / `fast`):** Powered by [All-In-One Music Structure Analysis](https://github.com) (`allin1-infer`, Taejun Kim & Juhan Nam) and Meta's [Demucs](https://github.com) source separation.
- **Audio & Tag Processing:** [FFmpeg](https://ffmpeg.org) and [Mutagen](https://readthedocs.io).
- Please review their licensing terms



## Snapshot of Virtual DJ
<img width="826" height="283" alt="image" src="https://github.com/user-attachments/assets/1dc51102-9c04-4602-a9d0-6abfce7adbfc" />


## Snapshot of Serato Pro
<img width="1020" height="224" alt="image" src="https://github.com/user-attachments/assets/dd74385f-d060-46f7-844d-8a8136fb5b5c" />


## Rekordbox support and you can customize colors and labels
<img width="1131" height="601" alt="image" src="https://github.com/user-attachments/assets/4c30fda0-842e-4876-9211-0444ba332201" />

## Features
- **VirtualDJ Support:** Writes cue points and labels directly into `database.xml` (automatically creates a `.bak` backup first) and snaps cues to your 4-beat bar grid.
- **Serato DJ Pro Support:** Embeds `Serato Markers2` tags with full cue names and RGB colors directly into `.mp3`, `.flac`, and `.aiff` files.
- **rekordbox XML Export:** Generates an `ai_autocue_rekordbox.xml` (`DJ_PLAYLISTS`) file ready to import into rekordbox 5, 6, or 7 with hotcues, RGB colors, and BPM grids.
- **Customizable Cue Labels & Colors:** Click **Customize Cues** inside the app to rename any cue type or pick custom hex colors via a visual color picker.
- **Confidence Profiles:** Choose `fast`, `balanced`, or `strict` confidence behavior to control how aggressively verse/chorus corrections are applied.
- **Cue Color Modes:** Choose consistent **section colors** (all Labeled cues share one color) or distinct **pad-slot colors**, with a live preview in the app.
- **Smart Mix Protection & Timers:** Automatically skips files longer than 15 minutes (such as long DJ mixes/podcasts), scans nested subfolders recursively, and displays per-song and total batch elapsed times.
- **Cross-Platform Desktop GUI:** Dark-mode interface with folder/file picker, progress bar, optional Hugging Face token saver, and clean stop button.
 
### Performance & Scan Controls

AI DJ Auto-Cue automatically detects your hardware (NVIDIA CUDA GPU VRAM, Apple Silicon MPS, or CPU thread count) at startup and fills in recommended defaults—while letting you adjust them anytime:

- **Workers (`rec` auto-detected):** Controls how many tracks are processed in parallel across worker threads.
  - **GPUs (CUDA / MPS):** Defaults to **`1`** worker so the GPU runs at full speed without thread contention or VRAM spikes (while a background thread pre-decodes the next track via FFmpeg).
  - **High-Core CPUs (12+ threads):** Defaults to **`2`** workers so multi-core processors can analyze multiple tracks concurrently. Increasing this manually on multi-core desktops can improve throughput at the cost of higher RAM/CPU usage.
- **Batch (`rec` auto-detected):** Controls how many tracks are grouped into a single neural network pass (`1` for ≤8 GB VRAM GPUs, `2` for 10–12 GB GPUs, `4` for 16 GB+ GPUs). Increasing above the recommended value may exceed GPU VRAM and slow down scans.
- **Confidence (`strict` / `balanced` / `fast` / `turbo`):**  
  - **`strict`:** Full 8-model ensemble (`harmonix-all`), filtering out micro-segments shorter than 8 seconds for clean structural cues.
  - **`balanced`:** Full 8-model ensemble (`harmonix-all`), keeping segments 4 seconds and longer.
  - **`fast`:** Single-model pass (`harmonix-fold0`) with all detected segments for faster large-library scans.
  - **`turbo`:** Single-model pass (`turbo-spectral`) skips heavy stem seperation for faster large-library scans.
- **Max min (`0 = off`):** Automatically skips tracks longer than the specified duration (e.g., long DJ mixes or podcasts).
  
- ### Analysis Engines & Confidence Profiles

Choose between deep-learning neural structure analysis or ultra-fast GPU spectral novelty detection directly from the **Confidence** dropdown:

- **`turbo` (~0.5s – 1.5s per track):** Ultra-fast pure-PyTorch GPU/CPU spectral novelty and sub-bass energy detector. Skips heavy stem separation to scan thousands of tracks in minutes while locking `Intro`, `Buildup`, `Drop`, `Break`, `Chorus`, and `Outro` cues onto 4-bar DJ phrase boundaries and sub-bass kick entries.
- **`fast` (~20s – 25s per track):** Single-model deep-learning pass (`harmonix-fold0`) using Demucs 4-stem separation + All-In-One structure detection, keeping all detected structural transitions.
- **`balanced` (~25s – 60s per track):** Full 8-model deep-learning ensemble (`harmonix-all`), filtering out micro-transitions shorter than 4 seconds for clean mix points.
- **`strict` (~25s – 90s per track):** Full 8-model deep-learning ensemble (`harmonix-all`), filtering out transitions shorter than 8 seconds so only major song sections (`Intro`, `Verse`, `Buildup`, `Drop`, `Chorus`, `Outro`) are tagged.

> **Tip:** All modes automatically snap cue points to your VirtualDJ beatgrid's 4-bar phrase boundaries (`16 beats`) and align `Drop` / `Chorus` cues to the exact sub-bass downbeat when beatgrid metadata is available.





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
4. Select your target DJ software (**VirtualDJ**, **Serato DJ Pro**, and/or **rekordbox**) and click **Start AI Cue Scan**.
5. **Importing into DJ Software:**
   - **VirtualDJ:** Reopen VirtualDJ to see your color-coded hotcues on the waveform.  *NOTE: Set getCueFromTags in Options of VDJ to 'Always'
   - **Serato DJ Pro:** Click **Rescan ID3 Tags** in the Files panel (or load tracks onto a deck).
   - **rekordbox:** Go to **File > Import > Import Collection in XML format** and select `ai_autocue_rekordbox.xml` inside your scanned folder.
 
Would love feedback from anyone who tests it on their library—especially on how the Buildup / Drop detection feels across different genres!
