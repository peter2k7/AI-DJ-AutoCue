# AI DJ Auto-Cue (VirtualDJ & Serato) v1.3.4

<img width="860" height="822" alt="image" src="https://github.com/user-attachments/assets/3245c262-cea5-4b6e-b993-6375ad5257b0" />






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

## Acknowledgements
I want to thank openmirlab https://github.com/mir-aidj/all-in-one and mir-aidj https://github.com/openmirlab/all-in-one-infer for allowing the use of their code. 
Please visit their links to review their licensing terms.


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
- Manually select length of songs to be skipped or turn off by typing 0
- Pre-Filters songs to be skipped based on selected length of song.  Default is 10 min
- Added Cuda detection and recommends batch size to use for scanning folders/files.  User can also increase at their own risk.
- Smart VRAM / Hardware Auto-Detection Table
- - NVIDIA CUDA GPU (torch.cuda.get_device_properties(0).total_memory):
  - • ≥ 15 GB VRAM (e.g., RTX 3090 / 4080 / 4090 / A4000+): recommends 4
  - • ≥ 9.5 GB VRAM (e.g., RTX 3060 12GB / 3080 10GB / 4070 12GB): recommends 2
  - • < 9.5 GB VRAM (e.g., RTX 3070 Laptop 8GB / 3060 6GB / 4060 8GB): recommends 1 (avoids shared system RAM swapping!)
  - • Apple Silicon (mps) or CPU: recommends 1 (or 2 if unified RAM ≥ 24 GB on Apple Silicon).
- **Smart Mix Protection & Timers:** Automatically skips files longer than 15 minutes (such as long DJ mixes/podcasts), scans nested subfolders recursively, and displays per-song and total batch elapsed times.
- **Cross-Platform Desktop GUI:** Dark-mode interface with folder/file picker, progress bar, optional Hugging Face token saver, and clean stop button.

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
