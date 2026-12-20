# AI DJ Auto-Cue (VirtualDJ & Serato) v3.0.0 ![logo](docs/images/logo.png)


![cue generator first](docs/images/cue-generator%20first.png)


## How AI DJ Auto-Cue Works

AI DJ Auto-Cue takes a local music file or folder, analyzes each track with an AI structure model or the faster TurboCueNet/spectral engine, and detects major song sections and DJ-friendly transitions. It aligns the generated cues to the track tempo and beatgrid, checks cue quality and confidence, and lets you review or edit the results in the Cue Editor before saving. Finally, it writes the cues to VirtualDJ, embeds them in Serato-compatible audio tags, exports a rekordbox XML library, or generates DJ stems; it also includes stem mixing, transition analysis, library watching, training, playback, undo/redo, and diagnostics tools.

## Downloads and Installation Modes
  **[Download the latest release](https://github.com/peter2k7/AI-DJ-AutoCue/releases/latest)**
  **[Download the v2.0.7 illustrated PDF User Manual](docs/AI-DJ-AutoCue-User-Manual-v2.0.7.pdf)**
  - **Windows Accelerated bootstrap (recommended):** Download `AI-DJ-AutoCue-Windows-Accelerated.exe` and run it. On NVIDIA it installs or reuses CUDA; on AMD/Intel it installs or reuses DirectML. First launch creates `C:\vdj-ai` and downloads Python 3.12, PyTorch/accelerator packages, FFmpeg, mpv, and the remaining dependencies (roughly **4 GB**). Later launches reuse the healthy runtime and only refresh the bundled app/model files.
  - **Windows NVIDIA CUDA source:** Download `AI-DJ-AutoCue-Windows-CUDA-Source.7z`, extract it with 7-Zip, run `install.bat` once, then launch with `run.bat` if you prefer the original manual setup.
  - **Windows GPU standalone:** Download `AI-DJ-AutoCue-Windows-GPU-Standalone.zip`, extract it, and run `AI-DJ-AutoCue-GPU.exe`. This self-contained build uses the DirectML Turbo GPU path and does not require Python.
  - **Windows compact standalone:** Download `AI-DJ-AutoCue-Windows-x64-Compact.zip` and run `AI-DJ-AutoCue-Compact.exe`. It uses the compact ONNX/CPU Turbo path and is intended for the smallest download.
  - **macOS (Apple Silicon):** Download `AI-DJ-AutoCue-macOS-arm64.zip`, unzip it, and open `AI-DJ-AutoCue.app` *(if Gatekeeper prompts, right-click -> **Open -> Open**)*.

> **Choose one Windows mode:**
> - **Accelerated bootstrap EXE / installer (`run.bat`):** uses CUDA 12.4 on NVIDIA or DirectML on AMD/Intel, reuses a healthy existing runtime in `C:\vdj-ai`, and totals roughly 4 GB after first setup.
> - **GPU standalone EXE:** no Python setup; restores `torch-directml` Turbo inference and reports the detected GPU.
> - **Compact EXE:** no Python or CUDA setup; smallest download, with Turbo using the optimized CPU/ONNX path.
> - Shipping the CUDA runtime inside the standalone EXE/ZIP would make that release multi-gigabyte.


## Acknowledgments

- **Taejun Kim and Juhan Nam — All-In-One Music Structure Analysis:** the `allin1-infer` package provides deep-learning music structure inference used by the Fast, Balanced, and Strict profiles. Project: [All-In-One](https://github.com/TaejunKim/All-in-One).
- **Meta Research — Demucs:** `demucs-infer` / `htdemucs` supplies source separation for stem exports and the deep-learning analysis workflow. Project: [facebookresearch/demucs](https://github.com/facebookresearch/demucs).
- **PyTorch Foundation — PyTorch and torchaudio:** CPU/CUDA acceleration, tensor models, mel-spectrogram processing, and the custom `TurboCueNet` runtime. Projects: [PyTorch](https://pytorch.org/) and [torchaudio](https://pytorch.org/audio/).
- **ONNX / ONNX Runtime — DirectML stem acceleration:** optional Windows accelerated stem inference through ONNX Runtime DirectML. Projects: [ONNX](https://onnx.ai/) and [ONNX Runtime](https://onnxruntime.ai/).
- **mpv:** low-latency local playback and IPC seeking for the standalone cue player and dual-deck mixer. Project: [mpv](https://mpv.io/).
- **FFmpeg / FFprobe:** audio decoding, waveform extraction, stem encoding, MP3 export, and media-format probing. Project: [FFmpeg](https://ffmpeg.org/).
- **Mutagen:** embedded Serato `Markers2` metadata and MP3, FLAC, and AIFF tag preservation. Project: [quodlibet/mutagen](https://github.com/quodlibet/mutagen).
- **CustomTkinter and tkinterdnd2:** modern desktop controls and native drag-and-drop support. Projects: [TomSchimansky/CustomTkinter](https://github.com/TomSchimansky/CustomTkinter) and [pmgagne/tkinterdnd2](https://github.com/pmgagne/tkinterdnd2).
- **Hugging Face:** optional read-token access for model downloads. Project: [huggingface_hub](https://github.com/huggingface/huggingface_hub).
- **NumPy, SciPy, and Matplotlib:** numerical feature extraction and visualization support used by the analysis pipeline.
- **DJ platform formats:** VirtualDJ `database.xml`, Serato `Serato Markers2`, and rekordbox XML workflows are implemented for their respective public export/import formats. VirtualDJ, Serato, rekordbox, and other trademarks belong to their respective owners.
- **Custom software components:** `TurboCueNet`, `turbo-spectral`, cue-placement templates, beatgrid snapping, health checks, review/undo state, and the mashup and transition interfaces are implemented by this project.

Please review each upstream project's license and third-party terms before redistribution or commercial use.



## Snapshot of Virtual DJ
<img width="826" height="283" alt="image" src="https://github.com/user-attachments/assets/1dc51102-9c04-4602-a9d0-6abfce7adbfc" />


## Snapshot of Serato Pro
<img width="1020" height="224" alt="image" src="https://github.com/user-attachments/assets/dd74385f-d060-46f7-844d-8a8136fb5b5c" />


## Features
- **VirtualDJ Support:** Writes up to 12 cue points and labels directly into `database.xml` (automatically creates a `.bak` backup first), preserves repeated Verse/Chorus sections, and snaps cues to your 4-beat bar grid. Direct database writes are automatically blocked while VirtualDJ is running or Network Control is connected; live overlay cue edits still use VDJScript safely. Serato and rekordbox exports remain capped at their 8-point format workflow.
- **Results & Review Dashboard:** Enable **Review generated cues before writing** to stage cue writes in a persistent results queue. The dashboard provides live totals, status filtering, search, duration, cue count, confidence, elapsed time, and written outputs. Columns are sortable; Applied, Pending, Error, and Skipped rows use distinct state colors. Dense tables and console views scroll, and control toolbars automatically wrap onto additional rows when the 980px-minimum window is narrowed.
- **Saved Workflow Presets:** Apply built-ins for Turbo Review, High Accuracy Review, Stems Only, VirtualDJ Live, and Serato Export, or save/delete your own complete workflow. Presets retain analysis mode, cue-placement template, batch/worker limits, cue color mode, export targets, stem options, review mode, overlay/sync behavior, and overlay display settings. Presets exclude source paths and credentials; enabling overwrite requires confirmation.
- **Genre & Venue Cue Templates:** Choose None, Open Format, House / Techno, Hip-Hop, Worship, Radio, or Wedding. Templates shape generated cue placement by allowed sections, minimum spacing, cue-count limits, and section repetition caps, applying to both standard scans and Auto Turbo without altering manually edited existing cues.
- **Diagnostics & Support Reports:** Run one-click checks for VirtualDJ Network Control, FFmpeg/ffprobe, mpv, GPU/CPU compute, TurboCueNet, output-folder write access, platform/Python, and installed package versions. Copy or export a readable PASS/WARN/FAIL report; credentials and access tokens are intentionally excluded.
- **Resilient Data Storage:** Config and per-track job history updates are coalesced into atomic writes about every 1.2 seconds, reducing repeated full JSON serialization during large batches. Job start/completion, undo/redo, clear-history actions, token saves, and preset saves remain immediate; pending writes are flushed on shutdown. If the install folder is read-only, data falls back to the per-user AI-DJ-AutoCue folder. Corrupt newest files recover from another valid copy, and failures remain visible in the console/status.
- **Pinned Releases & Self-Test:** GitHub builds and installers use exact common/Windows/macOS requirements sets, including PyTorch 2.4.1/torchaudio 2.4.1, All-In-One 3.1.0, Demucs 4.4.0, and platform-specific DirectML/ONNX versions. Packaged executables support `--self-test`; release workflows run that check before archiving, and normal frozen app startup surfaces FFmpeg/mpv/model/storage/import warnings without blocking the GUI.
- **Bounded Runtime Caches:** Decoded-audio and waveform LRU caches are capped at 512 MiB / 6 audio tracks and 4 MiB / 64 waveforms. Completed cache memory is measured and queued work is cancelled during eviction. **Diagnostics → Clear Caches** frees audio/waveform data immediately while keeping loaded AI/stem models intact.
- **Cue Confidence Indicators:** TurboCueNet combines section-class probabilities with boundary probabilities for each cue; the spectral fallback uses clearly marked transition-strength estimates. Results show average confidence and low-confidence counts, while the overlay highlights cues below 65% in amber and displays per-cue percentages. Models that do not expose probabilities show `—` rather than a fabricated score; manually added cues are marked as verified.
- **Undo, Redo & Backup History:** VirtualDJ database and rekordbox XML cue writes are saved as before/after transactions in `ai_autocue_backups`, with up to 30 persistent transactions. The Results & Review tab provides Undo, Redo, and a history browser that survives app restarts. Serato writes remain intentionally outside file rollback because a full recovery would require copying and restoring the original audio file.
- **Section-Bar Companion Overlay:** Open compact timelines with real waveform detail and smoothly moving playheads. Waveform columns are adaptively downsampled by rendered width/DPI, and Modern glow uses one to three layers based on lane width while static scenes remain cached and moved during playback. Select a marker for keyboard nudging, drag/rename it, assign a pad slot, or choose a per-cue color. Manual edits require **Save**; Auto Turbo/system synchronization remains immediate. Standalone and VirtualDJ Live panes include four synchronized beat LEDs plus total-beat, `bar.beat`, and phrase counters; click the phrase button to cycle 4, 8, 16, or 32 bars. A clockwise line traces the counter perimeter beat by beat, green through the first half of the phrase and red through the second half.
- **Phrase & Beat-Anchor Editing:** Visual P01, P02, and subsequent phrase guides refresh immediately when the beat-grid anchor is moved. Drag only from the red bottom triangle to avoid grabbing nearby cue-point triangles at the top. Beat marks, phrase boundaries, snapping, and beat/bar/phrase counters all use the current anchor. With VirtualDJ closed, Save writes the updated anchor atomically to both VirtualDJ's `<Scan Phase>` beatgrid metadata and a beatgrid POI; while live sync is active, direct database writes remain blocked and the edit is retained safely in local app state.
- **Transition Assistant & Standalone Dual Decks:** Compare two VirtualDJ decks live, or choose two local files, using BPM compatibility, Camelot/key distance, cue roles, and phrase alignment. The standalone launcher starts two independent mpv playback engines with play/pause, seeking, 12 cue pads per deck, BPM sync B→A, speed reset, and an equal-power A/B crossfader. Each deck has a compact live beat/bar/phrase counter with four beat LEDs and a 4/8/16/32-bar phrase button. This is a lightweight preview/mashup tool; VirtualDJ remains the full club mixer.
- **Cue Audition Mode:** In the cue player, live overlay, or either standalone dual-deck side, audition Current, AI, or Existing VDJ cues in 4/6/8-second before/after windows. Up/Down switches the selected cue, Space starts preview, playback stops at the window boundary, and the comparison label shows AI versus existing cue timing and delta without reloading the track.
- **Auto-Cue Health Check:** Every analyzed result is checked for missing Trim/Outro, overlapping or unusually close cues, invalid/duplicate pad slots, repeated labels, off-grid cues, and low-confidence cues. Results show PASS/WARN/ERROR with detailed findings. ERROR blocks export/save; warnings require explicit confirmation before approval or manual Save.
- **Watched DJ Libraries:** Add one or more local music folders and let the app poll for audio files. The initial scan queues every existing, not-yet-processed track and establishes a baseline; later additions/changes are queued automatically. Auto-process is optional, jobs hand off one file at a time to the normal resume-aware worker, and changed completed tracks are only requeued when **Overwrite** is enabled.
- **Standalone Cue Player:** Enable player mode to open one audio overlay without VirtualDJ. mpv provides stable play/pause, volume, and instant cue seeking; files can be dropped directly onto the main window or overlay. Cue labels are clickable, edits flush to VirtualDJ database.xml and checked Serato/rekordbox targets, and the player remains one persistent process.
- **Auto Turbo on Track Load:** Network Control can analyze uncued tracks automatically. Existing saved cues are preserved and empty pads are filled unless **Overwrite existing cues / stems** is enabled.
- **Serato DJ Pro Support:** Embeds `Serato Markers2` tags with full cue names and RGB colors directly into `.mp3`, `.flac`, and `.aiff` files.
- **rekordbox XML Export:** Generates an `ai_autocue_rekordbox.xml` (`DJ_PLAYLISTS`) file ready to import into rekordbox 5, 6, or 7 with hotcues, RGB colors, and BPM grids.
- **Customizable Cue Labels & Colors:** Click **Customize Cues** inside the app to rename any cue type or pick custom hex colors via a visual color picker.
- **Confidence Profiles:** Choose `fast`, `balanced`, or `strict`; Turbo additionally compares mel-spectrum repetition and vocal-like energy so Groove is assigned to genuinely low-vocal instrumental repetition rather than all repeated Chorus/Verse regions.
- **Cue Color Modes:** Choose consistent **section colors** (all Labeled cues share one color) or distinct **pad-slot colors**, with a live preview in the app.
- **Smart Mix Protection & Timers:** Turbo is the default analysis profile and automatically skips files longer than 10 minutes (such as long DJ mixes/podcasts), scans nested subfolders recursively, and displays per-song and total batch elapsed times.
- **Cross-Platform Desktop GUI:** Dark-mode interface with folder/file picker, progress bar, optional Hugging Face token saver, and clean stop button. It remembers geometry/tab state and adds productivity shortcuts: `Ctrl+1…8` switches tabs, `Ctrl+Enter` starts, `Esc` stops, `Ctrl+F` focuses Results search, and `Ctrl+Shift+Left/Right` moves audition cues. Hover tooltips explain review mode, confidence/health, live/offline VirtualDJ behavior, and primary actions.

### Performance & Scan Controls

AI DJ Auto-Cue automatically detects your hardware (NVIDIA CUDA GPU VRAM, Apple Silicon MPS, or CPU thread count) at startup and fills in recommended defaults. GPU/DirectML/MPS runs intentionally lock **Workers to 1** because competing model calls contend for one accelerator; the UI disables the misleading multi-worker control and keeps CPU prefetch/preprocessing moving. CPU-only inference uses the selected workers concurrently:

- **4 Speed & Accuracy Profiles (GPU work serialized; CPU work parallelized where safe):**
  - **`turbo` (`TurboCueNet`):** Custom-trained PyTorch 1D-ResNet + BiGRU neural network (`turbo_cuenet.pt`) running at **~0.5 seconds per track** on GPU (`~1.5s` on CPU) with automatic fallback to `turbo-spectral`.
  - **`fast` (`harmonix-fold0`):** Demucs source separation + single-fold Harmonix deep-learning structure model.
  - **`balanced` (`harmonix-all`):** Full 8-model Harmonix ensemble + Demucs source separation (`>= 4s` minimum section length).
  - **`strict` (`harmonix-all`):** Full 8-model Harmonix ensemble with clean DJ macro-section filtering (`>= 8s` minimum section length).
- **Multi-DJ Cue & Color Sync:**
  - **VirtualDJ (`database.xml`):** Writes `<Poi Type="cue">` points with automatic `.bak` backup, 5-track incremental saves, and **32-bit unsigned ARGB** colors (`By section` or `By pad slot`).
  - **Serato DJ Pro:** Embeds `Serato Markers2` (`CUE` + `COLOR`) directly into **MP3 (ID3 GEOB)**, **FLAC**, and **AIFF** tags while preserving original file timestamps (`os.utime`).
  - **rekordbox:** Exports a ready-to-import `ai_autocue_rekordbox.xml` playlist with `<TEMPO>` beatgrid anchors and RGB `<POSITION_MARK>` hot cues.
- **Beatgrid & Sub-Bass Drop Snapping:**
  - Uses VirtualDJ's beatgrid (`beatgrid` / `cutStart` / `Phase`) when available. When those anchors are missing, Turbo estimates BPM, beat phase, downbeat, and four-bar phrase phase directly from audio; low-confidence estimates remain advisory and do not override a reliable VirtualDJ grid. Drop and Chorus cues still favor the strongest nearby sub-bass bar transition.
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

---

## Requirements
- **Windows 10 / 11 (64-bit)** or **macOS (Apple Silicon M1–M4 & Intel)**
- **Python 3.10 – 3.13** ([Download from python.org](https://python.org) — on Windows, check **"Add Python to PATH"** during setup)
- *(Optional)* NVIDIA GPU (Windows CUDA) or AMD GPU (Windows AMD CPU) or Apple Silicon GPU (macOS MPS) for fast ~3-second track analysis (also runs on CPU)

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
1. **VirtualDJ Users:** Close VirtualDJ completely before direct `database.xml` scans so it cannot overwrite the file on exit, and ensure tracks have been scanned in VirtualDJ at least once so a beatgrid exists. The app detects the VirtualDJ process and Network Control connection and blocks unsafe direct writes. With VirtualDJ open, use the live overlay for VDJScript edits or enable review mode to stage results until VDJ is closed.
2. Click **Folder** (scans all nested subfolders automatically) or **File** to select your music.
3. *(Optional)* Click **Customize Cues** to edit cue names/colors, or paste a free [Hugging Face Read Token](https://huggingface.co) and click **Save Token**.
4. Choose and apply a **Workflow preset**, or manually select your target DJ software (**VirtualDJ**, **Serato DJ Pro**, and/or **rekordbox**). Use **Save As…** to preserve the current full workflow. Enable **Review generated cues before writing** when you want to approve results first, then click **Start AI Cue Scan**. The overlay track selector lets you switch among tracks scanned in the current session.
5. Open **Results & Review** after analysis. Use the summary, filters, and search to locate tracks, select a row for cue/output/error details, then **Open in Overlay**, approve, skip, retry, or copy errors as needed. Use **Resume Job** after a stop, crash, or restart; it restores the original source and settings while skipping completed/pending tracks and separately tracking unfinished stem outputs. Undo/Redo and **Backups** expose persistent VirtualDJ and rekordbox write history. Job state is stored in `job_state.json`.
6. **Live VirtualDJ overlay:** Enable Network Control and **Sync VirtualDJ decks** in Overlay Settings. Choose **Standard**, **High Readability**, or **DJ Booth** display mode. High Readability enlarges labels/timecode and strengthens contrast; DJ Booth keeps a compact black timeline, removes decorative filename detail, and uses oversized white section/transport text for arm’s-length or second-display use. Adaptive polling runs 30–60 Hz while active and about 2 Hz when idle.
7. **Standalone player:** Enable **Standalone player mode** or click **Open Cue Player**, then choose a file or drop an audio file onto the main window/overlay. Use PLAY/PAUSE and drag the waveform to scrub. Cue edits are saved to the checked VirtualDJ, Serato, and rekordbox targets when switching tracks or closing.
8. Open **Transition Assistant** to compare linked VirtualDJ Decks 1 + 2, or disable live mode and browse two local files. Review the compatibility score and recommended cue pairs, use **Open A/B** for focused audition, or launch the **Standalone Dual-Deck Player** for simultaneous playback, cue jumps, BPM sync, and crossfading.
9. If setup or exports fail, open **Diagnostics**, run all checks, then copy or export the report for troubleshooting.
10. **Importing into DJ Software:**
   - **VirtualDJ:** Reopen VirtualDJ to see your color-coded hotcues on the waveform.  *NOTE: Set getCueFromTags in Options of VDJ to 'Always'
   - **Serato DJ Pro:** Click **Rescan ID3 Tags** in the Files panel (or load tracks onto a deck).
   - **rekordbox:** Go to **File > Import > Import Collection in XML format** and select `ai_autocue_rekordbox.xml` inside your scanned folder.

## Interface Pages

The application has eight main pages. All are reachable from the top tab bar or with `Ctrl+1` through `Ctrl+8`.

### 1. Cue Generator

![Cue Generator page](docs/images/cue-generator.png)

The **Cue Generator** page is the primary workflow screen. It combines source selection, library watching, model controls, cue preview, export targets, stems, review approval, and the global Start/Stop controls.

- **Workflow preset:** applies a saved complete setup; **Apply** loads the selected preset, **Save As…** stores a new preset, and **Delete** removes the selected custom preset.
- **Track / Folder:** browse a single audio file or a folder that is recursively searched for supported audio files.
- **Watch DJ libraries:** adds local folders to a polling watcher. New or changed tracks enter a queue; **Auto-process queue** can hand them to the normal scan worker automatically.
- **Hugging Face Token:** stores an optional read token for gated/model downloads. The token is excluded from diagnostics and workflow preset exports.
- **Customize Cues:** opens names/colors, pad-slot assignment, and reset controls for all cue types.
- **Confidence:** selects Turbo for the custom neural/spectral workflow, or Strict, Balanced, and Fast for All-In-One structure analysis profiles.
- **Max Min:** limits tracks above a selected duration; `0` disables the limit.
- **Batch / Workers:** controls batch chunking and concurrent CPU jobs. GPU, DirectML, and MPS acceleration intentionally use one worker because model calls compete for the same accelerator.
- **Cue Colors:** switches between consistent section colors and distinct pad-slot colors; the preview waveform and 11-label cue library update immediately.
- **Export & Stems:** independently enables VirtualDJ `database.xml`, Serato embedded tags, rekordbox XML, VirtualDJ 5-stem sidecars, and 4-stem MP3 export.
- **Overwrite / Review:** overwrite replacement, or review-before-writing, can be enabled before the global **Start AI Cue Scan** action.

### 2. Results & Review

![Results and Review page](docs/images/results-review.png)

The queue is a persistent, sortable table of every completed, pending, failed, skipped, or interrupted track job.

- Summary totals, status filtering, and search narrow the visible rows.
- **Approve** writes pending cues to the enabled outputs; **Skip** marks a track unchanged; **Retry Failed** retries errors; **Resume Job** restores an interrupted scan and skips already completed work.
- Double-clicking or selecting a row reveals cue, confidence, health, output, and error details. Sortable columns include duration, cue count, profile, confidence, elapsed time, and written outputs.
- **Undo** and **Redo** operate on persistent VirtualDJ/rekordbox transactions. **Backups** opens a browsable before/after history limited to 30 transactions.
- Low-confidence cues are visibly marked; `est.` means a spectral estimate and `—` means the model supplied no probability.
- The health check rejects or warns about missing sections, overlapping cues, slot conflicts, off-grid points, repeated labels, and invalid confidence data before approval.

### 3. Cue Editor

![Cue Editor page](docs/images/cue-editor%20updated.png)

![Cue Editor CueSense](docs/images/cue-editor%20cuesense.png)

![Cue Editor CueSense VirtualDJ](docs/images/cue-editor%20cuesense%20vdj.png)

This page controls live cue overlays, standalone cue playback, deck synchronization, and player pop-out behavior.

- **Auto Turbo on uncued load** analyzes tracks loaded through VirtualDJ Network Control while preserving existing cues unless overwrite is enabled.
- **Pop Out Players** separates the standalone and live player panes into independent windows.
- The VirtualDJ connection card exposes deck count, layout, port, bearer token, active polling rate, zoom, opacity, FPS, waveform style, visual scale, and readability mode.
- **Compact Cue Labels D1/D2** opens two minimal borderless transparent, always-on-top strips. Use **Auto-fit Main Waveform** to align the frame, then **CueSense** to sample at least two native VirtualDJ cue colors and calculate exact per-deck scale/offset. Sensed alignment is applied only to the same loaded track and remains stable through zoom changes; use **CueSense** again after loading a different track if needed. The manual **Scale** field remains available for fine calibration. Cue zones are drawn on a separate 30%-opacity layer; the primary layer keeps bottom-aligned cue labels, beat/downbeat marks, centered playhead, and phrase triangles. Click **Lock Labels** when positioned; saved geometry and calibration are restored later.
- **EXPERIMENTAL DO NOT USE - Install VDJ Cue Label Skin** creates a native VirtualDJ skin package by updating waveform cue definitions and, for ZIP skins, replacing the exact cue-mask regions in the skin image with clean tintable artwork. Cue labels no longer force a skin waveform color, allowing VirtualDJ to apply each cue's own color. It accepts downloaded `.zip` skins and extracted `.xml`; the source remains unchanged and the generated package is validated before use.
- **Standard**, **High Readability**, and **DJ Booth** alter the timeline for normal, close inspection, or arm’s-length viewing.
- Editors support marker selection, drag or nudge edits, pad-slot reassignment, per-cue colors, Save/Revert, beat-grid snapping, and beat marks.
- The standalone and VirtualDJ Live cue players provide play/pause, seeking, volume, cue audition, and 4/6/8-second before/after preview windows. `Up` / `Down` moves cues and `Space` starts audition.
- Both Cue Editor players include four VirtualDJ-style beat LEDs and live **BEAT**, **BAR**, and **PHR** counters. `BAR` uses `bar.beat` notation, so beat 5 is `1.1`, beat 8 is `1.4`, and beat 9 is `2.1`. Click the **Phrase** button to cycle phrase lengths through 4, 8, 16, and 32 bars; LEDs are green during the first half of the selected phrase and red during the second half. A colored line moves clockwise around the counter perimeter on every beat and resets when the selected phrase completes. The counters follow playback from the song start.
- The **Cue Add** switch chooses right-click cue insertion behavior: the **Left / off** position creates the new named region to the left of the click, while **Right / on** creates it from the click toward the right. The selected side is saved with the editor settings.
- **Analyze Phrasing** examines local audio, BPM, beat phase, energy, spectral onset, repetition, and existing cue alignment to score 4/8/16/32-bar phrase structures. It overlays suggested phrase/drop boundaries and can add the strongest Drop candidates as pending cues for review; it never silently rewrites the track's cues. Each phrase boundary uses one centered red upward-facing marker below the waveform, opposite cue heads. Boundaries repeat every 4/8/16/32 selected bars and stay exactly on VirtualDJ's beatgrid plus any detected phrase offset.
- **Remove Trim** exports a new audio file with everything before the track's Trim cue removed. The original stays unchanged; cues, durations, beatgrid anchor, and supported embedded Serato cue metadata are shifted to the new zero point. Standalone Cue Player automatically loads the trimmed result; VirtualDJ Live keeps the live deck unchanged and saves the new local file for later use.

### 4. Local Stem Drop

![Local Stem Drop page](docs/images/local-stem-drop.png)

This dedicated page separates stems for one or more local files without running a full cue scan.

- Choose a destination folder and select VirtualDJ 5-stem, 4-stem MP3, or both output formats.
- Add files with the picker or drag authorized local audio files into the drop target. Local Stem Drop registers all native drag formats and accepts local tracks dragged from the VirtualDJ browser through file paths, file URIs, or exact title/artist matches; ambiguous or streaming-only items are rejected with a clear log message.
- VirtualDJ output creates native 5-stream `.vdjstems` sidecars. Universal output creates `vocals.mp3`, `drums.mp3`, `bass.mp3`, and `melody.mp3` below a track-named folder.
- Existing exports are reused unless **Overwrite existing** is selected.

### 5. Stems Mashup

![Stems Mashup page](docs/images/stems-mashup.png)

The mashup workspace provides eight stem/audio lanes and a synchronized timeline.

- Load MP3, FLAC, WAV, M4A, AAC, OGG, or `.vdjstems` files into lanes, or add them in bulk.
- Each lane supports independent volume, stem mode, transport, loops, clip offsets, waveform width, selection, and copy/move operations.
- **Play All**, **Pause All**, **Stop All**, **Sync Selected**, and **Sync All** control timeline playback and alignment.
- Clips can be moved to another lane, copied to an empty lane, looped, nudged, resized, generated into stems, and sent to the timeline loop marker.
- **Record MP3** encodes the synchronized mashup to the selected output folder.

### 6. Transition Assistant

![Transition Assistant page](docs/images/transition-assistant.png)

![transition assistant dual deck](docs/images/transition-assistant-dual-deck.png)
The assistant compares outgoing and incoming tracks and ranks mix opportunities.

- Live mode reads linked VirtualDJ Decks 1 and 2. Local mode lets the user browse Track A and Track B.
- Analysis combines BPM compatibility, Camelot/key distance, cue roles, phrase alignment, and timing.
- The results table exposes outgoing and incoming cue pairs, compatibility score, and recommendation.
- A/B waveforms show section and cue positions. The embedded dual-deck player or standalone window allows both tracks to be played, sought, auditioned, pitch-controlled, and crossfaded.
- Each deck includes a compact live counter beside the pitch controls: four beat LEDs, continuous beat count, `bar.beat` position, phrase number, and a clickable 4/8/16/32-bar phrase-length button. The green/red LED phase makes the first and second halves of the selected phrase visible at a glance.
- **Sync B → A** matches pitch/tempo, while the crossfader supports smooth blend and fast cut contours.

### 7. Training & Fine-Tune

![Training and Fine Tune page](docs/images/training-finetune.png)

This page creates or updates genre-conditioned `TurboCueNet` training data from corrected VirtualDJ cues.

- Enable Training mode, then select a folder or individual tracks containing valid, corrected cue data.
- `Auto-detect` derives a genre family from VirtualDJ or embedded metadata; named families include Electronic/Dance, Hip-Hop/Rap, Pop, R&B/Soul/Funk, Rock/Metal, Latin, Reggae/Dancehall/Afro, Country/Folk, Gospel/Worship, Jazz/Blues, Classical/Cinematic, and Other.
- The trainer requires at least 10 valid tracks, extracts 70 input features, resumes backward-compatible checkpoints, and writes the fine-tuned model for the next application restart.
- Source cues and checkpoints remain local; no source audio or credentials are uploaded by this page.

### 8. Diagnostics

![Diagnostics page](docs/images/diagnostics.png)

The support page runs focused PASS/WARN/FAIL checks for:

- VirtualDJ process, Network Control, and database access
- FFmpeg and ffprobe
- mpv playback availability
- CUDA, DirectML, MPS, CPU, GPU memory, and worker configuration
- TurboCueNet model availability
- All-In-One/Demucs/Mutagen/CustomTkinter-related imports and package versions
- Output-folder write access and storage fallback behavior
- Platform/Python/runtime details and bounded cache state

Results can be copied or exported as a support report. **Clear Caches** releases decoded-audio and waveform memory while retaining loaded AI/stem models. Reports intentionally omit Hugging Face and DJ Network Control credentials.

## Fixture Tests

Run the dependency-isolated core fixture suite with:

```bash
python -m unittest discover -s tests -v
```

It covers VirtualDJ XML replacement, Serato marker writes, rekordbox XML, slot ordering/duplicates, confidence alignment, config fallback/recovery, interrupted cue-scan resume, unfinished long stem-batch retry, and undo/redo snapshots.

Would love feedback from the community on how to improve the workflow, add new features, or enhance the AI models. Please open issues or pull requests on GitHub for any suggestions or contributions!

Merry Christmas and Happy New Year to all DJs, producers, and music lovers!
