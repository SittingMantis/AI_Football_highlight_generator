# EA FC 27 Automatic Highlights

Turn an EA SPORTS FC 27 recording into one silent highlight reel. The Windows app finds goals from both teams, shows their original timestamps, and lets you choose where to save the MP4. Ollama runs the analysis on your computer without a paid API key.

[Setup](#setup-on-windows) · [Desktop workflow](#use-the-desktop-app) · [Architecture](#architecture) · [Troubleshooting](#troubleshooting) · [Development](#development)

## What makes it useful

- **Works with DVR recordings.** A recording can start midway through a match or include menus and loading screens. The score already on screen at the beginning is treated as context. You can point the app at an MP4 larger than 2 GB because it reads the file directly from disk.
- **Detects the play and checks the score.** A vision model watches overlapping sequences of gameplay. The local backend also checks the scoreboard across nearby frames to help recover goals the visual pass misses and identify the scoring team.
- **Keeps the build-up.** Each cut has its own duration. A review of frames near the goal can shorten the end before a pause, replay or kickoff. The table shows the cuts in source order so you can review them before export.
- **Exports a single silent file.** The desktop app puts the goals in one MP4 with no audio stream. FFmpeg reads the source in place and leaves it intact.

## Setup on Windows

### 1. Get the project and create a virtual environment

Install Python 3.12 with the Windows Python launcher. The project is tested with Python 3.12.10 and its package metadata accepts Python 3.11 or later. Open PowerShell in the folder where you want to keep the project.

```powershell
git clone https://github.com/SittingMantis/AI_Football_highlight_generator.git
cd AI_Football_highlight_generator
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

You can also download the repository as a ZIP and open PowerShell in the extracted folder. Use the Python executable in `.venv` for the project commands below.

### 2. Install FFmpeg and FFprobe

Install a build that includes both tools and the `libdav1d` AV1 decoder. Many NVIDIA DVR recordings use AV1. The Windows package below provides a full build. Reopen PowerShell after installation to refresh `PATH`.

```powershell
winget install --id Gyan.FFmpeg --exact
ffmpeg -version
ffprobe -version
ffmpeg -decoders | Select-String libdav1d
```

You can also extract a full build inside the project at `tools/ffmpeg-full/<extracted-folder>/bin/`, with `ffmpeg.exe` and `ffprobe.exe` in that directory. The app prefers that build when present. The binaries are installed separately from the repository. [FFmpeg downloads](https://ffmpeg.org/download.html#build-windows)

### 3. Install Ollama and a vision model

Install and open Ollama for Windows. Qwen3-VL requires Ollama 0.12.7 or later. The default model is the quantized 8B instruction variant and its download is about 6.2 GB. Allow additional disk space for temporary frames and the export. [Ollama for Windows](https://ollama.com/download/windows) · [Qwen3-VL model](https://ollama.com/library/qwen3-vl:8b-instruct-q4_K_M)

```powershell
ollama pull qwen3-vl:8b-instruct-q4_K_M
ollama list
```

The desktop app defaults to `http://localhost:11434`. Its model picker lists models already installed in Ollama and marks those that support images. Use **Detectar modelos** to refresh the list after downloading a model.

## Use the desktop app

1. Double-click `Abrir_EA_FC_Highlights.bat` or run the PowerShell command below.
2. Click **Elegir MP4…** and select an EA SPORTS FC recording.
3. Select **ollama** and choose a model marked **visión OK**.
4. Click **Analizar partido**. The status area shows the current phase and an estimate that updates as extraction and inference progress. **Cancelar análisis** asks for confirmation before stopping.
5. Review the timestamps and descriptions in the table. The timestamps refer to the original recording. Click **Exportar recopilatorio…** and choose the name and destination for the combined MP4.

```powershell
.\.venv\Scripts\python.exe -m football_highlights.gui
```

The desktop workflow currently includes goals from both teams. The export can be repeated after analysis, and it produces only the MP4. The light or dark theme is saved locally. Start with a short recording to get an idea of how fast your PC can process it.

## Architecture

```mermaid
flowchart LR
    A[Original MP4] --> B[FFmpeg probe and JPEG sampling]
    B --> C[Overlapping frame batches]
    C --> D[Vision detection]
    A --> E[Local scoreboard checks]
    E --> D
    D --> F[Deduplication and clip selection]
    F --> G[Review of goal boundaries]
    G --> H[FFmpeg cut and concatenate]
    A --> H
    H --> I[Silent MP4]
```

The default desktop configuration samples one frame per second and sends up to 12 images per pass, with two frames shared between adjacent batches. Review of the goal boundary can use additional, more closely spaced frames from the original. The pipeline holds sampled images on disk while analyzing them and sends one batch at a time to the local model.

| Module | What it does |
|---|---|
| [`sampler.py`](football_highlights/sampler.py) and [`media_tools.py`](football_highlights/media_tools.py) | Locate FFmpeg, probe the input, extract timestamped frames and group them into batches. |
| [`detector.py`](football_highlights/detector.py) and [`prompts.py`](football_highlights/prompts.py) | Run visual detection. The Ollama backend also reads the score on short windows and reviews the end of each goal clip. |
| [`models.py`](football_highlights/models.py) and [`curation.py`](football_highlights/curation.py) | Validate detected events, remove near-duplicates and turn them into ordered clips. |
| [`renderer.py`](football_highlights/renderer.py) | Cut and join the selected ranges with FFmpeg using `-an` to omit the audio stream. |
| [`gui.py`](football_highlights/gui.py) and [`cli.py`](football_highlights/cli.py) | Provide the Windows desktop workflow and the command-line interface. |

With the default local Ollama address, sampled images stay on the PC. The optional Claude backend needs an Anthropic API key, sends sampled stills to Anthropic and may incur costs. ChatGPT account sign-in is a separate feature under consideration.

## Configuration and command line

The default settings work without a `.env` file. To override them, copy [`.env.example`](.env.example) to `.env` and edit the copy. Keep API keys in the local copy, which Git ignores.

| Setting | Default | Effect |
|---|---|---|
| `OLLAMA_MODEL` | `qwen3-vl:8b-instruct-q4_K_M` | Initial local vision model. The desktop picker can choose another installed model. |
| `OLLAMA_NUM_CTX` | `16384` | Context available for images and text. A larger context requires more memory. |
| `SAMPLE_FPS` | `1.0` | Gameplay frames sampled per second. |
| `FRAMES_PER_BATCH` | `12` | Maximum gameplay frames per request. Smaller batches can help if the model rejects the context size. |
| `PADDING_BEFORE` / `PADDING_AFTER` | `8` / `2` seconds | Extra build-up and maximum tail used when creating the initial clip. |

The CLI can also report other visual events. It writes one MP4 and an `events.json` report, with `output` as the default directory. Use the desktop app for the goal-only workflow with the additional cut review.

```powershell
.\.venv\Scripts\python.exe -m football_highlights "D:\Captures\match.mp4" --backend ollama --output "D:\Captures\Review"
.\.venv\Scripts\python.exe -m football_highlights --help
```

## Troubleshooting

| Symptom | What to check |
|---|---|
| The launcher cannot find Python | Check that `.venv\Scripts\pythonw.exe` exists beside the project launcher. Create the virtual environment before opening the app. |
| FFmpeg cannot decode an AV1 recording | Use a full build with `libdav1d` and check which FFmpeg installation the project can find. |
| Ollama is unavailable or the model is missing | Start Ollama, run `ollama list` and refresh the model picker. If the model is absent, pull it with the setup command. |
| A request exceeds the context size | Use fewer frames per batch. If your PC has enough memory, you can increase `OLLAMA_NUM_CTX` instead. |
| Processing takes a long time | Video duration, decoder speed, hardware, available RAM/VRAM, model and context size all matter. Check the current phase and the updated estimate in the app. |

## Development

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
```

For a real-video check, compare the export against the original scoreboard and the actual scoring plays. Check that each goal appears once, with enough build-up and a cut before the next kickoff. Use FFprobe to inspect the output streams.

```powershell
ffprobe -v error -show_entries stream=codec_type -of json "D:\Captures\Review\highlights.mp4"
```

## Current limits

Goal and cut quality depend on what the model can see. A hidden scoreboard, a pause immediately after a goal or a replay can still affect detection and timing. Detection of dangerous chances, resume after cancellation and an integrated preview are future work.

## Credits and license

This independent EA SPORTS FC adaptation builds on Hamza's [AI Football Highlight Generator](https://github.com/HamzaGiTX786/AI_Football_highlight_generator). The original project provides the foundation for frame sampling, visual event detection, clip selection and MP4 assembly.

The source is available under the [GNU General Public License v3.0](LICENSE).
