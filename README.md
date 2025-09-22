# WhisperX Local Transcriber

Simple local webapp to transcribe audio/video files (primarily Italian) using WhisperX, with caching, hardware detection, and optional alignment/diarization.

## Features
- Models cached in `whisperx_cache/` (configurable via `WHISPERX_CACHE_DIR`)
- Automatic GPU/CPU detection and compute type selection (`float16` on GPU, `int8` on CPU)
- Model recommendation based on VRAM/RAM
- Duration analysis (librosa), batch transcription, optional alignment, diarization placeholder (HF token required)
- Outputs: `.txt`, `.srt`, `.vtt`, `.json` to `outputs/` (configurable via `WHISPERX_OUTPUTS_DIR`)
 - Progress bar with live updates (polling)

## Prereqs
- Python 3.10+
- ffmpeg installed and on PATH
- For GPU acceleration: recent NVIDIA drivers + CUDA-compatible PyTorch

## Install
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Run
```bash
export WHISPERX_CACHE_DIR=./whisperx_cache  # optional
export WHISPERX_OUTPUTS_DIR=./outputs       # optional
# export WHISPERX_LANGUAGE=it               # default language
# export WHISPERX_MODEL=auto                # or tiny/base/small/medium/large/large-v2/large-v3
# export HUGGINGFACE_TOKEN=hf_...           # for diarization

uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000 and enter the local folder containing your media files.

## Usage
1. Enter a directory path on your machine that contains audio/video files.
2. Pick a file, choose model (or Auto to use hardware-based recommendation), language (default `it`).
3. Toggle alignment and diarization (diarization needs `HUGGINGFACE_TOKEN`).
4. Click Transcribe. You’ll see a progress page; upon completion you’ll be redirected to results where you can download TXT/SRT/VTT/JSON.

## Notes
- Memory validation: the app checks estimated VRAM/RAM needs and may downgrade the model if insufficient.
- Batch size: chosen dynamically; smaller on CPU, larger on GPU.
- Time estimate: a heuristic based on model and hardware; actual times vary.
- Diarization: implemented as a best-effort placeholder using WhisperX’ pyannote pipeline; requires a valid HF token and may download additional models into the cache.

## Supported Models
`tiny, base, small, medium, large, large-v2, large-v3`

## Supported Formats
Common audio: wav, mp3, flac, m4a, aac, ogg, wma, opus, webm
Common video: mp4, mov, mkv, avi, webm

## Troubleshooting
- If WhisperX is not found, ensure `pip install whisperx` succeeded and `ffmpeg` is installed.
- For CUDA errors, verify `torch.cuda.is_available()` in Python and driver/CUDA versions.
- For diarization auth errors, export a valid `HUGGINGFACE_TOKEN`.
