from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import librosa

from app.config import DEFAULT_LANGUAGE, get_cache_dir, get_outputs_dir
from app.services.hardware import HardwareInfo, detect_hardware, estimate_processing_time, recommend_model, validate_memory_for_model


try:
    import torch
    import whisperx
except Exception as e:  # pragma: no cover
    torch = None  # type: ignore
    whisperx = None  # type: ignore


_MODEL_CACHE: Dict[Tuple[str, str, str], Any] = {}


@dataclass
class TranscriptionOptions:
    model_name: str
    language: str = DEFAULT_LANGUAGE
    align: bool = True
    diarize: bool = False
    batch_size: int = 16


def get_audio_duration_seconds(path: Path) -> float:
    return float(librosa.get_duration(path=str(path)))


def _load_model_cached(model_name: str, device: str, compute_type: str):
    key = (model_name, device, compute_type)
    m = _MODEL_CACHE.get(key)
    if m is not None:
        return m
    cache_dir = get_cache_dir()
    os.environ.setdefault("WHISPERX_CACHE_DIR", str(cache_dir))
    model = whisperx.load_model(model_name, device=device, compute_type=compute_type, asr_options={})
    _MODEL_CACHE[key] = model
    return model


def _load_alignment_model_cached(language_code: str, device: str):
    key = ("align", language_code, device)
    m = _MODEL_CACHE.get(key)
    if m is not None:
        return m
    model_a, metadata = whisperx.load_align_model(language_code=language_code, device=device)
    _MODEL_CACHE[key] = (model_a, metadata)
    return model_a, metadata


def _maybe_load_diarization_model():
    # Placeholder: requires HF token for pyannote models
    hf_token = os.environ.get("HUGGINGFACE_TOKEN")
    if not hf_token:
        return None
    try:
        diarize_model = whisperx.DiarizationPipeline(use_auth_token=hf_token)
        return diarize_model
    except Exception:
        return None


def estimate_for_file(path: Path, model_name: Optional[str] = None) -> Dict[str, Any]:
    hw = detect_hardware()
    chosen_model = model_name or recommend_model(hw)
    duration_s = get_audio_duration_seconds(path)
    est_s = estimate_processing_time(duration_s, chosen_model, hw)
    ok, mem_msg = validate_memory_for_model(hw, chosen_model)
    return {
        "device": hw.device,
        "gpu": hw.gpu_name,
        "vram_bytes": hw.vram_bytes,
        "ram_bytes": hw.ram_bytes,
        "compute_type": hw.compute_type,
        "recommended_model": chosen_model,
        "duration_s": duration_s,
        "est_runtime_s": est_s,
        "memory_ok": ok,
        "memory_msg": mem_msg,
    }


def transcribe_file(
    path: Path,
    options: TranscriptionOptions,
) -> Dict[str, Any]:
    if whisperx is None:
        raise RuntimeError("whisperx not installed. Please install dependencies.")

    hw: HardwareInfo = detect_hardware()

    # pick batch size
    batch_size = options.batch_size
    if hw.device == "cpu":
        batch_size = min(batch_size, 4)
    else:
        batch_size = max(8, batch_size)

    # choose compute type based on hardware
    compute_type = hw.compute_type

    ok, mem_msg = validate_memory_for_model(hw, options.model_name)
    if not ok:
        # degrade model towards a safe option
        fallback = recommend_model(hw)
        model_name = fallback
        downgraded = True
    else:
        model_name = options.model_name
        downgraded = False

    device = hw.device
    model = _load_model_cached(model_name, device, compute_type)

    # Load audio
    audio = whisperx.load_audio(str(path))

    # Transcribe
    result = model.transcribe(audio, batch_size=batch_size, language=options.language)

    # Optional alignment
    aligned = None
    if options.align:
        lang_code = result.get("language") or options.language
        model_a, metadata = _load_alignment_model_cached(lang_code, device)
        aligned = whisperx.align(result["segments"], model_a, metadata, audio, device)

    # Optional diarization placeholder
    diarization = None
    if options.diarize:
        diarize_model = _maybe_load_diarization_model()
        if diarize_model is not None:
            diarization = diarize_model(str(path))

    out = {
        "model": model_name,
        "device": device,
        "compute_type": compute_type,
        "batch_size": batch_size,
        "downgraded": downgraded,
        "memory_note": mem_msg,
        "language": options.language,
        "raw": result,
        "aligned": aligned,
        "diarization": diarization,
    }

    return out


def _format_timestamp(seconds: float) -> str:
    # SRT HH:MM:SS,mmm
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def export_transcript(base_path: Path, transcription: Dict[str, Any]) -> Dict[str, Path]:
    outputs = get_outputs_dir()
    outputs.mkdir(parents=True, exist_ok=True)
    stem = base_path.stem
    txt_path = outputs / f"{stem}.txt"
    srt_path = outputs / f"{stem}.srt"
    vtt_path = outputs / f"{stem}.vtt"
    json_path = outputs / f"{stem}.json"

    segments = transcription.get("aligned", {}).get("segments") or transcription["raw"].get("segments", [])

    # TXT
    with txt_path.open("w", encoding="utf-8") as f:
        for seg in segments:
            f.write(seg.get("text", "").strip() + "\n")

    # SRT
    with srt_path.open("w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):
            start = float(seg.get("start", 0.0))
            end = float(seg.get("end", 0.0))
            text = seg.get("text", "").strip()
            f.write(f"{i}\n{_format_timestamp(start)} --> {_format_timestamp(end)}\n{text}\n\n")

    # VTT
    with vtt_path.open("w", encoding="utf-8") as f:
        f.write("WEBVTT\n\n")
        for seg in segments:
            start = float(seg.get("start", 0.0))
            end = float(seg.get("end", 0.0))
            text = seg.get("text", "").strip()
            f.write(f"{_format_timestamp(start).replace(',', '.')} --> {_format_timestamp(end).replace(',', '.')}\n{text}\n\n")

    # JSON
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(transcription, f, ensure_ascii=False, indent=2)

    return {
        "txt": txt_path,
        "srt": srt_path,
        "vtt": vtt_path,
        "json": json_path,
    }

