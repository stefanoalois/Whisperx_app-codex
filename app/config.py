import os
from pathlib import Path


def get_cache_dir() -> Path:
    """Return the cache directory for WhisperX and HF models."""
    cache = os.environ.get("WHISPERX_CACHE_DIR", "whisperx_cache")
    p = Path(cache).expanduser().resolve()
    p.mkdir(parents=True, exist_ok=True)
    # Also steer common caches to this directory (best-effort)
    os.environ.setdefault("TRANSFORMERS_CACHE", str(p / "hf"))
    os.environ.setdefault("HF_HOME", str(p / "hf"))
    os.environ.setdefault("TORCH_HOME", str(p / "torch"))
    return p


def get_outputs_dir() -> Path:
    p = Path(os.environ.get("WHISPERX_OUTPUTS_DIR", "outputs")).expanduser().resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


DEFAULT_LANGUAGE = os.environ.get("WHISPERX_LANGUAGE", "it")
DEFAULT_ALIGN = os.environ.get("WHISPERX_ALIGN", "true").lower() in {"1", "true", "yes", "on"}
DEFAULT_DIARIZATION = os.environ.get("WHISPERX_DIARIZATION", "false").lower() in {"1", "true", "yes", "on"}

# Model defaults can be overridden by env; otherwise recommend via hardware
DEFAULT_MODEL = os.environ.get("WHISPERX_MODEL", "auto")  # auto -> recommend

