from __future__ import annotations

from pathlib import Path
from typing import Iterable, List


AUDIO_EXTS = {
    ".wav",
    ".mp3",
    ".flac",
    ".m4a",
    ".aac",
    ".ogg",
    ".wma",
    ".opus",
    ".webm",
}

VIDEO_EXTS = {
    ".mp4",
    ".mov",
    ".mkv",
    ".avi",
    ".webm",
}


def is_media(p: Path) -> bool:
    ext = p.suffix.lower()
    return ext in AUDIO_EXTS or ext in VIDEO_EXTS


def list_media(dir_path: Path) -> List[Path]:
    files: List[Path] = []
    if not dir_path.exists() or not dir_path.is_dir():
        return files
    for p in sorted(dir_path.iterdir()):
        if p.is_file() and is_media(p):
            files.append(p)
    return files

