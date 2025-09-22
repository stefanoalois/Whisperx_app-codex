from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Dict, Any

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.config import DEFAULT_ALIGN, DEFAULT_DIARIZATION, DEFAULT_LANGUAGE, DEFAULT_MODEL
from app.services.file_utils import list_media
from app.services.hardware import detect_hardware, recommend_model, validate_memory_for_model
from app.services.whisperx_service import TranscriptionOptions, estimate_for_file, export_transcript, transcribe_file


app = FastAPI(title="WhisperX Local Transcriber")

static_dir = Path(__file__).parent / "static"
templates_dir = Path(__file__).parent / "templates"

app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
templates = Jinja2Templates(directory=str(templates_dir))


def _resolve_dir(p: str) -> Path:
    return Path(p).expanduser().resolve()


# -------- Simple in-memory job store for progress tracking ---------
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Job:
    id: str
    file_path: Path
    params: Dict[str, Any]
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    stage: str = "queued"  # queued -> analyzing -> loading -> transcribing -> aligning -> exporting -> done -> error
    message: str = ""
    progress: float = 0.0  # 0..100
    est_runtime_s: float = 0.0
    started_transcribe_at: Optional[float] = None
    done: bool = False
    error: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    exports: Optional[Dict[str, Path]] = None


JOBS: Dict[str, Job] = {}
JOBS_LOCK = threading.Lock()


def _save_job(job: Job):
    job.updated_at = datetime.utcnow()
    with JOBS_LOCK:
        JOBS[job.id] = job


def _progress_updater(job: Job):
    # While transcribing, increment progress up to 85% based on elapsed time vs estimate
    while not job.done and job.error is None:
        if job.stage == "transcribing" and job.started_transcribe_at and job.est_runtime_s > 0:
            elapsed = time.time() - job.started_transcribe_at
            target = min(85.0, 15.0 + (elapsed / max(1.0, job.est_runtime_s)) * 70.0)
            if target > job.progress:
                job.progress = target
                _save_job(job)
        time.sleep(0.5)


def _run_job(job: Job):
    try:
        hw = detect_hardware()
        chosen_model = job.params["model"]
        # analysis
        job.stage = "analyzing"
        job.message = "Analyzing audio"
        _save_job(job)
        est = estimate_for_file(job.file_path, chosen_model)
        job.est_runtime_s = float(est.get("est_runtime_s", 0.0))
        job.progress = 5.0
        _save_job(job)

        # load
        job.stage = "loading"
        job.message = "Loading model"
        job.progress = 15.0
        _save_job(job)

        # transcribe with background progress updates
        job.stage = "transcribing"
        job.message = "Transcribing"
        job.started_transcribe_at = time.time()
        _save_job(job)

        updater = threading.Thread(target=_progress_updater, args=(job,), daemon=True)
        updater.start()

        options = TranscriptionOptions(
            model_name=chosen_model,
            language=job.params.get("language"),
            align=job.params.get("align", False),
            diarize=job.params.get("diarization", False),
        )
        result = transcribe_file(job.file_path, options)
        job.result = result
        job.progress = max(job.progress, 85.0)
        _save_job(job)

        # align stage reflected in result already; we still surface a small step
        if options.align:
            job.stage = "aligning"
            job.message = "Aligning timestamps"
            job.progress = max(job.progress, 92.0)
            _save_job(job)

        # export
        job.stage = "exporting"
        job.message = "Exporting files"
        job.progress = max(job.progress, 96.0)
        _save_job(job)
        exports = export_transcript(job.file_path, result)
        job.exports = exports

        # done
        job.stage = "done"
        job.message = "Completed"
        job.progress = 100.0
        job.done = True
        _save_job(job)
    except Exception as e:
        job.stage = "error"
        job.message = "Error"
        job.error = str(e)
        job.done = True
        _save_job(job)


@app.get("/", response_class=HTMLResponse)
def index(request: Request, folder: Optional[str] = None):
    hw = detect_hardware()
    recommended = recommend_model(hw)

    selected_folder = _resolve_dir(folder) if folder else None
    files = list_media(selected_folder) if selected_folder else []
    err = None
    if folder and not (_resolve_dir(folder).exists() and _resolve_dir(folder).is_dir()):
        err = f"Folder not found: {folder}"

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "folder": folder or "",
            "files": files,
            "hardware": hw,
            "recommended_model": recommended,
            "default_model": DEFAULT_MODEL,
            "default_language": DEFAULT_LANGUAGE,
            "default_align": DEFAULT_ALIGN,
            "default_diarization": DEFAULT_DIARIZATION,
            "error": err,
        },
    )


@app.post("/transcribe", response_class=HTMLResponse)
def do_transcribe(
    request: Request,
    folder: str = Form(...),
    filename: str = Form(...),
    model: str = Form("auto"),
    language: str = Form(DEFAULT_LANGUAGE),
    align: Optional[str] = Form(None),
    diarization: Optional[str] = Form(None),
):
    folder_path = _resolve_dir(folder)
    file_path = folder_path / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    hw = detect_hardware()
    chosen_model = model if model != "auto" else recommend_model(hw)
    ok, mem_msg = validate_memory_for_model(hw, chosen_model)

    est = estimate_for_file(file_path, chosen_model)

    options = TranscriptionOptions(
        model_name=chosen_model,
        language=language,
        align=bool(align),
        diarize=bool(diarization),
    )
    result = transcribe_file(file_path, options)
    exported = export_transcript(file_path, result)

    return templates.TemplateResponse(
        "result.html",
        {
            "request": request,
            "file": file_path,
            "model": chosen_model,
            "hardware": hw,
            "memory_ok": ok,
            "memory_msg": mem_msg,
            "estimate": est,
            "result": result,
            "exports": exported,
        },
    )


@app.post("/start")
def start_job(
    folder: str = Form(...),
    filename: str = Form(...),
    model: str = Form("auto"),
    language: str = Form(DEFAULT_LANGUAGE),
    align: Optional[str] = Form(None),
    diarization: Optional[str] = Form(None),
):
    folder_path = _resolve_dir(folder)
    file_path = folder_path / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    hw = detect_hardware()
    chosen_model = model if model != "auto" else recommend_model(hw)
    job_id = uuid.uuid4().hex
    job = Job(
        id=job_id,
        file_path=file_path,
        params={
            "model": chosen_model,
            "language": language,
            "align": bool(align),
            "diarization": bool(diarization),
        },
    )
    _save_job(job)

    t = threading.Thread(target=_run_job, args=(job,), daemon=True)
    t.start()

    return RedirectResponse(url=f"/job/{job_id}", status_code=303)


@app.get("/job/{job_id}", response_class=HTMLResponse)
def job_page(request: Request, job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return templates.TemplateResponse("job.html", {"request": request, "job_id": job_id})


@app.get("/api/job/{job_id}")
def job_status(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    data = {
        "id": job.id,
        "stage": job.stage,
        "message": job.message,
        "progress": job.progress,
        "done": job.done,
        "error": job.error,
    }
    if job.done and not job.error:
        data["result_url"] = f"/result/{job.id}"
    return data


@app.get("/result/{job_id}", response_class=HTMLResponse)
def job_result(request: Request, job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if not job.done:
        return RedirectResponse(url=f"/job/{job_id}")
    if job.error:
        raise HTTPException(status_code=500, detail=job.error)

    hw = detect_hardware()
    return templates.TemplateResponse(
        "result.html",
        {
            "request": request,
            "file": job.file_path,
            "model": job.params.get("model"),
            "hardware": hw,
            "memory_ok": True,
            "memory_msg": "",
            "estimate": {"est_runtime_s": job.est_runtime_s},
            "result": job.result,
            "exports": job.exports,
        },
    )


@app.get("/download")
def download(path: str):
    p = Path(path).expanduser().resolve()
    if not p.exists() or not p.is_file():
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(str(p), filename=p.name)
