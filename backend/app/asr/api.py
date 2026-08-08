from __future__ import annotations

import hashlib

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from .schemas import TranscriptionAudioMetadata, WhisperTranscriptionResponse
from .service import LocalWhisperService, WhisperUnavailableError

router = APIRouter(tags=["asr"])
service = LocalWhisperService()
MAX_AUDIO_BYTES = 25 * 1024 * 1024


@router.post("/v1/audio/transcriptions", response_model=WhisperTranscriptionResponse)
async def transcribe_audio(
    file: UploadFile = File(...),
    model: str = Form("small"),
    language: str = Form("zh-CN"),
    prompt: str | None = Form(None),
    response_format: str = Form("json"),
) -> WhisperTranscriptionResponse:
    if response_format != "json":
        raise HTTPException(status_code=422, detail="??? JSON ????")
    content_type = file.content_type or "application/octet-stream"
    if not content_type.startswith("audio/"):
        raise HTTPException(status_code=415, detail="???????????")
    audio = await file.read(MAX_AUDIO_BYTES + 1)
    if len(audio) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="???????? 25 MiB")
    try:
        text, detected_language, duration_ms = service.transcribe(
            audio, file.filename or "audio.wav", model, "zh" if language.casefold().startswith("zh") else language, prompt,
        )
    except WhisperUnavailableError as exc:
        raise HTTPException(status_code=503, detail={"status": "local_runtime_unavailable", "message": str(exc)}) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return WhisperTranscriptionResponse(
        text=text, language="zh-CN" if detected_language.casefold().startswith("zh") else detected_language, duration_ms=duration_ms, model=model,
        audio=TranscriptionAudioMetadata(
            filename=file.filename or "audio.wav", content_type=content_type,
            size_bytes=len(audio), sha256=hashlib.sha256(audio).hexdigest(),
        ),
    )
