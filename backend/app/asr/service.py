from __future__ import annotations

import importlib.util
import tempfile
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any


class WhisperUnavailableError(RuntimeError):
    pass


class LocalWhisperService:
    """Lazy local runtime adapter. It never contacts a remote model service."""

    def __init__(self, transcriber: Callable[[Path, str, str | None, str | None], tuple[str, str, int | None]] | None = None) -> None:
        self._transcriber = transcriber

    @property
    def available(self) -> bool:
        return self._transcriber is not None or bool(
            importlib.util.find_spec("faster_whisper") or importlib.util.find_spec("whisper")
        )

    def transcribe(
        self, audio: bytes, filename: str, model: str, language: str | None, prompt: str | None,
    ) -> tuple[str, str, int | None]:
        if not audio:
            raise ValueError("audio file is empty")
        suffix = Path(filename).suffix or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as temporary:
            temporary.write(audio)
            temporary.flush()
            path = Path(temporary.name)
            if self._transcriber is not None:
                return self._transcriber(path, model, language, prompt)
            if importlib.util.find_spec("faster_whisper"):
                return self._faster_whisper(path, model, language, prompt)
            if importlib.util.find_spec("whisper"):
                return self._openai_whisper(path, model, language, prompt)
        raise WhisperUnavailableError(
            "local Whisper runtime is unavailable; install faster-whisper or openai-whisper"
        )

    @staticmethod
    def _faster_whisper(path: Path, model: str, language: str | None, prompt: str | None) -> tuple[str, str, int | None]:
        from faster_whisper import WhisperModel

        device = _asr_device()
        engine = WhisperModel(model, device=device, compute_type="float16" if device == "cuda" else "int8")
        segments, info = engine.transcribe(str(path), language=language, initial_prompt=prompt)
        items = list(segments)
        duration_ms = round(max((item.end for item in items), default=0) * 1000)
        return "".join(item.text for item in items).strip(), info.language, duration_ms

    @staticmethod
    def _openai_whisper(path: Path, model: str, language: str | None, prompt: str | None) -> tuple[str, str, int | None]:
        import whisper

        engine: Any = whisper.load_model(model, device=_asr_device())
        result = engine.transcribe(str(path), language=language, initial_prompt=prompt)
        segments = result.get("segments", [])
        duration_ms = round(max((item.get("end", 0) for item in segments), default=0) * 1000)
        return str(result.get("text", "")).strip(), str(result.get("language", language or "unknown")), duration_ms


def _asr_device() -> str:
    """Select CUDA only when the installed Torch runtime can actually use it."""
    configured = os.getenv("CAR_ASR_DEVICE", "auto").lower()
    if configured in {"cpu", "cuda"}:
        return configured
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"
