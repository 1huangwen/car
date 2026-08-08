from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.asr import api
from app.asr.service import LocalWhisperService


def test_whisper_compatible_route_with_local_transcriber(monkeypatch) -> None:
    monkeypatch.setattr(
        api,
        "service",
        LocalWhisperService(transcriber=lambda path, model, language, prompt: ("????", language or "zh", 800)),
    )
    app = FastAPI()
    app.include_router(api.router)
    response = TestClient(app).post(
        "/v1/audio/transcriptions",
        files={"file": ("sample.wav", b"RIFF-local-audio", "audio/wav")},
        data={"model": "small", "language": "zh", "response_format": "json"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "????"
    assert body["provider"] == "local-whisper"
    assert body["audio"]["size_bytes"] == len(b"RIFF-local-audio")


def test_whisper_route_reports_local_runtime_unavailable(monkeypatch) -> None:
    unavailable = LocalWhisperService()
    monkeypatch.setattr(api, "service", unavailable)
    monkeypatch.setattr("app.asr.service.importlib.util.find_spec", lambda name: None)
    app = FastAPI()
    app.include_router(api.router)
    response = TestClient(app).post(
        "/v1/audio/transcriptions",
        files={"file": ("sample.wav", b"RIFF-local-audio", "audio/wav")},
        data={"model": "small"},
    )
    assert response.status_code == 503
    assert response.json()["detail"]["status"] == "local_runtime_unavailable"
