from pydantic import BaseModel, Field


class TranscriptionAudioMetadata(BaseModel):
    filename: str
    content_type: str
    size_bytes: int = Field(ge=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class WhisperTranscriptionResponse(BaseModel):
    text: str
    language: str
    duration_ms: int | None = Field(default=None, ge=0)
    provider: str = "local-whisper"
    model: str
    audio: TranscriptionAudioMetadata
