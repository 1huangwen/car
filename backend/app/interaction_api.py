"""Provider-neutral interaction metadata endpoints shared by all entrypoints."""

from uuid import UUID

from fastapi import APIRouter
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/v1", tags=["interaction-meta"])


class ProgressResponse(BaseModel):
    task_id: UUID
    status: str = "completed"
    progress: int = Field(default=100, ge=0, le=100)
    phase: str = "completed"
    message: str = "Task completed"


class VoiceTranscriptionRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    locale: str = Field(default="zh-CN", min_length=2, max_length=20)
    source: str = Field(default="browser", min_length=1, max_length=40)


class VoiceTranscriptionResponse(BaseModel):
    text: str
    locale: str
    provider: str = "browser-transcript"
    mock: bool = True


@router.get("/progress/{task_id}", response_model=ProgressResponse)
async def get_progress(task_id: UUID) -> ProgressResponse:
    return ProgressResponse(task_id=task_id)


@router.post("/voice/transcribe", response_model=VoiceTranscriptionResponse)
async def transcribe_voice(request: VoiceTranscriptionRequest) -> VoiceTranscriptionResponse:
    return VoiceTranscriptionResponse(text=request.text.strip(), locale=request.locale)
