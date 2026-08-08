from uuid import UUID

from fastapi import APIRouter, HTTPException, status

from .schemas import *
from .service import service

router = APIRouter(prefix="/api/v1/fine-tuning", tags=["fine-tuning"])


@router.post("/datasets/export", response_model=DatasetExportResponse, status_code=status.HTTP_201_CREATED)
async def export_dataset(request: DatasetExportRequest) -> DatasetExportResponse:
    return service.export_dataset(request)


@router.post("/datasets/import", response_model=DatasetImportResponse, status_code=status.HTTP_201_CREATED)
async def import_dataset(request: DatasetImportRequest) -> DatasetImportResponse:
    return service.import_dataset(request)


@router.post("/speech-samples/generate", response_model=SpeechSampleGenerationResponse)
async def generate_speech_samples(request: SpeechSampleGenerationRequest) -> SpeechSampleGenerationResponse:
    samples = service.generate_speech_samples(request)
    return SpeechSampleGenerationResponse(samples=samples, generated_count=len(samples))


@router.post("/speech-samples/validate", response_model=SpeechSampleValidationResponse)
async def validate_speech_samples(request: SpeechSampleValidationRequest) -> SpeechSampleValidationResponse:
    return service.validate_speech_samples(request.samples)


@router.post("/tasks/sft", response_model=MockTaskResponse, status_code=status.HTTP_202_ACCEPTED)
async def create_sft_task(request: MockTaskRequest) -> MockTaskResponse:
    return service.create_task(TaskKind.SFT, request)


@router.post("/tasks/dpo", response_model=MockTaskResponse, status_code=status.HTTP_202_ACCEPTED)
async def create_dpo_task(request: MockTaskRequest) -> MockTaskResponse:
    return service.create_task(TaskKind.DPO, request)


@router.post("/tasks/lora", response_model=MockTaskResponse, status_code=status.HTTP_202_ACCEPTED)
async def create_lora_task(request: MockTaskRequest) -> MockTaskResponse:
    return service.create_task(TaskKind.LORA, request)


@router.get("/tasks/{task_id}", response_model=MockTaskResponse)
async def get_task(task_id: UUID):
    try:
        return service.tasks[task_id]
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="task not found") from exc


@router.patch("/tasks/{task_id}", response_model=MockTaskResponse)
async def update_task(task_id: UUID, request: TaskStatusUpdateRequest) -> MockTaskResponse:
    try:
        return service.update_task(task_id, request)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/models/register", response_model=ModelVersion, status_code=status.HTTP_201_CREATED)
async def register_model(request: ModelRegisterRequest) -> ModelVersion:
    try:
        return service.register_model(request)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/models", response_model=list[ModelVersion])
async def list_models() -> list[ModelVersion]:
    return list(service.models.values())


@router.post("/models/{version}/rollback", response_model=RollbackResponse)
async def rollback_model(version: str) -> RollbackResponse:
    try:
        return service.rollback(version)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/evaluations", response_model=EvaluationRecord, status_code=status.HTTP_201_CREATED)
async def record_evaluation(request: EvaluationCreateRequest) -> EvaluationRecord:
    try:
        return service.record_evaluation(request)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/evaluations/{model_version}", response_model=list[EvaluationRecord])
async def list_evaluations(model_version: str) -> list[EvaluationRecord]:
    return [item for item in service.evaluations if item.model_version == model_version]


@router.post("/adapters/register", response_model=AdapterVersion, status_code=status.HTTP_201_CREATED)
async def register_adapter(request: AdapterRegisterRequest) -> AdapterVersion:
    try:
        return service.register_adapter(request)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/adapters", response_model=list[AdapterVersion])
async def list_adapters() -> list[AdapterVersion]:
    return list(service.adapters.values())


@router.post("/adapters/{version}/switch", response_model=AdapterSwitchResponse)
async def switch_adapter(version: str) -> AdapterSwitchResponse:
    try:
        return service.switch_adapter(version)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/adapters/{version}/rollback", response_model=AdapterSwitchResponse)
async def rollback_adapter(version: str) -> AdapterSwitchResponse:
    try:
        return service.rollback_adapter(version)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/adapters/compare", response_model=AdapterComparison)
async def compare_adapters(before: str, after: str) -> AdapterComparison:
    try:
        return service.compare_adapters(before, after)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
