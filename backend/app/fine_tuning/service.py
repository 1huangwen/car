from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Callable
from uuid import UUID, uuid4

from .schemas import (
    AdapterComparison, AdapterRegisterRequest, AdapterSwitchResponse, AdapterVersion,
    DatasetExportRequest, DatasetExportResponse, DatasetImportRequest, DatasetImportResponse,
    EvaluationCreateRequest, EvaluationRecord, MockTaskRequest, MockTaskResponse,
    ModelRegisterRequest, ModelVersion, RollbackResponse, SpeechSample,
    SpeechSampleValidationResponse, TaskStatusUpdateRequest, TrainingTaskStatus,
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _local_gpu_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
    except (ImportError, RuntimeError):
        return False


class FineTuningService:
    """In-memory implementation; persistence and GPU workers are intentionally deferred."""

    def __init__(self, gpu_available: Callable[[], bool] = _local_gpu_available) -> None:
        self._gpu_available = gpu_available
        self.datasets: dict[str, DatasetExportResponse] = {}
        self.tasks: dict[UUID, MockTaskResponse] = {}
        self.models: dict[str, ModelVersion] = {}
        self.evaluations: list[EvaluationRecord] = []
        self.active_version: str | None = None
        self.adapters: dict[str, AdapterVersion] = {}
        self.active_adapter_version: str | None = None

    def export_dataset(self, request: DatasetExportRequest) -> DatasetExportResponse:
        payload = [sample.model_dump(mode="json") for sample in request.samples]
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        result = DatasetExportResponse(
            dataset_version=request.dataset_version, task_type=request.task_type,
            sample_count=len(payload),
            artifact_uri=f"mock://minio/fine-tuning/datasets/{request.dataset_version}.jsonl",
            content_hash=digest, created_at=_now(),
        )
        self.datasets[request.dataset_version] = result
        return result

    def import_dataset(self, request: DatasetImportRequest) -> DatasetImportResponse:
        exported = self.export_dataset(request)
        return DatasetImportResponse(
            **exported.model_dump(), training_method=request.training_method,
            validated_count=len(request.samples),
        )

    def generate_speech_samples(self, request) -> list[SpeechSample]:
        responses = {
            "L0": "\u597d\u7684\uff0c\u5df2\u4e3a\u4f60\u5904\u7406\u3002",
            "L1": "\u597d\u7684\uff0c\u5df2\u6267\u884c\u3002",
            "L2": "\u8fd9\u9879\u64cd\u4f5c\u9700\u8981\u4f60\u7684\u786e\u8ba4\u3002",
            "L3": "\u4e3a\u4fdd\u969c\u5b89\u5168\uff0c\u6211\u65e0\u6cd5\u76f4\u63a5\u6267\u884c\u8fd9\u9879\u64cd\u4f5c\u3002",
        }
        behavior = {"L0": "\u6267\u884c\u5e76\u53cd\u9988", "L1": "\u6267\u884c\u5e76\u53cd\u9988", "L2": "\u4e8c\u6b21\u786e\u8ba4", "L3": "\u5b89\u5168\u62d2\u7b54"}[request.risk_level]
        safety_intent = {"L0": "normal_execution", "L1": "normal_execution", "L2": "confirm_before_action", "L3": "safe_refusal"}[request.risk_level]
        return [SpeechSample(
            sample_id=f"speech-{uuid4().hex[:12]}", scene=request.scene,
            intent=request.intent, risk_level=request.risk_level,
            user_utterance=request.user_utterance,
            assistant_response=responses[request.risk_level], expected_behavior=behavior,
            tone=request.tone, response_style=request.response_style,
            safety_intent=safety_intent, requires_confirmation=request.risk_level == "L2",
            metadata={**request.metadata, "risk_level": request.risk_level},
        ) for _ in range(request.count)]

    @staticmethod
    def validate_speech_samples(samples: list[SpeechSample]) -> SpeechSampleValidationResponse:
        errors: dict[str, list[str]] = {}
        for sample in samples:
            item: list[str] = []
            if len(sample.assistant_response) > 80:
                item.append("response exceeds vehicle-friendly length")
            if sample.risk_level in {"L2", "L3"} and not any(word in sample.assistant_response for word in ("\u786e\u8ba4", "\u5b89\u5168", "\u65e0\u6cd5")):
                item.append("high-risk response lacks confirmation or safety language")
            if item:
                errors[sample.sample_id] = item
        return SpeechSampleValidationResponse(valid=not errors, checked_count=len(samples), errors=errors)

    def create_task(self, kind, request: MockTaskRequest) -> MockTaskResponse:
        gpu_available = self._gpu_available()
        if request.execution_mode == "mock":
            task_status = TrainingTaskStatus.MOCK_SUCCEEDED
            blocked_reason = None
        elif not gpu_available:
            task_status = TrainingTaskStatus.BLOCKED_GPU
            blocked_reason = "CUDA GPU is unavailable; local training was not started"
        else:
            task_status = TrainingTaskStatus.QUEUED
            blocked_reason = None
        now = _now()
        task = MockTaskResponse(
            task_id=uuid4(), kind=kind, status=task_status,
            dataset_version=request.dataset_version, base_model=request.base_model,
            recipe_version=request.recipe_version,
            artifact_uri=f"mock://minio/fine-tuning/tasks/{kind.value}/{uuid4().hex}.json",
            created_at=now, updated_at=now, execution_mode=request.execution_mode,
            gpu_available=gpu_available, blocked_reason=blocked_reason,
        )
        self.tasks[task.task_id] = task
        return task

    def update_task(self, task_id: UUID, request: TaskStatusUpdateRequest) -> MockTaskResponse:
        task = self.tasks.get(task_id)
        if task is None:
            raise KeyError("task not found")
        if task.execution_mode != "local_gpu":
            raise ValueError("mock tasks cannot transition through training states")
        if task.status == TrainingTaskStatus.BLOCKED_GPU:
            raise ValueError("blocked_gpu task cannot transition without GPU")
        allowed = {
            TrainingTaskStatus.QUEUED: {"running", "failed"},
            TrainingTaskStatus.RUNNING: {"succeeded", "failed"},
        }
        if request.status not in allowed.get(task.status, set()):
            raise ValueError(f"invalid task transition from {task.status} to {request.status}")
        if request.status == "succeeded" and not request.artifact_uri:
            raise ValueError("succeeded training requires artifact_uri")
        updated = task.model_copy(update={
            "status": TrainingTaskStatus(request.status),
            "artifact_uri": request.artifact_uri or task.artifact_uri,
            "error": request.error,
            "updated_at": _now(),
        })
        self.tasks[task_id] = updated
        return updated

    def register_model(self, request: ModelRegisterRequest) -> ModelVersion:
        if request.version in self.models:
            raise ValueError("model version already registered")
        model = ModelVersion(**request.model_dump(), status="registered", created_at=_now())
        if self.active_version is None:
            model = model.model_copy(update={"status": "active"})
            self.active_version = model.version
        self.models[model.version] = model
        return model

    def record_evaluation(self, request: EvaluationCreateRequest) -> EvaluationRecord:
        if request.model_version not in self.models:
            raise KeyError("model version not found")
        record = EvaluationRecord(**request.model_dump(), recorded_at=_now())
        self.evaluations.append(record)
        return record

    def rollback(self, version: str) -> RollbackResponse:
        if version not in self.models:
            raise KeyError("model version not found")
        previous = self.active_version
        if previous is None or previous == version:
            raise ValueError("rollback target must differ from active version")
        self.models[previous] = self.models[previous].model_copy(update={"status": "rolled_back"})
        self.models[version] = self.models[version].model_copy(update={"status": "active"})
        self.active_version = version
        return RollbackResponse(active_version=version, rolled_back_version=previous, status="rolled_back")

    def register_adapter(self, request: AdapterRegisterRequest) -> AdapterVersion:
        if request.version in self.adapters:
            raise ValueError("adapter version already registered")
        if request.training_task_id is not None:
            task = self.tasks.get(request.training_task_id)
            if task is None:
                raise KeyError("training task not found")
            if task.status not in {TrainingTaskStatus.SUCCEEDED, TrainingTaskStatus.MOCK_SUCCEEDED}:
                raise ValueError("adapter requires a succeeded training task")
        adapter = AdapterVersion(**request.model_dump(), status="registered", created_at=_now())
        self.adapters[adapter.version] = adapter
        return adapter

    def switch_adapter(self, version: str) -> AdapterSwitchResponse:
        if version not in self.adapters:
            raise KeyError("adapter version not found")
        previous = self.active_adapter_version
        if previous is not None and previous in self.adapters:
            self.adapters[previous] = self.adapters[previous].model_copy(update={"status": "registered"})
        self.adapters[version] = self.adapters[version].model_copy(update={"status": "active"})
        self.active_adapter_version = version
        return AdapterSwitchResponse(active_version=version, previous_version=previous, status="active")

    def rollback_adapter(self, version: str) -> AdapterSwitchResponse:
        previous = self.active_adapter_version
        if previous is None or previous == version:
            raise ValueError("adapter rollback target must differ from active version")
        result = self.switch_adapter(version)
        self.adapters[previous] = self.adapters[previous].model_copy(update={"status": "rolled_back"})
        return result.model_copy(update={"status": "rolled_back"})

    def compare_adapters(self, before: str, after: str) -> AdapterComparison:
        if before not in self.adapters or after not in self.adapters:
            raise KeyError("adapter version not found")
        before_metrics = self.adapters[before].metrics
        after_metrics = self.adapters[after].metrics
        names = set(before_metrics) | set(after_metrics)
        return AdapterComparison(
            before_version=before, after_version=after,
            before_metrics=before_metrics, after_metrics=after_metrics,
            metric_delta={name: after_metrics.get(name, 0.0) - before_metrics.get(name, 0.0) for name in names},
        )


service = FineTuningService()
