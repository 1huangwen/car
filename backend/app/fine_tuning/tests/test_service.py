import pytest

from app.fine_tuning.schemas import AdapterRegisterRequest, DatasetExportRequest, DatasetImportRequest, MockTaskRequest, ModelRegisterRequest, PreferenceSample, SpeechSampleGenerationRequest, TaskKind, TaskStatusUpdateRequest
from app.fine_tuning.service import FineTuningService


def sample_payload(sample_id: str = "s1") -> dict:
    return {
        "sample_id": sample_id,
        "scene": "climate",
        "intent": "ac_on",
        "risk_level": "L1",
        "messages": [{"role": "user", "content": "????"}],
        "expected_behavior": "?????",
        "source": "data-platform",
        "quality_score": 0.95,
    }


def test_mock_closed_loop() -> None:
    svc = FineTuningService()
    exported = svc.export_dataset(DatasetExportRequest(dataset_version="ds-1", samples=[sample_payload()]))
    assert exported.sample_count == 1
    task = svc.create_task(TaskKind.SFT, MockTaskRequest(dataset_version="ds-1", base_model="qwen-plus", recipe_version="r1"))
    assert task.status == "mock_succeeded"
    first = svc.register_model(ModelRegisterRequest(version="m-1", base_model="qwen-plus", dataset_version="ds-1", recipe_version="r1", artifact_uri=task.artifact_uri))
    second = svc.register_model(ModelRegisterRequest(version="m-2", base_model="qwen-plus", dataset_version="ds-1", recipe_version="r2", artifact_uri=task.artifact_uri))
    assert first.status == "active"
    assert svc.rollback(second.version).active_version == "m-2"


def test_vehicle_speech_validation() -> None:
    svc = FineTuningService()
    samples = svc.generate_speech_samples(SpeechSampleGenerationRequest(scene="safety", intent="brake", user_utterance="????", risk_level="L3"))
    assert svc.validate_speech_samples(samples).valid
    assert "??" in samples[0].assistant_response


def test_dpo_export_requires_preference_fields() -> None:
    with pytest.raises(ValueError, match="dpo export requires"):
        DatasetExportRequest(dataset_version="dpo-1", task_type="dpo", samples=[sample_payload()])

    preference = {
        **sample_payload("p1"),
        "prompt": "????",
        "chosen": "???????",
        "rejected": "?????",
        "preference_reason": "chosen is actionable",
    }
    request = DatasetExportRequest(dataset_version="dpo-1", task_type="dpo", samples=[preference])
    assert isinstance(request.samples[0], PreferenceSample)


def test_feedback_fields_are_exported_and_validated() -> None:
    sample = {
        **sample_payload("feedback-1"),
        "service_plan": [{"service": "safe_parking", "steps": ["find_safe_stop"]}],
        "robotaxi": {"mode": "remote", "service_status": "waiting"},
        "rag": {"hits": [{"document_id": "doc-1"}], "citations": ["doc-1"]},
        "safety_events": [{"severity": "critical", "event_type": "manual_takeover"}],
        "tool_results": [{"status": "completed", "latency_ms": 40}],
        "latency": {"end_to_end_ms": 120},
        "score_feedback": {"overall": 88, "safety": 100, "tool": 90},
    }
    request = DatasetExportRequest(dataset_version="feedback-1", samples=[sample])
    assert request.samples[0].rag["citations"] == ["doc-1"]


def test_speech_metadata_tracks_tone_and_safety_intent() -> None:
    svc = FineTuningService()
    sample = svc.generate_speech_samples(SpeechSampleGenerationRequest(
        scene="safety", intent="brake", user_utterance="????", risk_level="L2",
        tone="calm_concise", response_style="safety_first",
    ))[0]
    assert sample.tone == "calm_concise"
    assert sample.safety_intent == "confirm_before_action"
    assert sample.requires_confirmation is True


def test_latency_routing_metadata_and_high_risk_guard() -> None:
    base = sample_payload("routing-1")
    base.update({"recommended_routing": "fast", "routing_model": "qwen3.7-plus", "first_token_ms": 120, "total_latency_ms": 900, "timeout": False, "cache_hit": True})
    request = DatasetExportRequest(dataset_version="routing-1", samples=[base])
    assert request.samples[0].recommended_routing == "fast"
    assert request.samples[0].cache_hit is True

    high_risk = {**base, "sample_id": "routing-high", "risk_level": "L3"}
    with pytest.raises(ValueError, match="must not recommend local or fast"):
        DatasetExportRequest(dataset_version="routing-high", samples=[high_risk])

    safe = {**high_risk, "recommended_routing": "deep", "routing_model": "qwen3.7-max"}
    accepted = DatasetExportRequest(dataset_version="routing-safe", samples=[safe])
    assert accepted.samples[0].routing_model == "qwen3.7-max"


def test_audio_metadata_and_lora_import_are_strict() -> None:
    payload = sample_payload("audio-1")
    payload["audio_metadata"] = {
        "asset_id": "audio-1", "uri": "minio://redacted/audio-1.wav",
        "content_type": "audio/wav", "duration_ms": 1200, "sample_rate_hz": 16000,
        "channels": 1, "sha256": "a" * 64, "language": "zh", "transcript": "climate",
    }
    request = DatasetImportRequest(
        dataset_version="lora-audio-1", samples=[payload], training_method="lora",
        lora_config={"rank": 16, "alpha": 32},
    )
    result = FineTuningService().import_dataset(request)
    assert result.training_method == "lora"
    assert result.validated_count == 1

    payload["audio_metadata"]["redacted"] = False
    with pytest.raises(ValueError, match="consent_id"):
        DatasetImportRequest(
            dataset_version="invalid-audio", samples=[payload], training_method="lora",
            lora_config={"rank": 16},
        )


def test_local_gpu_task_blocks_without_gpu_and_transitions_with_gpu() -> None:
    blocked = FineTuningService(gpu_available=lambda: False).create_task(
        TaskKind.LORA,
        MockTaskRequest(dataset_version="ds", base_model="local-model", recipe_version="lora-r1", execution_mode="local_gpu"),
    )
    assert blocked.status == "blocked_gpu"
    assert blocked.blocked_reason

    svc = FineTuningService(gpu_available=lambda: True)
    queued = svc.create_task(
        TaskKind.LORA,
        MockTaskRequest(dataset_version="ds", base_model="local-model", recipe_version="lora-r1", execution_mode="local_gpu"),
    )
    running = svc.update_task(queued.task_id, TaskStatusUpdateRequest(status="running"))
    succeeded = svc.update_task(running.task_id, TaskStatusUpdateRequest(status="succeeded", artifact_uri="file:///adapters/a1"))
    assert (queued.status, running.status, succeeded.status) == ("queued", "running", "succeeded")


def test_adapter_switch_rollback_and_comparison() -> None:
    svc = FineTuningService()
    for version, score in (("a1", 0.8), ("a2", 0.9)):
        svc.register_adapter(AdapterRegisterRequest(
            version=version, base_model="local-model", dataset_version="ds",
            artifact_uri=f"file:///adapters/{version}", metrics={"safety": score},
        ))
    assert svc.switch_adapter("a1").active_version == "a1"
    assert svc.switch_adapter("a2").previous_version == "a1"
    assert svc.rollback_adapter("a1").status == "rolled_back"
    assert svc.compare_adapters("a1", "a2").metric_delta["safety"] == pytest.approx(0.1)
