from __future__ import annotations

from typing import Any
import asyncio
from uuid import UUID

from .latency import SEGMENTS, extract_latency, percentile
from .models import BadCase, EvaluationRecord, EvaluationReport, EvaluationRequest, LatencyAggregate, LatencyDetails, SFTCandidate
from .reporting import build_quality_scores, quality_overall
from .rules import score_request, weighted_score


class EvaluationService:
    def __init__(self) -> None:
        self._records: dict[UUID, EvaluationRecord] = {}
        self._reports: dict[UUID, EvaluationReport] = {}
        self._bad_cases: dict[UUID, BadCase] = {}
        self._sft_candidates: dict[str, SFTCandidate] = {}
        self._hydrated = False
        self._hydrate_lock = asyncio.Lock()

    async def ensure_hydrated(self) -> None:
        from app.persistence import load_evaluation_bundles
        if self._hydrated:
            return
        async with self._hydrate_lock:
            if self._hydrated:
                return
            for bundle in await load_evaluation_bundles():
                try:
                    record = EvaluationRecord.model_validate(bundle["record"])
                    self._records[record.evaluation_id] = record
                    if bundle.get("report"):
                        report = EvaluationReport.model_validate(bundle["report"])
                        self._reports[report.report_id] = report
                    if bundle.get("bad_case"):
                        bad = BadCase.model_validate(bundle["bad_case"])
                        self._bad_cases[bad.bad_case_id] = bad
                    if bundle.get("candidate"):
                        candidate = SFTCandidate.model_validate(bundle["candidate"])
                        self._sft_candidates[candidate.candidate_id] = candidate
                except Exception:
                    continue
            self._hydrated = True

    async def persist_record(self, record: EvaluationRecord) -> None:
        from app.persistence import persist_evaluation_bundle
        report = self._reports.get(record.report_id) if record.report_id else None
        bad_case = self._bad_cases.get(record.bad_case_id) if record.bad_case_id else None
        candidate = self._sft_candidates.get(record.sft_candidate_id) if record.sft_candidate_id else None
        await persist_evaluation_bundle(
            record.model_dump(mode="json"),
            report.model_dump(mode="json") if report else None,
            bad_case.model_dump(mode="json") if bad_case else None,
            candidate.model_dump(mode="json") if candidate else None,
        )

    def evaluate(self, request: EvaluationRequest) -> EvaluationRecord:
        scores, tags, evidence, severity = score_request(request)
        overall, passed = weighted_score(scores, tags)
        event = request.event
        payload = event.get("payload", event) if isinstance(event, dict) else {}
        event_id = _parse_uuid(event.get("event_id")) if isinstance(event, dict) else None
        routing_path, latency_metrics, timeout, fallback_reason, cache_hit = extract_latency(request, payload)
        quality_scores = build_quality_scores(scores, payload, tags)
        quality_score, quality_passed = quality_overall(quality_scores, tags)
        trip_id = event.get("trip_id") or payload.get("trip_id") if isinstance(event, dict) else payload.get("trip_id")
        source_event_id = str(event.get("event_id")) if isinstance(event, dict) and event.get("event_id") else None
        record = EvaluationRecord(
            event_id=event_id,
            session_id=payload.get("session_id"),
            turn_id=payload.get("turn_id"),
            trace_id=str(event.get("trace_id", "unknown")) if isinstance(event, dict) else "unknown",
            scores=scores,
            overall=overall,
            passed=passed,
            failure_tags=tags,
            severity=severity,
            evidence=evidence,
            is_low_score=not quality_passed or quality_score < 75,
            latency_details=LatencyDetails(
                routing_path=routing_path,
                first_event_ms=latency_metrics["first_event"],
                first_token_ms=latency_metrics["first_token"],
                safety_latency_ms=latency_metrics["safety"],
                rag_latency_ms=latency_metrics["rag"],
                model_latency_ms=latency_metrics["model"],
                tool_latency_ms=latency_metrics["tool"],
                total_latency_ms=latency_metrics["total"],
                timeout=timeout,
                fallback_reason=fallback_reason,
                cache_hit=cache_hit,
            ),
            trip_id=trip_id,
            source_event_id=source_event_id,
            quality_scores=quality_scores,
            quality_overall=quality_score,
        )
        reasons = list(dict.fromkeys(tags))
        report = EvaluationReport(
            evaluation_id=record.evaluation_id,
            trip_id=trip_id,
            session_id=record.session_id,
            source_event_id=source_event_id,
            scores=quality_scores,
            overall=quality_score,
            passed=quality_passed,
            summary="????" if quality_passed else "????????? Bad Case",
            reasons=reasons,
        )
        record.report_id = report.report_id
        self._reports[report.report_id] = report
        is_test = bool((event.get("is_test") if isinstance(event, dict) else False) or payload.get("is_test"))
        if not quality_passed:
            bad_case = BadCase(
                evaluation_id=record.evaluation_id,
                report_id=report.report_id,
                trip_id=trip_id,
                session_id=record.session_id,
                source_event_id=source_event_id,
                severity=record.severity if record.severity != "none" else "minor",
                reason_codes=reasons or ["quality_score_below_threshold"],
            )
            record.bad_case_id = bad_case.bad_case_id
            self._bad_cases[bad_case.bad_case_id] = bad_case
            if not is_test:
                candidate_id = f"sft-{record.evaluation_id.hex[:16]}"
                candidate = SFTCandidate(
                    candidate_id=candidate_id,
                    evaluation_id=record.evaluation_id,
                    bad_case_id=bad_case.bad_case_id,
                    source_event_id=source_event_id or f"evaluation:{record.evaluation_id}",
                    trip_id=trip_id,
                    session_id=record.session_id,
                    input_text=str(payload.get("text") or payload.get("scenario") or "unknown_interaction"),
                    expected_behavior="??????????????????",
                    score_feedback={"overall": quality_score, "dimensions": quality_scores.model_dump(), "reason_codes": bad_case.reason_codes},
                )
                record.sft_candidate_id = candidate_id
                self._sft_candidates[candidate_id] = candidate
        self._records[record.evaluation_id] = record
        return record

    async def evaluate_published_event(self, event: Any) -> None:
        """Non-blocking publisher target for completed vehicle interactions."""
        values = event.model_dump(mode="json") if hasattr(event, "model_dump") else dict(event)
        payload = values.get("payload", {}) if isinstance(values.get("payload"), dict) else {}
        awaitable_request = EvaluationRequest(
            event=values,
            vehicle_interaction={"reply": payload.get("reply"), "action": payload.get("action")},
            rag=payload.get("rag", {}) if isinstance(payload.get("rag"), dict) else {},
            safety_events=[*values.get("passenger_events", []), *values.get("road_events", [])],
        )
        record = self.evaluate(awaitable_request)
        await self.persist_record(record)

    def get(self, evaluation_id: UUID) -> EvaluationRecord | None:
        return self._records.get(evaluation_id)

    def list_records(self, low_score_only: bool = False) -> list[EvaluationRecord]:
        records = list(self._records.values())
        return [record for record in records if record.is_low_score] if low_score_only else records

    def get_report(self, report_id: UUID) -> EvaluationReport | None:
        return self._reports.get(report_id)

    def list_bad_cases(self) -> list[BadCase]:
        return list(self._bad_cases.values())

    def list_sft_candidates(self) -> list[SFTCandidate]:
        return list(self._sft_candidates.values())

    def latency_metrics(self, routing_path: str | None = None) -> LatencyAggregate:
        records = [record for record in self._records.values() if routing_path is None or record.latency_details.routing_path == routing_path]
        fields = {
            "first_event": "first_event_ms", "first_token": "first_token_ms",
            "safety": "safety_latency_ms", "rag": "rag_latency_ms",
            "model": "model_latency_ms", "tool": "tool_latency_ms",
            "total": "total_latency_ms",
        }
        values = {
            segment: [value for record in records if (value := getattr(record.latency_details, fields[segment])) is not None]
            for segment in SEGMENTS
        }
        timeout_count = sum(record.latency_details.timeout for record in records)
        return LatencyAggregate(
            count=len(records),
            timeout_count=timeout_count,
            timeout_rate=round(timeout_count / len(records), 4) if records else 0,
            p50_ms={segment: percentile(items, 50) for segment, items in values.items()},
            p95_ms={segment: percentile(items, 95) for segment, items in values.items()},
        )


def _parse_uuid(value: object) -> UUID | None:
    """Accept contract UUIDs while tolerating legacy string event identifiers."""
    if value is None:
        return None
    try:
        return UUID(str(value))
    except (TypeError, ValueError, AttributeError):
        return None
