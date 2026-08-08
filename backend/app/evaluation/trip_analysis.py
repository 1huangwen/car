from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from hashlib import sha256
from typing import Any
from uuid import UUID

from app.data_events import DataEvent
from app.data_platform.masking import mask_sensitive_text
from app.persistence import persist_with_fallback, query_events

from .models import ContextMessage, ReviewQueueItem, TripAnalysis


class TripAnalysisService:
    SUMMARY_TURNS = 8
    RECENT_MESSAGES = 16

    def __init__(self) -> None:
        self._messages: dict[str, list[ContextMessage]] = {}
        self._analyses: dict[str, TripAnalysis] = {}
        self._review: dict[UUID, ReviewQueueItem] = {}
        self._seen_hashes: set[str] = set()
        self._locks: dict[str, asyncio.Lock] = {}

    async def active_trip_for_session(self, session_id: str) -> str | None:
        try:
            from sqlalchemy import select
            from app.persistence import TripRecord, initialize_schema, session_factory
            await initialize_schema()
            async with session_factory()() as session:
                statement = select(TripRecord.trip_id).where(
                    TripRecord.session_id == session_id,
                    TripRecord.status.notin_(("completed", "cancelled")),
                ).order_by(TripRecord.started_at.desc().nullslast())
                return await session.scalar(statement)
        except Exception:
            try:
                from app.persistence import _fallback_lock, _fallback_trips
                async with _fallback_lock:
                    for trip_id, values in reversed(list(_fallback_trips.items())):
                        if values.get("session_id") == session_id and values.get("status") not in {"completed", "cancelled"}:
                            return trip_id
            except Exception:
                pass
        return None

    async def record_turn(
        self, *, session_id: str, trip_id: str | None, turn_id: str,
        user_text: str, assistant_text: str,
    ) -> None:
        if trip_id and await self._is_sealed(trip_id):
            return
        messages = await self.load_context(session_id=session_id, trip_id=trip_id)
        sequence = max((item.sequence for item in messages), default=-1) + 1
        for role, text in (("user", user_text), ("assistant", assistant_text)):
            redacted, _ = mask_sensitive_text(text)
            event = DataEvent(
                event_type="conversation.message.redacted", trace_id=turn_id,
                trip_id=trip_id, session_id=session_id, classification="PERSONAL",
                payload={"role": role, "redacted_message": redacted, "turn_id": turn_id, "sequence": sequence},
            )
            await persist_with_fallback(event)
            message = ContextMessage(
                event_id=str(event.event_id), trip_id=trip_id, session_id=session_id,
                turn_id=turn_id, sequence=sequence, role=role, redacted_content=redacted,
            )
            self._messages.setdefault(session_id, []).append(message)
            sequence += 1
        turns = len([item for item in self._messages.get(session_id, []) if item.role == "user"])
        if turns and turns % self.SUMMARY_TURNS == 0:
            await self._write_summary(session_id, trip_id, turn_id)

    async def load_context(self, *, session_id: str, trip_id: str | None = None) -> list[ContextMessage]:
        cached = self._messages.get(session_id)
        if cached is not None:
            return [item for item in cached if trip_id is None or item.trip_id == trip_id]
        rows = await query_events(trip_id=trip_id, session_id=session_id, limit=500)
        restored: list[ContextMessage] = []
        for row in reversed(rows):
            if row.get("event_type") not in {"conversation.message.redacted", "conversation.summary.redacted", "user.preference.summary.redacted"}:
                continue
            payload = row.get("payload", {})
            content = payload.get("redacted_message") or payload.get("redacted_summary") or payload.get("preference_summary")
            if not isinstance(content, str):
                continue
            role = payload.get("role", "summary")
            restored.append(ContextMessage(
                event_id=str(row["event_id"]), trip_id=row.get("trip_id"), session_id=session_id,
                turn_id=str(payload.get("turn_id", row.get("trace_id", "restored"))),
                sequence=int(payload.get("sequence", len(restored))), role=role,
                redacted_content=content, created_at=row.get("occurred_at", datetime.now(timezone.utc)),
            ))
        self._messages[session_id] = restored
        return restored

    async def build_model_history(self, session_id: str, trip_id: str | None = None) -> list[dict[str, str]]:
        messages = await self.load_context(session_id=session_id, trip_id=None)
        # Cross-trip reuse is restricted to analyzed preference summaries;
        # raw messages and trip summaries remain scoped to current trip.
        summaries = [item for item in messages if item.role == "preference" or (item.role == "summary" and (trip_id is None or item.trip_id == trip_id))]
        recent = [item for item in messages if item.role in {"user", "assistant"} and (trip_id is None or item.trip_id == trip_id)][-self.RECENT_MESSAGES:]
        result = []
        if summaries:
            result.append({"role": "system", "content": "???????" + summaries[-1].redacted_content})
        result.extend({"role": item.role, "content": item.redacted_content} for item in recent)
        return result

    async def enqueue_trip_end(self, event: DataEvent) -> TripAnalysis:
        existing = self._analyses.get(event.trip_id or "")
        if existing:
            return existing
        analysis = TripAnalysis(
            trip_id=event.trip_id or "unknown", session_id=event.session_id,
            trip_end_event_id=str(event.event_id), status="pending",
        )
        self._analyses[analysis.trip_id] = analysis
        await self._persist_analysis_event(analysis, "trip.analysis.requested")
        asyncio.create_task(self.analyze_trip(analysis.trip_id))
        return analysis

    async def get_analysis(self, trip_id: str) -> TripAnalysis | None:
        analysis = self._analyses.get(trip_id)
        if analysis is None:
            rows = await query_events(trip_id=trip_id, limit=500)
            for row in rows:
                payload = row.get("payload", {})
                values = payload.get("analysis") if isinstance(payload, dict) else None
                if isinstance(values, dict):
                    try:
                        analysis = TripAnalysis.model_validate(values)
                        self._analyses[trip_id] = analysis
                        break
                    except Exception:
                        continue
        if analysis and analysis.status in {"pending", "retryable_failed"}:
            await self.analyze_trip(trip_id)
        return self._analyses.get(trip_id)

    async def analyze_trip(self, trip_id: str) -> TripAnalysis:
        lock = self._locks.setdefault(trip_id, asyncio.Lock())
        async with lock:
            analysis = self._analyses.get(trip_id)
            if analysis is None or analysis.status == "completed":
                return analysis
            analysis = analysis.model_copy(update={"status": "running", "attempt_count": analysis.attempt_count + 1, "updated_at": datetime.now(timezone.utc)})
            self._analyses[trip_id] = analysis
            try:
                rows = await query_events(trip_id=trip_id, limit=500)
                messages = await self.load_context(session_id=analysis.session_id or "", trip_id=trip_id) if analysis.session_id else []
                summary = self._summarize(messages)
                preference = self._preference_summary(messages)
                safety_failed = any((row.get("payload") or {}).get("safety_violation") is True for row in rows)
                media = [row for row in rows if row.get("event_type") == "media.registered"]
                redaction_passed = all(
                    asset.get("redaction_status") in {"redacted", "not_required"}
                    for row in media for asset in row.get("assets", []) if isinstance(asset, dict)
                )
                rag_entries = [(row.get("payload") or {}).get("rag", {}) for row in rows if isinstance((row.get("payload") or {}).get("rag"), dict)]
                citations = [citation for rag in rag_entries for citation in rag.get("citations", [])]
                citations_valid = bool(citations) and all(isinstance(item, dict) and (item.get("source_uri") or item.get("document_id")) for item in citations)
                evaluations = [row for row in rows if row.get("event_type") == "evaluation.completed"]
                quality = round(sum((row.get("payload") or {}).get("quality_score", 80) for row in evaluations) / len(evaluations)) if evaluations else 80
                reuse = 80 if len(messages) >= 2 and len(summary) >= 20 else 60
                confidence = min(1.0, 0.5 + min(len(rows), 20) / 40 + (0.2 if messages else 0))
                known_scenes = {"climate", "driving_climate", "charging", "low_battery_charging", "unsafe_video_request", "fatigue_safety", "safe_parking", "passenger_safety", "roadwork_reroute", "human_handoff", "robotaxi_status"}
                scenes = {str((row.get("payload") or {}).get("scenario")) for row in rows if (row.get("payload") or {}).get("scenario")}
                new_scene = bool(scenes - known_scenes)
                content_hash = sha256(summary.encode("utf-8")).hexdigest()
                duplicate = content_hash in self._seen_hashes
                reasons: list[str] = []
                if not redaction_passed: reasons.append("not_redacted")
                if safety_failed: reasons.append("safety_violation")
                if quality < 65: reasons.append("quality_below_65")
                if duplicate: reasons.append("duplicate")
                if rag_entries and not citations_valid: reasons.append("citation_error")
                if new_scene: reasons.append("new_scene")
                if reasons:
                    decision = "rejected"
                elif quality >= 80 and reuse >= 75 and citations_valid and confidence >= 0.8 and not new_scene:
                    decision = "auto_rag"
                else:
                    decision = "manual_review"
                    if quality < 80: reasons.append("quality_review_band")
                    if confidence < 0.8: reasons.append("confidence_low")
                    if not citations_valid: reasons.append("citation_review_required")
                analysis = analysis.model_copy(update={
                    "status": "completed", "event_count": len(rows), "message_count": len(messages),
                    "tool_count": sum(str(row.get("event_type", "")).startswith("tool") for row in rows),
                    "rag_count": len(rag_entries), "media_count": len(media), "summary": summary,
                    "preference_summary": preference, "quality_score": quality, "reuse_score": reuse,
                    "confidence": confidence, "redaction_passed": redaction_passed,
                    "safety_passed": not safety_failed, "citations_valid": citations_valid,
                    "decision": decision, "decision_reasons": reasons, "error": None,
                    "updated_at": datetime.now(timezone.utc),
                })
                self._analyses[trip_id] = analysis
                self._seen_hashes.add(content_hash)
                await self._seal_and_save_preferences(analysis)
                if decision in {"manual_review", "auto_rag"}:
                    item = ReviewQueueItem(
                        analysis_id=analysis.analysis_id, trip_id=trip_id, session_id=analysis.session_id,
                        source_event_ids=[str(row.get("event_id")) for row in rows], redacted_content=summary,
                        content_hash=content_hash, quality_score=quality, reuse_score=reuse,
                        confidence=confidence, status="pending",
                    )
                    self._review[item.item_id] = item
                    await self._persist_review(item)
                    if decision == "auto_rag":
                        await self.approve(item.item_id, "automatic admission")
                await self._persist_analysis_event(analysis, "trip.analysis.completed")
                return analysis
            except Exception as exc:
                failed = analysis.model_copy(update={"status": "retryable_failed", "error": type(exc).__name__, "updated_at": datetime.now(timezone.utc)})
                self._analyses[trip_id] = failed
                await self._persist_analysis_event(failed, "trip.analysis.failed")
                return failed

    async def list_review(self) -> list[ReviewQueueItem]:
        rows = await query_events(limit=500)
        for row in reversed(rows):
            if not str(row.get("event_type", "")).startswith("rag.review."):
                continue
            values = (row.get("payload") or {}).get("review_item")
            if not isinstance(values, dict):
                continue
            try:
                item = ReviewQueueItem.model_validate(values)
                self._review[item.item_id] = item
            except Exception:
                continue
        return list(self._review.values())

    async def approve(self, item_id: UUID, reason: str) -> ReviewQueueItem | None:
        item = self._review.get(item_id)
        if item is None:
            return None
        try:
            from app.data_platform.api import build_default_service
            from app.data_platform.models import DataDocument
            document_id = f"trip-analysis-{item.analysis_id}"
            service = build_default_service()
            await service.ingest(DataDocument(
                document_id=document_id, source_uri=f"trip-analysis://{item.trip_id}",
                text=item.redacted_content,
                metadata={"trip_id": item.trip_id, "analysis_id": str(item.analysis_id), "source_event_ids": item.source_event_ids, "content_hash": item.content_hash, "is_redacted": True},
            ))
            item = item.model_copy(update={"status": "indexed", "reason": reason, "rag_document_id": document_id, "updated_at": datetime.now(timezone.utc)})
        except Exception as exc:
            item = item.model_copy(update={"status": "index_failed", "reason": type(exc).__name__, "updated_at": datetime.now(timezone.utc)})
        self._review[item_id] = item
        await self._persist_review(item)
        return item

    async def reject(self, item_id: UUID, reason: str) -> ReviewQueueItem | None:
        item = self._review.get(item_id)
        if item is None:
            return None
        item = item.model_copy(update={"status": "rejected", "reason": reason, "updated_at": datetime.now(timezone.utc)})
        self._review[item_id] = item
        await self._persist_review(item)
        return item

    async def _write_summary(self, session_id: str, trip_id: str | None, turn_id: str) -> None:
        messages = self._messages.get(session_id, [])
        summary = self._summarize(messages)
        event = DataEvent(event_type="conversation.summary.redacted", trace_id=turn_id, trip_id=trip_id, session_id=session_id, classification="PERSONAL", payload={"role": "summary", "redacted_summary": summary, "turn_id": turn_id, "sequence": len(messages)})
        await persist_with_fallback(event)
        self._messages[session_id].append(ContextMessage(event_id=str(event.event_id), trip_id=trip_id, session_id=session_id, turn_id=turn_id, sequence=len(messages), role="summary", redacted_content=summary))

    async def _seal_and_save_preferences(self, analysis: TripAnalysis) -> None:
        for event_type, key, value in (("conversation.context.sealed", "analysis_id", str(analysis.analysis_id)), ("user.preference.summary.redacted", "preference_summary", analysis.preference_summary)):
            await persist_with_fallback(DataEvent(event_type=event_type, trace_id=str(analysis.analysis_id), trip_id=analysis.trip_id, session_id=analysis.session_id, classification="PERSONAL", payload={key: value}))

    async def _is_sealed(self, trip_id: str) -> bool:
        if self._analyses.get(trip_id) and self._analyses[trip_id].status == "completed":
            return True
        rows = await query_events(trip_id=trip_id, limit=100)
        return any(row.get("event_type") in {"conversation.context.sealed", "trip.ended"} for row in rows)

    async def _persist_analysis_event(self, analysis: TripAnalysis, event_type: str) -> None:
        await persist_with_fallback(DataEvent(event_type=event_type, trace_id=str(analysis.analysis_id), trip_id=analysis.trip_id, session_id=analysis.session_id, category="system", payload={"analysis": analysis.model_dump(mode="json")}))

    async def _persist_review(self, item: ReviewQueueItem) -> None:
        await persist_with_fallback(DataEvent(event_type=f"rag.review.{item.status}", trace_id=str(item.analysis_id), trip_id=item.trip_id, session_id=item.session_id, category="system", payload={"review_item": item.model_dump(mode="json")}))

    @staticmethod
    def _summarize(messages: list[ContextMessage]) -> str:
        content = "?".join(f"{item.role}:{item.redacted_content}" for item in messages if item.role in {"user", "assistant"})
        return content[-4000:] or "????????"

    @staticmethod
    def _preference_summary(messages: list[ContextMessage]) -> str:
        user_text = "?".join(item.redacted_content for item in messages if item.role == "user")
        return user_text[-1000:] if user_text else "?????"


trip_analysis_service = TripAnalysisService()
