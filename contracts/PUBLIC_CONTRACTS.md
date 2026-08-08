# Public production contracts

Canonical Python wire models live in `backend/app/public_contracts.py`. They are additive and do not replace existing API payloads.

| Boundary | Public models | Compatibility rule |
|---|---|---|
| Trip | `TripContext`, `TripEvent` | `trip_id` in existing `DataEvent` remains valid |
| Event | `DataEvent`, `PrivacyMetadata` | Unknown event extensions remain allowed |
| Media | `AssetRef`, `MediaArtifact` | MinIO bucket/object references only; no inline binary payload |
| Cleaning | `CleaningRequest`, `CleaningResult` | Independent of cleaning implementation |
| Evaluation | `EvaluationRequest`, `EvaluationRecord`, `EvaluationEnvelope` | Existing evaluation API is unchanged |
| MCP | `ToolSpec`, `MCPCall`, `MCPResult` | Tool execution remains implementation-neutral |
| SSE | `StreamEvent` | Event types remain `phase`, `safety`, `delta`, `fallback`, `final`, `error` |

All timestamps use RFC 3339/UTC when serialized. Identifiers crossing module boundaries are strings or UUIDs. New fields must be optional or have defaults unless a new versioned endpoint is introduced.
