from __future__ import annotations

from uuid import uuid4

from .schemas import VehicleState


class MockSessionStore:
    def __init__(self) -> None:
        self._sessions: dict[str, VehicleState] = {}

    def create(self, state: VehicleState | None = None) -> tuple[str, VehicleState]:
        session_id = str(uuid4())
        vehicle_state = state or VehicleState()
        self._sessions[session_id] = vehicle_state
        return session_id, vehicle_state

    def get(self, session_id: str) -> VehicleState:
        try:
            return self._sessions[session_id]
        except KeyError as exc:
            raise LookupError(session_id) from exc

    def set(self, session_id: str, state: VehicleState) -> VehicleState:
        self.get(session_id)
        self._sessions[session_id] = state
        return state

    def restore(self, session_id: str, state: VehicleState) -> VehicleState:
        """Restore an isolated Mock session after service restart."""
        self._sessions[session_id] = state
        return state
