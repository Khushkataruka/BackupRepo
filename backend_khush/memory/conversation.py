"""
PowerMind — Conversation Memory
Sliding-window multi-turn conversation buffer with session persistence.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config.settings import get_settings

logger = logging.getLogger(__name__)


@dataclass
class ConversationTurn:
    query: str
    response: str
    confidence_level: str
    confidence_score: float
    points: List[Dict[str, Any]] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())


@dataclass
class Session:
    session_id: str
    turns: List[ConversationTurn] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())


class ConversationMemory:
    """Manages multi-turn conversation sessions with disk persistence."""

    def __init__(self) -> None:
        cfg = get_settings().memory
        self.max_turns = cfg.max_turns
        self.persist_dir = Path(cfg.persistence_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.sessions: Dict[str, Session] = {}

    def create_session(self) -> str:
        sid = uuid.uuid4().hex[:12]
        self.sessions[sid] = Session(session_id=sid)
        logger.info("Created session: %s", sid)
        return sid

    def add_turn(self, session_id: str, query: str, response: str,
                 confidence_level: str, confidence_score: float,
                 points: Optional[List[Dict[str, Any]]] = None) -> None:
        session = self._get_or_create(session_id)
        turn = ConversationTurn(
            query=query, response=response,
            confidence_level=confidence_level, confidence_score=confidence_score,
            points=points or [],
        )
        session.turns.append(turn)
        # Sliding window
        if len(session.turns) > self.max_turns:
            session.turns = session.turns[-self.max_turns:]
        session.updated_at = datetime.utcnow().isoformat()
        self._persist(session)

    def get_history(self, session_id: str) -> List[Tuple[str, str]]:
        """Return (query, response) pairs for context."""
        session = self._get_or_create(session_id)
        return [(t.query, t.response) for t in session.turns]

    def get_session(self, session_id: str) -> Optional[Session]:
        if session_id in self.sessions:
            return self.sessions[session_id]
        return self._load(session_id)

    def list_all_sessions(self) -> List[Dict[str, Any]]:
        """Scan persisted session files and return summary metadata."""
        summaries = []
        for path in sorted(self.persist_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                turns = data.get("turns", [])
                # Derive title from first user query
                title = "New Chat"
                if turns:
                    first_query = turns[0].get("query", "")
                    title = (first_query[:60] + "...") if len(first_query) > 60 else first_query
                summaries.append({
                    "session_id": data.get("session_id", path.stem),
                    "title": title,
                    "message_count": len(turns),
                    "created_at": data.get("created_at", ""),
                    "updated_at": data.get("updated_at", ""),
                })
            except Exception as e:
                logger.warning("Failed to read session file %s: %s", path, e)
        return summaries

    def delete_session(self, session_id: str) -> bool:
        """Delete a session from memory and disk."""
        self.sessions.pop(session_id, None)
        path = self.persist_dir / f"{session_id}.json"
        if path.exists():
            path.unlink()
            logger.info("Deleted session: %s", session_id)
            return True
        return False

    def _get_or_create(self, session_id: str) -> Session:
        if session_id not in self.sessions:
            loaded = self._load(session_id)
            if loaded:
                self.sessions[session_id] = loaded
            else:
                self.sessions[session_id] = Session(session_id=session_id)
        return self.sessions[session_id]

    def _persist(self, session: Session) -> None:
        path = self.persist_dir / f"{session.session_id}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(session), f, indent=2, default=str)

    def _load(self, session_id: str) -> Optional[Session]:
        path = self.persist_dir / f"{session_id}.json"
        if not path.exists():
            return None
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        turns = []
        for t in data.get("turns", []):
            turns.append(ConversationTurn(
                query=t["query"],
                response=t["response"],
                confidence_level=t["confidence_level"],
                confidence_score=t["confidence_score"],
                points=t.get("points", []),
                timestamp=t.get("timestamp", ""),
            ))
        return Session(
            session_id=data["session_id"], turns=turns,
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )
