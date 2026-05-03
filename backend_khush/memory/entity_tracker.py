"""
PowerMind — Entity Tracker
Tracks key entities across conversation turns for reference resolution.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from typing import Dict, List, Set

logger = logging.getLogger(__name__)

# Simple noun-phrase pattern (capitalized words, multi-word terms)
_ENTITY_RE = re.compile(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b')
_TECHNICAL_RE = re.compile(r'\b([A-Z]{2,}[a-z]*(?:\s+[A-Z][a-z]+)*)\b')


class EntityTracker:
    """Tracks entities mentioned across conversation turns."""

    def __init__(self) -> None:
        # entity_name → set of session turns where mentioned
        self.entities: Dict[str, Set[int]] = defaultdict(set)
        self.turn_count: int = 0

    def extract_entities(self, text: str) -> List[str]:
        """Extract candidate entities from text."""
        proper = set(_ENTITY_RE.findall(text))
        technical = set(_TECHNICAL_RE.findall(text))
        # Filter out very short or common words
        stopwords = {
            "The", "This", "That", "These", "Those", "What", "When",
            "Where", "Which", "How", "Why", "Yes", "No", "Can", "Could",
            "Would", "Should", "May", "Will", "Do", "Does", "Did",
            "Are", "Is", "Was", "Were", "Have", "Has", "Had", "Not",
            "Also", "But", "And", "For", "With", "From", "Into",
        }
        all_entities = (proper | technical) - stopwords
        return [e for e in all_entities if len(e) > 2]

    def track(self, text: str) -> List[str]:
        """Extract and track entities from a conversation turn."""
        self.turn_count += 1
        entities = self.extract_entities(text)
        for ent in entities:
            self.entities[ent].add(self.turn_count)
        return entities

    def get_recent_entities(self, last_n_turns: int = 3) -> List[str]:
        """Get entities mentioned in recent turns."""
        cutoff = max(0, self.turn_count - last_n_turns)
        recent = []
        for ent, turns in self.entities.items():
            if any(t > cutoff for t in turns):
                recent.append(ent)
        return recent

    def get_entity_context(self) -> str:
        """Build a context string of tracked entities."""
        recent = self.get_recent_entities()
        if not recent:
            return ""
        return "Previously discussed topics: " + ", ".join(recent[:10])

    def reset(self) -> None:
        self.entities.clear()
        self.turn_count = 0
