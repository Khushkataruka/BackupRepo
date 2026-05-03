"""
PowerMind — Parent Retriever
Maps child chunk IDs → parent chunks for full context expansion.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from chunking.smart_chunker import Chunk, ChunkStore

logger = logging.getLogger(__name__)


@dataclass
class ParentContext:
    parent_chunk: Chunk
    child_ids: List[str]
    source_child_scores: Dict[str, float]


class ParentRetriever:
    def __init__(self, chunk_store: ChunkStore) -> None:
        self.chunk_store = chunk_store

    def expand(self, child_ids: List[str],
               child_scores: Optional[Dict[str, float]] = None) -> List[ParentContext]:
        """Expand child chunk IDs to their parent contexts, deduplicated."""
        if child_scores is None:
            child_scores = {}

        seen_parents: Dict[str, ParentContext] = {}

        for cid in child_ids:
            parent = self.chunk_store.get_parent_chunk(cid)
            if parent is None:
                continue
            pid = parent.chunk_id
            if pid not in seen_parents:
                seen_parents[pid] = ParentContext(
                    parent_chunk=parent,
                    child_ids=[cid],
                    source_child_scores={cid: child_scores.get(cid, 0.0)},
                )
            else:
                seen_parents[pid].child_ids.append(cid)
                seen_parents[pid].source_child_scores[cid] = child_scores.get(cid, 0.0)

        # Sort by best child score
        contexts = sorted(
            seen_parents.values(),
            key=lambda c: max(c.source_child_scores.values()),
            reverse=True,
        )

        logger.info("Parent expansion: %d children → %d unique parents",
                     len(child_ids), len(contexts))
        return contexts
