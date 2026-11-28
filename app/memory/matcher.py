"""Memory deduplication, conflict resolution, and update handling.

Provides lightweight text normalization, matching, and conflict-aware superseding
optimized for SQLite and the mobile runtime.
"""

from dataclasses import dataclass
from enum import Enum
import logging
import re
from typing import List, Optional, Tuple

from app.memory.database import Database
from app.memory.extractor import CandidateMemory
from app.memory.models import (
    EpistemicStatus,
    Memory,
    MemoryCategory,
    MemoryScope,
    MemoryStatus,
    RelationshipType,
    utc_now_iso,
)

logger = logging.getLogger("maaya.memory.matcher")


class MatchAction(str, Enum):
    """Action to take for a candidate memory after deduplication analysis."""
    INSERT_NEW = "insert_new"              # Novel memory
    IGNORE_DUPLICATE = "ignore_duplicate"  # Identical active memory exists
    SUPERSEDE = "supersede"                # Direct correction/update of existing memory
    CONTRADICTS = "contradicts"            # Possible conflict/changing circumstances, link as contradictory


def normalize_text(text: str) -> str:
    """Normalize text for consistent comparison: lowercase, strip punctuation and whitespace."""
    if not text:
        return ""
    # Lowercase and replace non-alphanumeric characters with spaces
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    # Collapse consecutive spaces
    return " ".join(cleaned.split())


def calculate_overlap_ratio(text_a: str, text_b: str) -> float:
    """Calculate token Jaccard similarity between two texts."""
    norm_a = normalize_text(text_a)
    norm_b = normalize_text(text_b)
    tokens_a = set(norm_a.split())
    tokens_b = set(norm_b.split())
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = tokens_a.intersection(tokens_b)
    union = tokens_a.union(tokens_b)
    return len(intersection) / len(union)


class MemoryDeduplicator:
    """Analyzes candidate memories against existing memories in the database."""

    def __init__(self, db: Database):
        self.db = db

    def evaluate_candidate(
        self,
        candidate: CandidateMemory,
        branch_id: Optional[str] = None,
    ) -> Tuple[MatchAction, Optional[Memory], Optional[str]]:
        """Evaluate a candidate memory against active memories.

        Returns (MatchAction, existing_memory_target, reason).
        """
        # Fetch active memories in the same category and scope
        scope = MemoryScope.BRANCH if branch_id else MemoryScope.SHARED
        existing_memories = self.db.list_memories(
            category=candidate.category,
            status=MemoryStatus.ACTIVE,
            scope=scope,
            branch_id=branch_id,
            limit=200,
        )

        norm_candidate = normalize_text(candidate.content)

        for existing in existing_memories:
            norm_existing = normalize_text(existing.content)

            # 1. Exact match -> IGNORE_DUPLICATE
            if norm_candidate == norm_existing:
                return MatchAction.IGNORE_DUPLICATE, existing, "Exact duplicate content"

            # 2. Check for explicit correction
            if candidate.epistemic_status == EpistemicStatus.CORRECTED:
                # If high overlap or same topic, supersede
                overlap = calculate_overlap_ratio(candidate.content, existing.content)
                if overlap >= 0.35:
                    return MatchAction.SUPERSEDE, existing, "User corrected existing memory"

            # 3. High overlap similarity check (>= 0.8)
            overlap = calculate_overlap_ratio(candidate.content, existing.content)
            if overlap >= 0.80:
                # Very high overlap: check if candidate is higher epistemic confidence or more recent
                if candidate.confidence >= (existing.confidence or 0.5):
                    return MatchAction.SUPERSEDE, existing, "Higher confidence or updated wording"
                else:
                    return MatchAction.IGNORE_DUPLICATE, existing, "Near-identical memory with lower confidence"

            # 4. Contradiction / Conflict check
            # Simple keyword negation or opposing preference detection
            if self._is_likely_contradiction(candidate.content, existing.content):
                if candidate.epistemic_status in (EpistemicStatus.CORRECTED, EpistemicStatus.CONFIRMED):
                    return MatchAction.SUPERSEDE, existing, "Confirmed contradiction replaces older memory"
                else:
                    return MatchAction.CONTRADICTS, existing, "Potential contradiction recorded for investigation"

        return MatchAction.INSERT_NEW, None, None

    @staticmethod
    def _is_likely_contradiction(text_a: str, text_b: str) -> bool:
        """Heuristic check for contradictory preferences or opposite assertions."""
        norm_a = normalize_text(text_a)
        norm_b = normalize_text(text_b)

        # Opposite pairs
        opposite_pairs = [
            ("prefers concise", "prefers detailed"),
            ("likes", "dislikes"),
            ("prefers", "avoids"),
            ("always", "never"),
        ]
        for op1, op2 in opposite_pairs:
            if (op1 in norm_a and op2 in norm_b) or (op2 in norm_a and op1 in norm_b):
                return True
        return False
