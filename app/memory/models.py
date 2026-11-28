"""Domain models for MAAYA's model-independent memory architecture."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
import uuid


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO 8601 format."""
    return datetime.now(timezone.utc).isoformat()


class MemoryCategory(str, Enum):
    """Four foundational model-independent memory categories."""
    SEMANTIC = "semantic"        # What is understood to be true (facts, preferences, habits, beliefs)
    EPISODIC = "episodic"        # Events that happened (experiences, achievements, incidents)
    PROCEDURAL = "procedural"    # How something works (workflows, instructions, lessons, repeated processes)
    REFLECTIVE = "reflective"    # Interpretations & observed patterns (hypotheses, perceptions)


class EpistemicStatus(str, Enum):
    """Provenance and epistemological confidence state."""
    EXPLICITLY_STATED = "explicitly_stated"  # Directly spoken by user
    INFERRED = "inferred"                    # Deduced or observed pattern
    CONFIRMED = "confirmed"                  # Verified by user confirmation
    CORRECTED = "corrected"                  # Updated following user correction


class MemoryStatus(str, Enum):
    """Lifecycle status of a memory record."""
    ACTIVE = "active"          # Currently valid and authoritative
    SUPERSEDED = "superseded"  # Replaced by newer memory
    ARCHIVED = "archived"      # Outdated or dormant, retained for history
    DELETED = "deleted"        # Soft-deleted or removed from context


class MemoryScope(str, Enum):
    """Scope of accessibility across conversation contexts."""
    SHARED = "shared"  # Global memory accessible across all conversation threads
    BRANCH = "branch"  # Scoped specifically to a particular conversation branch


class RelationshipType(str, Enum):
    """Relationship between two memory records."""
    SUPERSEDES = "supersedes"    # Newer memory supersedes an older one
    SUPPORTS = "supports"        # Memory acts as evidence for another (e.g. episodic -> reflective)
    CONTRADICTS = "contradicts"  # Memory disputes another
    RELATES_TO = "relates_to"    # Conceptual or topical link
    PART_OF = "part_of"          # Sub-component of a larger concept/project
    CAUSED_BY = "caused_by"      # Causal relationship


class JobStatus(str, Enum):
    """Execution state of a persistent background job."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class SummaryLevel(str, Enum):
    """Hierarchy levels for structured summaries."""
    CONVERSATION = "conversation"
    PROJECT = "project"
    USER_CONTEXT = "user_context"



@dataclass
class Memory:
    """Foundational domain model representing a persistent unit of memory."""
    id: str
    content: str
    category: MemoryCategory
    epistemic_status: EpistemicStatus
    status: MemoryStatus = MemoryStatus.ACTIVE
    scope: MemoryScope = MemoryScope.SHARED
    branch_id: Optional[str] = None
    confidence: Optional[float] = None  # 0.0 to 1.0 or None if unknown
    source_conversation_id: Optional[str] = None
    source_message_id: Optional[str] = None
    source_description: Optional[str] = None
    event_timestamp: Optional[str] = None
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    superseded_by: Optional[str] = None
    correction_notes: Optional[str] = None
    timezone_offset: Optional[str] = None

    def __post_init__(self):
        # Validate confidence range if provided
        if self.confidence is not None:
            if not isinstance(self.confidence, (int, float)):
                raise ValueError("Confidence must be a number between 0.0 and 1.0")
            if not (0.0 <= float(self.confidence) <= 1.0):
                raise ValueError("Confidence must be between 0.0 and 1.0")
            self.confidence = float(self.confidence)

        # Enforce enum types
        if isinstance(self.category, str):
            self.category = MemoryCategory(self.category)
        if isinstance(self.epistemic_status, str):
            self.epistemic_status = EpistemicStatus(self.epistemic_status)
        if isinstance(self.status, str):
            self.status = MemoryStatus(self.status)
        if isinstance(self.scope, str):
            self.scope = MemoryScope(self.scope)


@dataclass
class MemoryRelationship:
    """Relationship link between two memory units."""
    id: str
    source_memory_id: str
    target_memory_id: str
    relationship_type: RelationshipType
    created_at: str = field(default_factory=utc_now_iso)

    def __post_init__(self):
        if self.source_memory_id == self.target_memory_id:
            raise ValueError("A memory cannot have a relationship with itself")
        if isinstance(self.relationship_type, str):
            self.relationship_type = RelationshipType(self.relationship_type)


@dataclass
class ExtractionJob:
    """Durable job record for extracting memories from messages."""
    id: str
    conversation_id: str
    message_id: str
    status: JobStatus = JobStatus.PENDING
    retry_count: int = 0
    max_retries: int = 3
    error_message: Optional[str] = None
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    completed_at: Optional[str] = None

    def __post_init__(self):
        if isinstance(self.status, str):
            self.status = JobStatus(self.status)


@dataclass
class Summary:
    """Hierarchical structured summary."""
    id: str
    level: SummaryLevel
    target_id: str  # conversation_id, project_id, or "user"
    content: str
    source_references: List[str] = field(default_factory=list)  # list of memory_ids or message_ids
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    def __post_init__(self):
        if isinstance(self.level, str):
            self.level = SummaryLevel(self.level)
        if isinstance(self.source_references, str):
            import json
            try:
                self.source_references = json.loads(self.source_references)
            except Exception:
                self.source_references = [self.source_references]

