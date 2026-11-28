"""Durable memory extraction queue processor and coordination service.

Handles:
- Processing pending extraction jobs idempotently
- Invoking the extraction adapter without blocking chat requests
- Performing deduplication and conflict checks before persisting memories
- Recovering stale jobs on startup or between chat requests
"""

import asyncio
import logging
from typing import List, Optional
import uuid

from app.memory.database import Database
from app.memory.extractor import CandidateMemory, ExtractionModelAdapter
from app.memory.matcher import MatchAction, MemoryDeduplicator
from app.memory.models import (
    ExtractionJob,
    JobStatus,
    Memory,
    MemoryRelationship,
    MemoryScope,
    MemoryStatus,
    RelationshipType,
    utc_now_iso,
)

logger = logging.getLogger("maaya.memory.processor")


class ExtractionProcessor:
    """Coordinates durable extraction jobs and commits deduplicated memories."""

    def __init__(self, db: Database, adapter: ExtractionModelAdapter):
        self.db = db
        self.adapter = adapter
        self.deduplicator = MemoryDeduplicator(db)
        self._processing_lock = asyncio.Lock()

    async def process_job(self, job: ExtractionJob) -> bool:
        """Process a single extraction job idempotently."""
        # 1. Fetch conversation messages
        messages = self.db.get_messages(job.conversation_id)
        target_message = None
        assistant_reply = None

        for i, m in enumerate(messages):
            if m.id == job.message_id:
                target_message = m
                if i + 1 < len(messages) and messages[i + 1].role == "assistant":
                    assistant_reply = messages[i + 1].content
                break

        if not target_message:
            self.db.update_job_status(job.id, JobStatus.FAILED, error_message="Source message not found")
            return False

        # 2. Extract candidates via model adapter
        try:
            candidates = await self.adapter.extract_candidates(
                user_message=target_message.content,
                assistant_response=assistant_reply,
            )
        except Exception as exc:
            logger.error("Job %s extraction failed: %s", job.id, exc)
            self.db.update_job_status(
                job.id,
                JobStatus.FAILED,
                error_message=str(exc)[:200],
                increment_retry=True,
            )
            return False

        # 3. Deduplicate and persist each candidate
        for cand in candidates:
            self._persist_candidate(cand, job.conversation_id, target_message.id)

        # 4. Mark job completed
        self.db.update_job_status(job.id, JobStatus.COMPLETED)
        return True

    def _persist_candidate(
        self,
        candidate: CandidateMemory,
        conversation_id: str,
        message_id: str,
    ) -> Optional[Memory]:
        """Apply deduplication rules and insert/update memory in the database."""
        action, existing, reason = self.deduplicator.evaluate_candidate(
            candidate, branch_id=candidate.branch_id
        )

        now = utc_now_iso()
        mem_id = str(uuid.uuid4())

        new_mem = Memory(
            id=mem_id,
            content=candidate.content,
            category=candidate.category,
            epistemic_status=candidate.epistemic_status,
            status=MemoryStatus.ACTIVE,
            scope=candidate.scope,
            branch_id=candidate.branch_id,
            confidence=candidate.confidence,
            source_conversation_id=conversation_id,
            source_message_id=message_id,
            source_description=candidate.source_description or "Extracted from dialogue turn",
            event_timestamp=candidate.event_timestamp,
            created_at=now,
            updated_at=now,
        )

        if action == MatchAction.IGNORE_DUPLICATE:
            logger.debug("Ignoring duplicate memory candidate: %s", candidate.content[:40])
            return None

        elif action == MatchAction.SUPERSEDE and existing:
            logger.info("Superseding memory %s with new candidate: %s", existing.id, candidate.content[:40])
            return self.db.supersede_memory(existing.id, new_mem, reason=reason)

        elif action == MatchAction.CONTRADICTS and existing:
            logger.info("Inserting memory %s with CONTRADICTS relationship to %s", mem_id, existing.id)
            created = self.db.create_memory(new_mem)
            rel = MemoryRelationship(
                id=str(uuid.uuid4()),
                source_memory_id=created.id,
                target_memory_id=existing.id,
                relationship_type=RelationshipType.CONTRADICTS,
                created_at=now,
            )
            self.db.create_relationship(rel)
            return created

        else:  # INSERT_NEW
            return self.db.create_memory(new_mem)

    async def process_pending_jobs(self, max_jobs: int = 5) -> int:
        """Process up to max_jobs from the durable queue in a non-blocking background task."""
        if self._processing_lock.locked():
            return 0  # Already running in background

        async with self._processing_lock:
            processed_count = 0
            for _ in range(max_jobs):
                job = self.db.claim_next_pending_job()
                if not job:
                    break
                success = await self.process_job(job)
                if success:
                    processed_count += 1
            return processed_count
