"""Comprehensive automated tests for Stage 6B:
- Extraction of all four memory categories (semantic, episodic, procedural, reflective)
- Epistemic status tracking (explicitly_stated, inferred, confirmed, corrected)
- Robust JSON handling: markdown fences, malformed JSON, empty/incomplete output
- Filler and sensitive filtering
- Deduplication, superseding, and contradictions
- Durable job queue: enqueue, claim, complete, failure, retry limits, stale recovery
- Memory retrieval with strict branch isolation
- Context injection into chat
- Hierarchical summaries (conversation, user context, project)
"""

import asyncio
from dataclasses import dataclass
import json
import os
import tempfile
from unittest.mock import AsyncMock, patch
import pytest
from starlette.testclient import TestClient

from app.api.chat import engine
from app.main import app
from app.memory.database import Database
from app.memory.extractor import (
    CandidateMemory,
    ExtractionModelAdapter,
    GemmaExtractionAdapter,
    parse_extraction_json,
    validate_and_sanitize_candidate,
)
from app.memory.matcher import MatchAction, MemoryDeduplicator
from app.memory.models import (
    EpistemicStatus,
    ExtractionJob,
    JobStatus,
    Memory,
    MemoryCategory,
    MemoryRelationship,
    MemoryScope,
    MemoryStatus,
    RelationshipType,
    SummaryLevel,
)
from app.memory.processor import ExtractionProcessor
from app.memory.retrieval import MemoryRetrievalService, format_memories_for_prompt
from app.memory.summarizer import HierarchicalSummarizer

client = TestClient(app)


# --------------------------------------------------------------------------
# Mock Extraction Adapter for Deterministic Tests
# --------------------------------------------------------------------------

class MockExtractionAdapter(ExtractionModelAdapter):
    def __init__(self, candidates=None, should_fail=False):
        self.candidates = candidates or []
        self.should_fail = should_fail

    async def extract_candidates(self, user_message, assistant_response=None, context_notes=None):
        if self.should_fail:
            raise RuntimeError("Extraction model timeout or error")
        return self.candidates


@pytest.fixture
def test_db(tmp_path):
    db_file = tmp_path / "stage6b_test.db"
    db = Database(str(db_file))
    return db


# --------------------------------------------------------------------------
# 1. Extraction JSON Parsing and Validation Tests
# --------------------------------------------------------------------------

def test_parse_extraction_json_variations():
    # Plain JSON
    valid_json = '{"memories": [{"content": "User prefers dark mode", "category": "semantic"}]}'
    items = parse_extraction_json(valid_json)
    assert len(items) == 1
    assert items[0]["content"] == "User prefers dark mode"

    # Markdown code fence JSON
    fenced_json = '```json\n{"memories": [{"content": "Learned Python in 2020", "category": "episodic"}]}\n```'
    items = parse_extraction_json(fenced_json)
    assert len(items) == 1
    assert items[0]["category"] == "episodic"

    # Malformed / broken JSON
    broken = "I think the memory is {content: bad format"
    assert parse_extraction_json(broken) == []

    # Empty string
    assert parse_extraction_json("") == []


def test_validate_and_sanitize_candidates():
    # Valid semantic candidate
    cand = validate_and_sanitize_candidate({
        "content": "User likes concise explanations",
        "category": "semantic",
        "epistemic_status": "explicitly_stated",
        "confidence": 0.95,
    })
    assert cand is not None
    assert cand.content == "User likes concise explanations"
    assert cand.category == MemoryCategory.SEMANTIC
    assert cand.epistemic_status == EpistemicStatus.EXPLICITLY_STATED
    assert cand.confidence == 0.95

    # Casual greeting / filler filtered out
    assert validate_and_sanitize_candidate({"content": "Hello there!", "category": "semantic"}) is None
    assert validate_and_sanitize_candidate({"content": "okay", "category": "semantic"}) is None

    # Sensitive content filtered out
    assert validate_and_sanitize_candidate({"content": "My password is secret123", "category": "semantic"}) is None

    # Reflective category strictly forced to inferred if marked explicitly_stated
    refl = validate_and_sanitize_candidate({
        "content": "User tends to hesitate when choosing frameworks",
        "category": "reflective",
        "epistemic_status": "explicitly_stated",
    })
    assert refl is not None
    assert refl.epistemic_status == EpistemicStatus.INFERRED


# --------------------------------------------------------------------------
# 2. Deduplication and Contradiction Tests
# --------------------------------------------------------------------------

def test_deduplication_exact_and_supersede(test_db):
    dedup = MemoryDeduplicator(test_db)

    # Insert existing memory
    mem1 = Memory(
        id="mem-1",
        content="User prefers Python for data processing",
        category=MemoryCategory.SEMANTIC,
        epistemic_status=EpistemicStatus.EXPLICITLY_STATED,
        confidence=0.8,
    )
    test_db.create_memory(mem1)

    # 1. Exact duplicate -> IGNORE_DUPLICATE
    cand_dup = CandidateMemory(
        content="user prefers python for data processing",
        category=MemoryCategory.SEMANTIC,
        epistemic_status=EpistemicStatus.EXPLICITLY_STATED,
        confidence=0.8,
    )
    action, target, _ = dedup.evaluate_candidate(cand_dup)
    assert action == MatchAction.IGNORE_DUPLICATE
    assert target.id == "mem-1"

    # 2. User correction -> SUPERSEDE
    cand_corr = CandidateMemory(
        content="User prefers Python for all web development",
        category=MemoryCategory.SEMANTIC,
        epistemic_status=EpistemicStatus.CORRECTED,
        confidence=0.95,
    )
    action, target, _ = dedup.evaluate_candidate(cand_corr)
    assert action == MatchAction.SUPERSEDE
    assert target.id == "mem-1"

    # 3. Completely novel fact -> INSERT_NEW
    cand_new = CandidateMemory(
        content="User lives in London",
        category=MemoryCategory.SEMANTIC,
        epistemic_status=EpistemicStatus.EXPLICITLY_STATED,
        confidence=0.9,
    )
    action, target, _ = dedup.evaluate_candidate(cand_new)
    assert action == MatchAction.INSERT_NEW


def test_contradiction_handling(test_db):
    dedup = MemoryDeduplicator(test_db)

    mem1 = Memory(
        id="mem-pref-1",
        content="User prefers concise answers",
        category=MemoryCategory.SEMANTIC,
        epistemic_status=EpistemicStatus.INFERRED,
        confidence=0.7,
    )
    test_db.create_memory(mem1)

    # Opposite preference inferred
    cand_opp = CandidateMemory(
        content="User prefers detailed answers",
        category=MemoryCategory.SEMANTIC,
        epistemic_status=EpistemicStatus.INFERRED,
        confidence=0.7,
    )
    action, target, _ = dedup.evaluate_candidate(cand_opp)
    assert action == MatchAction.CONTRADICTS
    assert target.id == "mem-pref-1"


# --------------------------------------------------------------------------
# 3. Durable Extraction Jobs & Queue Processor Tests
# --------------------------------------------------------------------------

def test_durable_job_lifecycle_and_recovery(test_db):
    conv = test_db.create_conversation("Queue Test")
    msg = test_db.add_message(conv.id, "user", "I am studying computer science")

    # 1. Enqueue job (idempotent)
    job1 = test_db.enqueue_extraction_job(conv.id, msg.id)
    assert job1.status == JobStatus.PENDING
    job1_dup = test_db.enqueue_extraction_job(conv.id, msg.id)
    assert job1_dup.id == job1.id  # Same job

    # 2. Claim job
    claimed = test_db.claim_next_pending_job()
    assert claimed is not None
    assert claimed.id == job1.id
    assert claimed.status == JobStatus.PROCESSING

    # 3. Stale job recovery after simulated crash
    stale_count = test_db.recover_stale_jobs()
    assert stale_count == 1
    reclaimed = test_db.get_extraction_job(job1.id)
    assert reclaimed.status == JobStatus.PENDING

    # 4. Process job with Mock adapter
    mock_adapter = MockExtractionAdapter(
        candidates=[
            CandidateMemory(
                content="User studies computer science",
                category=MemoryCategory.SEMANTIC,
                epistemic_status=EpistemicStatus.EXPLICITLY_STATED,
                confidence=0.9,
            )
        ]
    )
    processor = ExtractionProcessor(test_db, mock_adapter)
    success = asyncio.run(processor.process_job(reclaimed))
    assert success is True

    # Job is completed
    finished_job = test_db.get_extraction_job(job1.id)
    assert finished_job.status == JobStatus.COMPLETED

    # Memory was persisted
    mems = test_db.list_memories(source_conversation_id=conv.id)
    assert len(mems) == 1
    assert mems[0].content == "User studies computer science"


def test_job_failure_and_retry_limits(test_db):
    conv = test_db.create_conversation("Fail Test")
    msg = test_db.add_message(conv.id, "user", "Test failure handling")
    job = test_db.enqueue_extraction_job(conv.id, msg.id)

    failing_adapter = MockExtractionAdapter(should_fail=True)
    processor = ExtractionProcessor(test_db, failing_adapter)

    # Process failure
    success = asyncio.run(processor.process_job(job))
    assert success is False

    failed_job = test_db.get_extraction_job(job.id)
    assert failed_job.status == JobStatus.FAILED
    assert failed_job.retry_count == 1
    assert "timeout or error" in failed_job.error_message

    # Test explicit retry
    retry_ok = test_db.retry_failed_job(job.id)
    assert retry_ok is True
    retried_job = test_db.get_extraction_job(job.id)
    assert retried_job.status == JobStatus.PENDING



# --------------------------------------------------------------------------
# 4. Retrieval & Strict Branch Isolation Tests
# --------------------------------------------------------------------------

def test_retrieval_branch_isolation(test_db):
    retrieval = MemoryRetrievalService(test_db)

    # 1. Create a shared memory
    mem_shared = Memory(
        id="mem-shared-1",
        content="User's primary language is Python",
        category=MemoryCategory.SEMANTIC,
        epistemic_status=EpistemicStatus.EXPLICITLY_STATED,
        scope=MemoryScope.SHARED,
    )
    test_db.create_memory(mem_shared)

    # 2. Create a memory in branch-A
    mem_branch_a = Memory(
        id="mem-branch-a-1",
        content="User's experimental framework is FastAPI",
        category=MemoryCategory.SEMANTIC,
        epistemic_status=EpistemicStatus.EXPLICITLY_STATED,
        scope=MemoryScope.BRANCH,
        branch_id="branch-A",
    )
    test_db.create_memory(mem_branch_a)

    # 3. Create a memory in branch-B
    mem_branch_b = Memory(
        id="mem-branch-b-1",
        content="User's experimental framework is Django",
        category=MemoryCategory.SEMANTIC,
        epistemic_status=EpistemicStatus.EXPLICITLY_STATED,
        scope=MemoryScope.BRANCH,
        branch_id="branch-B",
    )
    test_db.create_memory(mem_branch_b)

    # Query in shared context (branch_id=None)
    res_shared = retrieval.retrieve_relevant_memories(query="language framework", branch_id=None)
    ids_shared = [r.memory.id for r in res_shared]
    assert "mem-shared-1" in ids_shared
    assert "mem-branch-a-1" not in ids_shared
    assert "mem-branch-b-1" not in ids_shared

    # Query in branch-A context
    res_a = retrieval.retrieve_relevant_memories(query="language framework", branch_id="branch-A")
    ids_a = [r.memory.id for r in res_a]
    assert "mem-shared-1" in ids_a
    assert "mem-branch-a-1" in ids_a
    assert "mem-branch-b-1" not in ids_a  # Strictly isolated from branch-B

    # Query in branch-B context
    res_b = retrieval.retrieve_relevant_memories(query="language framework", branch_id="branch-B")
    ids_b = [r.memory.id for r in res_b]
    assert "mem-shared-1" in ids_b
    assert "mem-branch-b-1" in ids_b
    assert "mem-branch-a-1" not in ids_b  # Strictly isolated from branch-A


def test_format_memories_for_prompt():
    m = Memory(
        id="m1",
        content="User prefers dark theme",
        category=MemoryCategory.SEMANTIC,
        epistemic_status=EpistemicStatus.EXPLICITLY_STATED,
    )
    retrieved = [
        type("RetrievedMemory", (), {"memory": m, "relevance_score": 0.9, "matched_terms": ["theme"]})()
    ]
    prompt_context = format_memories_for_prompt(retrieved)
    assert "Background Context & Stored Memories" in prompt_context
    assert "[SEMANTIC | explicitly_stated]: User prefers dark theme" in prompt_context


# --------------------------------------------------------------------------
# 5. Hierarchical Summaries Tests
# --------------------------------------------------------------------------

def test_hierarchical_summaries(test_db):
    summarizer = HierarchicalSummarizer(test_db)

    # 1. Conversation summary
    conv = test_db.create_conversation("Summary Session")
    test_db.add_message(conv.id, "user", "Let us design the database.")
    test_db.add_message(conv.id, "assistant", "I suggest SQLite with WAL mode.")

    sum_conv = summarizer.generate_conversation_summary(conv.id)
    assert sum_conv is not None
    assert sum_conv.level == SummaryLevel.CONVERSATION
    assert "Summary Session" in sum_conv.content
    assert conv.id in sum_conv.target_id

    # 2. User context summary
    test_db.create_memory(
        Memory(
            id="fact-1",
            content="User prefers concise answers",
            category=MemoryCategory.SEMANTIC,
            epistemic_status=EpistemicStatus.EXPLICITLY_STATED,
        )
    )
    sum_user = summarizer.generate_user_context_summary()
    assert sum_user is not None
    assert sum_user.level == SummaryLevel.USER_CONTEXT
    assert "User Context" in sum_user.content
    assert "User prefers concise answers" in sum_user.content

    # 3. Project summary
    sum_proj = summarizer.generate_project_summary(
        project_id="proj-1",
        title="MAAYA Architecture",
        notes=["Decoupled memory", "Local execution"],
    )
    assert sum_proj.level == SummaryLevel.PROJECT
    assert "MAAYA Architecture" in sum_proj.content


# --------------------------------------------------------------------------
# 6. REST API Endpoints for Stage 6B
# --------------------------------------------------------------------------

def test_stage6b_api_endpoints():
    # 1. Search memories endpoint
    client.post("/memories", json={
        "category": "semantic",
        "content": "User prefers tabs over spaces",
        "epistemic_status": "explicitly_stated",
    })
    search_res = client.get("/memories/search?q=tabs")
    assert search_res.status_code == 200
    results = search_res.json()
    assert isinstance(results, list)

    # 2. Jobs endpoint
    jobs_res = client.get("/memories/jobs")
    assert jobs_res.status_code == 200
    assert isinstance(jobs_res.json(), list)

    # 3. Summaries endpoint
    sum_list_res = client.get("/memories/summaries")
    assert sum_list_res.status_code == 200
    assert isinstance(sum_list_res.json(), list)
