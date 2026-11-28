"""Automated tests for Stage 6A: Model-Independent Memory Foundation."""

from pathlib import Path
import sqlite3
import pytest

from app.memory.database import Database
from app.memory.models import (
    EpistemicStatus,
    Memory,
    MemoryCategory,
    MemoryRelationship,
    MemoryScope,
    MemoryStatus,
    RelationshipType,
    utc_now_iso,
)


def test_clean_database_initialization_includes_memory_tables(tmp_path):
    """Verify fresh database initializes conversations, messages, schema_version, and memory tables."""
    db_file = tmp_path / "fresh_memory.db"
    db = Database(str(db_file))

    with db.get_connection() as conn:
        tables = [
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
        ]
        assert "conversations" in tables
        assert "messages" in tables
        assert "memories" in tables
        assert "memory_relationships" in tables
        assert "schema_version" in tables

        # Schema version should be at least 2 (Stage 6A/6B)
        v_row = conn.execute("SELECT MAX(version) as v FROM schema_version;").fetchone()
        assert v_row["v"] >= 2


def test_migration_from_v1_phase5_database(tmp_path):
    """Verify that an existing Phase 5 database (schema v1) cleanly migrates to v2 without data loss."""
    db_file = tmp_path / "v1_existing.db"

    # 1. Simulate an existing v1 database with conversations and messages
    conn = sqlite3.connect(str(db_file))
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute(
        """
        CREATE TABLE schema_version (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
        """
    )
    conn.execute("INSERT INTO schema_version VALUES (1, '2026-11-21T00:00:00Z');")
    conn.execute(
        """
        CREATE TABLE conversations (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE messages (
            id TEXT PRIMARY KEY,
            conversation_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'completed',
            FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
        );
        """
    )
    conn.execute(
        "INSERT INTO conversations VALUES ('conv-1', 'Existing Conversation', '2026-11-21T00:00:00Z', '2026-11-21T00:00:00Z');"
    )
    conn.execute(
        "INSERT INTO messages VALUES ('msg-1', 'conv-1', 'user', 'Hello Phase 5', '2026-11-21T00:00:00Z', 'completed');"
    )
    conn.commit()
    conn.close()

    # 2. Open via Database class, which must trigger migration
    db = Database(str(db_file))

    # Verify existing data preserved
    conv = db.get_conversation("conv-1")
    assert conv is not None
    assert conv.title == "Existing Conversation"
    messages = db.get_messages("conv-1")
    assert len(messages) == 1
    assert messages[0].content == "Hello Phase 5"

    # Verify memory tables now exist
    with db.get_connection() as c:
        v_row = c.execute("SELECT MAX(version) as v FROM schema_version;").fetchone()
        assert v_row["v"] >= 2
        tables = [row["name"] for row in c.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()]
        assert "memories" in tables
        assert "memory_relationships" in tables


def test_crud_operations_all_four_memory_categories(tmp_path):
    """Verify CRUD lifecycle for Semantic, Episodic, Procedural, and Reflective memories."""
    db = Database(str(tmp_path / "memory_crud.db"))

    # 1. Semantic Memory
    semantic_mem = Memory(
        id="mem-sem-1",
        content="User prefers dark theme interfaces and concise explanations.",
        category=MemoryCategory.SEMANTIC,
        epistemic_status=EpistemicStatus.CONFIRMED,
        confidence=0.95,
    )
    db.create_memory(semantic_mem)

    # 2. Episodic Memory
    episodic_mem = Memory(
        id="mem-epi-1",
        content="User successfully deployed MAAYA to Realme 3 Pro with Gemma 3 1B.",
        category=MemoryCategory.EPISODIC,
        epistemic_status=EpistemicStatus.EXPLICITLY_STATED,
        confidence=1.0,
        event_timestamp="2026-11-18T20:00:00Z",
    )
    db.create_memory(episodic_mem)

    # 3. Procedural Memory
    procedural_mem = Memory(
        id="mem-proc-1",
        content="To run llama-cli on Termux without redrawing issues, pass -st and --simple-io.",
        category=MemoryCategory.PROCEDURAL,
        epistemic_status=EpistemicStatus.CONFIRMED,
        confidence=0.99,
    )
    db.create_memory(procedural_mem)

    # 4. Reflective Memory (hypothesis / pattern)
    reflective_mem = Memory(
        id="mem-ref-1",
        content="User values deep, thoughtful collaboration over generic assistant cheerfulness.",
        category=MemoryCategory.REFLECTIVE,
        epistemic_status=EpistemicStatus.INFERRED,
        confidence=0.8,
    )
    db.create_memory(reflective_mem)

    # Verify retrieval
    m_sem = db.get_memory("mem-sem-1")
    assert m_sem is not None
    assert m_sem.category == MemoryCategory.SEMANTIC
    assert m_sem.confidence == 0.95

    m_epi = db.get_memory("mem-epi-1")
    assert m_epi is not None
    assert m_epi.category == MemoryCategory.EPISODIC
    assert m_epi.event_timestamp == "2026-11-18T20:00:00Z"

    m_proc = db.get_memory("mem-proc-1")
    assert m_proc is not None
    assert m_proc.category == MemoryCategory.PROCEDURAL

    m_ref = db.get_memory("mem-ref-1")
    assert m_ref is not None
    assert m_ref.category == MemoryCategory.REFLECTIVE
    assert m_ref.epistemic_status == EpistemicStatus.INFERRED

    # List by category
    ref_list = db.list_memories(category=MemoryCategory.REFLECTIVE)
    assert len(ref_list) == 1
    assert ref_list[0].id == "mem-ref-1"


def test_confidence_validation():
    """Verify confidence values are strictly validated between 0.0 and 1.0."""
    # Valid bounds
    m1 = Memory(id="c1", content="t", category=MemoryCategory.SEMANTIC, epistemic_status=EpistemicStatus.INFERRED, confidence=0.0)
    assert m1.confidence == 0.0
    m2 = Memory(id="c2", content="t", category=MemoryCategory.SEMANTIC, epistemic_status=EpistemicStatus.INFERRED, confidence=1.0)
    assert m2.confidence == 1.0

    # None allowed
    m3 = Memory(id="c3", content="t", category=MemoryCategory.SEMANTIC, epistemic_status=EpistemicStatus.INFERRED, confidence=None)
    assert m3.confidence is None

    # Invalid values
    with pytest.raises(ValueError):
        Memory(id="err1", content="t", category=MemoryCategory.SEMANTIC, epistemic_status=EpistemicStatus.INFERRED, confidence=-0.1)

    with pytest.raises(ValueError):
        Memory(id="err2", content="t", category=MemoryCategory.SEMANTIC, epistemic_status=EpistemicStatus.INFERRED, confidence=1.05)


def test_provenance_source_references(tmp_path):
    """Verify memory links to source conversation and message IDs."""
    db = Database(str(tmp_path / "test.db"))
    conv = db.create_conversation("Origin Conv")
    msg = db.add_message(conv.id, "user", "I live in Bengaluru.")

    mem = Memory(
        id="mem-origin-1",
        content="User lives in Bengaluru.",
        category=MemoryCategory.SEMANTIC,
        epistemic_status=EpistemicStatus.EXPLICITLY_STATED,
        source_conversation_id=conv.id,
        source_message_id=msg.id,
        source_description="Turn 1 in Origin Conv",
    )
    db.create_memory(mem)

    fetched = db.get_memory("mem-origin-1")
    assert fetched.source_conversation_id == conv.id
    assert fetched.source_message_id == msg.id

    # Filter by source conversation
    by_conv = db.list_memories(source_conversation_id=conv.id)
    assert len(by_conv) == 1
    assert by_conv[0].id == "mem-origin-1"


def test_memory_superseding_lifecycle(tmp_path):
    """Verify superseding an older memory archives the old one and records correction notes."""
    db = Database(str(tmp_path / "supersede.db"))

    # Initial memory
    old_mem = Memory(
        id="mem-v1",
        content="User works with Java and Spring.",
        category=MemoryCategory.SEMANTIC,
        epistemic_status=EpistemicStatus.CONFIRMED,
    )
    db.create_memory(old_mem)

    # Replacement memory
    new_mem = Memory(
        id="mem-v2",
        content="User transitioned to Python and Rust development.",
        category=MemoryCategory.SEMANTIC,
        epistemic_status=EpistemicStatus.CORRECTED,
    )
    superseded = db.supersede_memory(
        old_memory_id="mem-v1",
        new_memory=new_mem,
        reason="Career transition",
    )
    assert superseded is not None
    assert superseded.id == "mem-v2"

    # Verify old memory updated
    old_fetched = db.get_memory("mem-v1")
    assert old_fetched.status == MemoryStatus.SUPERSEDED
    assert old_fetched.superseded_by == "mem-v2"
    assert "Career transition" in old_fetched.correction_notes

    # Verify relationship exists
    rels = db.list_relationships(memory_id="mem-v2")
    assert len(rels) == 1
    assert rels[0].relationship_type == RelationshipType.SUPERSEDES
    assert rels[0].source_memory_id == "mem-v2"
    assert rels[0].target_memory_id == "mem-v1"


def test_shared_vs_branch_isolation(tmp_path):
    """Verify branch-scoped memories do not mix with shared global memories."""
    db = Database(str(tmp_path / "branch_mem.db"))

    shared = Memory(
        id="mem-shared",
        content="Global identity preference",
        category=MemoryCategory.SEMANTIC,
        epistemic_status=EpistemicStatus.CONFIRMED,
        scope=MemoryScope.SHARED,
    )
    branch_mem = Memory(
        id="mem-branch",
        content="Experimenting with alternate persona in fork",
        category=MemoryCategory.REFLECTIVE,
        epistemic_status=EpistemicStatus.INFERRED,
        scope=MemoryScope.BRANCH,
        branch_id="branch-exp-1",
    )

    db.create_memory(shared)
    db.create_memory(branch_mem)

    shared_list = db.list_memories(scope=MemoryScope.SHARED)
    assert len(shared_list) == 1
    assert shared_list[0].id == "mem-shared"

    branch_list = db.list_memories(scope=MemoryScope.BRANCH, branch_id="branch-exp-1")
    assert len(branch_list) == 1
    assert branch_list[0].id == "mem-branch"


def test_memory_relationship_constraints(tmp_path):
    """Verify memory relationships prevent self-reference and duplicates."""
    db = Database(str(tmp_path / "rel_test.db"))

    m1 = Memory(id="m1", content="Fact 1", category=MemoryCategory.SEMANTIC, epistemic_status=EpistemicStatus.CONFIRMED)
    m2 = Memory(id="m2", content="Fact 2", category=MemoryCategory.SEMANTIC, epistemic_status=EpistemicStatus.CONFIRMED)
    db.create_memory(m1)
    db.create_memory(m2)

    # Valid relationship
    rel = MemoryRelationship(
        id="rel-1",
        source_memory_id="m1",
        target_memory_id="m2",
        relationship_type=RelationshipType.RELATES_TO,
    )
    db.create_relationship(rel)

    # Self-reference forbidden by model validation
    with pytest.raises(ValueError):
        MemoryRelationship(
            id="rel-self",
            source_memory_id="m1",
            target_memory_id="m1",
            relationship_type=RelationshipType.SUPPORTS,
        )

    # Duplicate relationship forbidden by UNIQUE constraint
    dup_rel = MemoryRelationship(
        id="rel-dup",
        source_memory_id="m1",
        target_memory_id="m2",
        relationship_type=RelationshipType.RELATES_TO,
    )
    with pytest.raises(Exception):
        db.create_relationship(dup_rel)


def test_soft_and_hard_delete(tmp_path):
    """Verify soft delete marks status as deleted while hard delete removes row."""
    db = Database(str(tmp_path / "del_test.db"))
    m1 = Memory(id="del-1", content="Delete me", category=MemoryCategory.EPISODIC, epistemic_status=EpistemicStatus.INFERRED)
    db.create_memory(m1)

    # Soft delete (default)
    db.delete_memory("del-1", hard_delete=False)
    soft = db.get_memory("del-1")
    assert soft is not None
    assert soft.status == MemoryStatus.DELETED

    # Hard delete
    db.delete_memory("del-1", hard_delete=True)
    assert db.get_memory("del-1") is None
