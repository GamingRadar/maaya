"""SQLite Database repository for persistent conversations, messages, and memories.

Provides safe connection management, schema initialization and migrations, and
transactional operations.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional
import uuid

from app.identity.models import (
    PersonalityChangeRecord,
    PersonalityProfile,
)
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
    Summary,
    SummaryLevel,
    utc_now_iso,
)


@dataclass
class Conversation:
    id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int = 0


@dataclass
class Message:
    id: str
    conversation_id: str
    role: str
    content: str
    created_at: str
    status: str = "completed"  # pending, completed, failed


class Database:
    """Encapsulates SQLite access for conversations, messages, and model-independent memories."""

    def __init__(self, db_path: str):
        self.db_path = Path(db_path)
        self._ensure_dir()
        self.init_db()

    def _ensure_dir(self) -> None:
        """Create parent directory if it does not exist."""
        if not self.db_path.parent.exists():
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def get_connection(self) -> sqlite3.Connection:
        """Create a new SQLite connection with foreign keys and WAL mode enabled."""
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    def init_db(self) -> None:
        """Initialize database tables, apply migrations, and build indexes."""
        with self.get_connection() as conn:
            # 1. Base tables
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_version (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL
                );
                """
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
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

            # Indexes for fast retrieval and chronological sorting
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_conversations_updated ON conversations(updated_at DESC);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id, created_at ASC);"
            )

            # Record initial schema version 1 if not present
            cursor = conn.execute("SELECT version FROM schema_version WHERE version = 1;")
            if not cursor.fetchone():
                conn.execute(
                    "INSERT INTO schema_version (version, applied_at) VALUES (1, ?);",
                    (utc_now_iso(),),
                )

            # 2. Check and apply Migration to Version 2: Memory Tables
            cursor = conn.execute("SELECT MAX(version) as max_v FROM schema_version;")
            row = cursor.fetchone()
            current_version = row["max_v"] if row and row["max_v"] is not None else 1

            if current_version < 2:
                self._migrate_to_v2(conn)

            # 3. Check and apply Migration to Version 3: Extraction Jobs & Summaries
            cursor = conn.execute("SELECT MAX(version) as max_v FROM schema_version;")
            row = cursor.fetchone()
            current_version = row["max_v"] if row and row["max_v"] is not None else 2

            if current_version < 3:
                self._migrate_to_v3(conn)

            # 4. Check and apply Migration to Version 4: Personality & Change History
            cursor = conn.execute("SELECT MAX(version) as max_v FROM schema_version;")
            row = cursor.fetchone()
            current_version = row["max_v"] if row and row["max_v"] is not None else 3

            if current_version < 4:
                self._migrate_to_v4(conn)

    def _migrate_to_v2(self, conn: sqlite3.Connection) -> None:
        """Apply schema version 2: Memories and Memory Relationships."""
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                category TEXT NOT NULL,
                epistemic_status TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                scope TEXT NOT NULL DEFAULT 'shared',
                branch_id TEXT,
                confidence REAL,
                source_conversation_id TEXT,
                source_message_id TEXT,
                source_description TEXT,
                event_timestamp TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                superseded_by TEXT,
                correction_notes TEXT,
                timezone_offset TEXT,
                FOREIGN KEY (source_conversation_id) REFERENCES conversations(id) ON DELETE SET NULL,
                FOREIGN KEY (source_message_id) REFERENCES messages(id) ON DELETE SET NULL,
                FOREIGN KEY (superseded_by) REFERENCES memories(id) ON DELETE SET NULL
            );
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_relationships (
                id TEXT PRIMARY KEY,
                source_memory_id TEXT NOT NULL,
                target_memory_id TEXT NOT NULL,
                relationship_type TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (source_memory_id) REFERENCES memories(id) ON DELETE CASCADE,
                FOREIGN KEY (target_memory_id) REFERENCES memories(id) ON DELETE CASCADE,
                UNIQUE (source_memory_id, target_memory_id, relationship_type)
            );
            """
        )

        # Indexes for efficient memory retrieval and relationship lookups
        conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_category ON memories(category);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_status ON memories(status);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_scope ON memories(scope, branch_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_source_conv ON memories(source_conversation_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_source_msg ON memories(source_message_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_created ON memories(created_at DESC);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_rel_source ON memory_relationships(source_memory_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_rel_target ON memory_relationships(target_memory_id);")

        conn.execute(
            "INSERT INTO schema_version (version, applied_at) VALUES (2, ?);",
            (utc_now_iso(),),
        )

    def _migrate_to_v3(self, conn: sqlite3.Connection) -> None:
        """Apply schema version 3: Extraction Jobs and Summaries."""
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS extraction_jobs (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                message_id TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                retry_count INTEGER NOT NULL DEFAULT 0,
                max_retries INTEGER NOT NULL DEFAULT 3,
                error_message TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                completed_at TEXT,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE,
                FOREIGN KEY (message_id) REFERENCES messages(id) ON DELETE CASCADE,
                UNIQUE (conversation_id, message_id)
            );
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS summaries (
                id TEXT PRIMARY KEY,
                level TEXT NOT NULL,
                target_id TEXT NOT NULL,
                content TEXT NOT NULL,
                source_references TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE (level, target_id)
            );
            """
        )

        conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_status ON extraction_jobs(status);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_conv ON extraction_jobs(conversation_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_summaries_level ON summaries(level, target_id);")

        conn.execute(
            "INSERT INTO schema_version (version, applied_at) VALUES (3, ?);",
            (utc_now_iso(),),
        )

    def _migrate_to_v4(self, conn: sqlite3.Connection) -> None:
        """Apply schema version 4: Personality Profile and Personality Change History."""
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS personality_profile (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                warmth REAL NOT NULL,
                humour REAL NOT NULL,
                playfulness REAL NOT NULL,
                directness REAL NOT NULL,
                formality REAL NOT NULL,
                conversational_energy REAL NOT NULL,
                emotional_expressiveness REAL NOT NULL,
                intellectual_curiosity REAL NOT NULL,
                initiative REAL NOT NULL,
                familiarity REAL NOT NULL,
                version INTEGER NOT NULL DEFAULT 1,
                updated_at TEXT NOT NULL
            );
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS personality_change_history (
                id TEXT PRIMARY KEY,
                trait_name TEXT NOT NULL,
                previous_value REAL NOT NULL,
                new_value REAL NOT NULL,
                reason TEXT NOT NULL,
                is_explicit_request INTEGER NOT NULL DEFAULT 0,
                source_conversation_id TEXT,
                applied_at TEXT NOT NULL,
                reverted_at TEXT,
                FOREIGN KEY (source_conversation_id) REFERENCES conversations(id) ON DELETE SET NULL
            );
            """
        )

        conn.execute("CREATE INDEX IF NOT EXISTS idx_pers_history_applied ON personality_change_history(applied_at DESC);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_pers_history_trait ON personality_change_history(trait_name);")

        # Initialize default personality profile row if not present
        defaults = PersonalityProfile()
        conn.execute(
            """
            INSERT OR IGNORE INTO personality_profile (
                id, warmth, humour, playfulness, directness, formality,
                conversational_energy, emotional_expressiveness, intellectual_curiosity,
                initiative, familiarity, version, updated_at
            ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?);
            """,
            (
                defaults.warmth,
                defaults.humour,
                defaults.playfulness,
                defaults.directness,
                defaults.formality,
                defaults.conversational_energy,
                defaults.emotional_expressiveness,
                defaults.intellectual_curiosity,
                defaults.initiative,
                defaults.familiarity,
                utc_now_iso(),
            ),
        )

        conn.execute(
            "INSERT INTO schema_version (version, applied_at) VALUES (4, ?);",
            (utc_now_iso(),),
        )



    # --------------------------------------------------------------------------
    # Conversation & Message Operations
    # --------------------------------------------------------------------------

    def create_conversation(self, title: str = "New Conversation", conv_id: Optional[str] = None) -> Conversation:
        """Create a new conversation record."""
        conv_id = conv_id or str(uuid.uuid4())
        now = utc_now_iso()
        with self.get_connection() as conn:
            conn.execute(
                "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?);",
                (conv_id, title, now, now),
            )
        return Conversation(id=conv_id, title=title, created_at=now, updated_at=now, message_count=0)

    def get_conversation(self, conv_id: str) -> Optional[Conversation]:
        """Fetch conversation by ID including total message count."""
        with self.get_connection() as conn:
            row = conn.execute(
                """
                SELECT c.id, c.title, c.created_at, c.updated_at, COUNT(m.id) as message_count
                FROM conversations c
                LEFT JOIN messages m ON c.id = m.conversation_id
                WHERE c.id = ?
                GROUP BY c.id;
                """,
                (conv_id,),
            ).fetchone()
            if row:
                return Conversation(
                    id=row["id"],
                    title=row["title"],
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                    message_count=row["message_count"],
                )
            return None

    def list_conversations(self, limit: int = 50) -> List[Conversation]:
        """List conversations ordered by most recently updated."""
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT c.id, c.title, c.created_at, c.updated_at, COUNT(m.id) as message_count
                FROM conversations c
                LEFT JOIN messages m ON c.id = m.conversation_id
                GROUP BY c.id
                ORDER BY c.updated_at DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()
            return [
                Conversation(
                    id=row["id"],
                    title=row["title"],
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                    message_count=row["message_count"],
                )
                for row in rows
            ]

    def update_conversation_title(self, conv_id: str, title: str) -> bool:
        """Update a conversation title."""
        now = utc_now_iso()
        with self.get_connection() as conn:
            cursor = conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?;",
                (title, now, conv_id),
            )
            return cursor.rowcount > 0

    def touch_conversation(self, conv_id: str) -> bool:
        """Update conversation's updated_at timestamp."""
        now = utc_now_iso()
        with self.get_connection() as conn:
            cursor = conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?;",
                (now, conv_id),
            )
            return cursor.rowcount > 0

    def delete_conversation(self, conv_id: str) -> bool:
        """Delete a conversation and all its associated messages."""
        with self.get_connection() as conn:
            cursor = conn.execute("DELETE FROM conversations WHERE id = ?;", (conv_id,))
            return cursor.rowcount > 0

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        status: str = "completed",
        msg_id: Optional[str] = None,
    ) -> Message:
        """Add a message to a conversation and update conversation updated_at."""
        msg_id = msg_id or str(uuid.uuid4())
        now = utc_now_iso()
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO messages (id, conversation_id, role, content, created_at, status)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (msg_id, conversation_id, role, content, now, status),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?;",
                (now, conversation_id),
            )
        return Message(
            id=msg_id,
            conversation_id=conversation_id,
            role=role,
            content=content,
            created_at=now,
            status=status,
        )

    def update_message_status(self, msg_id: str, status: str) -> bool:
        """Update message status (e.g. pending -> completed or failed)."""
        with self.get_connection() as conn:
            cursor = conn.execute(
                "UPDATE messages SET status = ? WHERE id = ?;",
                (status, msg_id),
            )
            return cursor.rowcount > 0

    def get_messages(self, conversation_id: str) -> List[Message]:
        """Fetch all messages for a conversation in chronological order."""
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, conversation_id, role, content, created_at, status
                FROM messages
                WHERE conversation_id = ?
                ORDER BY created_at ASC;
                """,
                (conversation_id,),
            ).fetchall()
            return [
                Message(
                    id=row["id"],
                    conversation_id=row["conversation_id"],
                    role=row["role"],
                    content=row["content"],
                    created_at=row["created_at"],
                    status=row["status"],
                )
                for row in rows
            ]

    # --------------------------------------------------------------------------
    # Model-Independent Memory Operations (Stage 6A)
    # --------------------------------------------------------------------------

    def create_memory(self, memory: Memory) -> Memory:
        """Insert a new memory record."""
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO memories (
                    id, content, category, epistemic_status, status, scope,
                    branch_id, confidence, source_conversation_id, source_message_id,
                    source_description, event_timestamp, created_at, updated_at,
                    superseded_by, correction_notes, timezone_offset
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    memory.id,
                    memory.content,
                    memory.category.value,
                    memory.epistemic_status.value,
                    memory.status.value,
                    memory.scope.value,
                    memory.branch_id,
                    memory.confidence,
                    memory.source_conversation_id,
                    memory.source_message_id,
                    memory.source_description,
                    memory.event_timestamp,
                    memory.created_at,
                    memory.updated_at,
                    memory.superseded_by,
                    memory.correction_notes,
                    memory.timezone_offset,
                ),
            )
        return memory

    def get_memory(self, memory_id: str) -> Optional[Memory]:
        """Retrieve a single memory by ID."""
        with self.get_connection() as conn:
            row = conn.execute("SELECT * FROM memories WHERE id = ?;", (memory_id,)).fetchone()
            if not row:
                return None
            return self._row_to_memory(row)

    def list_memories(
        self,
        category: Optional[MemoryCategory] = None,
        status: Optional[MemoryStatus] = None,
        scope: Optional[MemoryScope] = None,
        branch_id: Optional[str] = None,
        source_conversation_id: Optional[str] = None,
        source_message_id: Optional[str] = None,
        limit: int = 100,
    ) -> List[Memory]:
        """List memories filtered by category, status, scope, branch, or provenance."""
        query = "SELECT * FROM memories WHERE 1=1"
        params: List[Any] = []

        if category is not None:
            query += " AND category = ?"
            params.append(category.value if isinstance(category, MemoryCategory) else category)
        if status is not None:
            query += " AND status = ?"
            params.append(status.value if isinstance(status, MemoryStatus) else status)
        if scope is not None:
            query += " AND scope = ?"
            params.append(scope.value if isinstance(scope, MemoryScope) else scope)
        if branch_id is not None:
            query += " AND branch_id = ?"
            params.append(branch_id)
        if source_conversation_id is not None:
            query += " AND source_conversation_id = ?"
            params.append(source_conversation_id)
        if source_message_id is not None:
            query += " AND source_message_id = ?"
            params.append(source_message_id)

        query += " ORDER BY created_at DESC LIMIT ?;"
        params.append(limit)

        with self.get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [self._row_to_memory(r) for r in rows]

    def update_memory(
        self,
        memory_id: str,
        content: Optional[str] = None,
        epistemic_status: Optional[EpistemicStatus] = None,
        status: Optional[MemoryStatus] = None,
        confidence: Optional[float] = None,
        correction_notes: Optional[str] = None,
        scope: Optional[MemoryScope] = None,
        branch_id: Optional[str] = None,
    ) -> Optional[Memory]:
        """Update or correct memory fields while preserving updated_at timestamp."""
        existing = self.get_memory(memory_id)
        if not existing:
            return None

        # Build dynamic update
        updates: List[str] = []
        params: List[Any] = []

        if content is not None:
            updates.append("content = ?")
            params.append(content)
        if epistemic_status is not None:
            val = epistemic_status.value if isinstance(epistemic_status, EpistemicStatus) else epistemic_status
            updates.append("epistemic_status = ?")
            params.append(val)
        if status is not None:
            val = status.value if isinstance(status, MemoryStatus) else status
            updates.append("status = ?")
            params.append(val)
        if confidence is not None:
            if not (0.0 <= float(confidence) <= 1.0):
                raise ValueError("Confidence must be between 0.0 and 1.0")
            updates.append("confidence = ?")
            params.append(float(confidence))
        if correction_notes is not None:
            updates.append("correction_notes = ?")
            params.append(correction_notes)
        if scope is not None:
            val = scope.value if isinstance(scope, MemoryScope) else scope
            updates.append("scope = ?")
            params.append(val)
        if branch_id is not None:
            updates.append("branch_id = ?")
            params.append(branch_id)

        now = utc_now_iso()
        updates.append("updated_at = ?")
        params.append(now)

        params.append(memory_id)

        with self.get_connection() as conn:
            conn.execute(f"UPDATE memories SET {', '.join(updates)} WHERE id = ?;", params)

        return self.get_memory(memory_id)

    def supersede_memory(
        self,
        old_memory_id: str,
        new_memory: Memory,
        reason: Optional[str] = None,
    ) -> Optional[Memory]:
        """Supersede an older memory with a newer one in a single atomic transaction.

        Marks old memory as superseded, links superseded_by, records correction notes,
        and creates an explicit SUPERSEDES relationship.
        """
        now = utc_now_iso()
        with self.get_connection() as conn:
            # Check old memory exists
            old_row = conn.execute("SELECT id FROM memories WHERE id = ?;", (old_memory_id,)).fetchone()
            if not old_row:
                return None

            # 1. Insert new memory
            conn.execute(
                """
                INSERT INTO memories (
                    id, content, category, epistemic_status, status, scope,
                    branch_id, confidence, source_conversation_id, source_message_id,
                    source_description, event_timestamp, created_at, updated_at,
                    superseded_by, correction_notes, timezone_offset
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    new_memory.id,
                    new_memory.content,
                    new_memory.category.value,
                    new_memory.epistemic_status.value,
                    new_memory.status.value,
                    new_memory.scope.value,
                    new_memory.branch_id,
                    new_memory.confidence,
                    new_memory.source_conversation_id,
                    new_memory.source_message_id,
                    new_memory.source_description,
                    new_memory.event_timestamp,
                    new_memory.created_at,
                    new_memory.updated_at,
                    new_memory.superseded_by,
                    new_memory.correction_notes,
                    new_memory.timezone_offset,
                ),
            )

            # 2. Update old memory
            notes = f"Superseded by {new_memory.id}" + (f": {reason}" if reason else "")
            conn.execute(
                """
                UPDATE memories
                SET status = 'superseded', superseded_by = ?, correction_notes = ?, updated_at = ?
                WHERE id = ?;
                """,
                (new_memory.id, notes, now, old_memory_id),
            )

            # 3. Insert SUPERSEDES relationship
            rel_id = str(uuid.uuid4())
            conn.execute(
                """
                INSERT INTO memory_relationships (id, source_memory_id, target_memory_id, relationship_type, created_at)
                VALUES (?, ?, ?, ?, ?);
                """,
                (rel_id, new_memory.id, old_memory_id, RelationshipType.SUPERSEDES.value, now),
            )

        return new_memory

    def archive_memory(self, memory_id: str) -> bool:
        """Archive a memory (retained for history, marked as archived, not deleted)."""
        now = utc_now_iso()
        with self.get_connection() as conn:
            cursor = conn.execute(
                "UPDATE memories SET status = 'archived', updated_at = ? WHERE id = ?;",
                (now, memory_id),
            )
            return cursor.rowcount > 0

    def delete_memory(self, memory_id: str, hard_delete: bool = False) -> bool:
        """Delete a memory.

        If hard_delete=False (default), marks status='deleted' preserving record for tombstone/audit.
        If hard_delete=True, completely removes record and cascades related memory_relationships.
        """
        with self.get_connection() as conn:
            if hard_delete:
                cursor = conn.execute("DELETE FROM memories WHERE id = ?;", (memory_id,))
                return cursor.rowcount > 0
            else:
                now = utc_now_iso()
                cursor = conn.execute(
                    "UPDATE memories SET status = 'deleted', updated_at = ? WHERE id = ?;",
                    (now, memory_id),
                )
                return cursor.rowcount > 0

    # --------------------------------------------------------------------------
    # Memory Relationship Operations
    # --------------------------------------------------------------------------

    def create_relationship(self, relationship: MemoryRelationship) -> MemoryRelationship:
        """Create a relationship link between two memories."""
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO memory_relationships (id, source_memory_id, target_memory_id, relationship_type, created_at)
                VALUES (?, ?, ?, ?, ?);
                """,
                (
                    relationship.id,
                    relationship.source_memory_id,
                    relationship.target_memory_id,
                    relationship.relationship_type.value,
                    relationship.created_at,
                ),
            )
        return relationship

    def list_relationships(
        self,
        memory_id: Optional[str] = None,
        relationship_type: Optional[RelationshipType] = None,
    ) -> List[MemoryRelationship]:
        """List relationships for a specific memory (source or target) or filtered by type."""
        query = "SELECT * FROM memory_relationships WHERE 1=1"
        params: List[Any] = []

        if memory_id is not None:
            query += " AND (source_memory_id = ? OR target_memory_id = ?)"
            params.extend([memory_id, memory_id])
        if relationship_type is not None:
            val = relationship_type.value if isinstance(relationship_type, RelationshipType) else relationship_type
            query += " AND relationship_type = ?"
            params.append(val)

        query += " ORDER BY created_at ASC;"

        with self.get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [
                MemoryRelationship(
                    id=r["id"],
                    source_memory_id=r["source_memory_id"],
                    target_memory_id=r["target_memory_id"],
                    relationship_type=RelationshipType(r["relationship_type"]),
                    created_at=r["created_at"],
                )
                for r in rows
            ]

    def delete_relationship(self, relationship_id: str) -> bool:
        """Delete a relationship by ID."""
        with self.get_connection() as conn:
            cursor = conn.execute("DELETE FROM memory_relationships WHERE id = ?;", (relationship_id,))
            return cursor.rowcount > 0

    # --------------------------------------------------------------------------
    # Extraction Job Operations (Stage 6B)
    # --------------------------------------------------------------------------

    def enqueue_extraction_job(self, conversation_id: str, message_id: str) -> ExtractionJob:
        """Enqueue an extraction job. Idempotent: returns existing job if already queued."""
        now = utc_now_iso()
        with self.get_connection() as conn:
            # Check existing
            row = conn.execute(
                "SELECT * FROM extraction_jobs WHERE conversation_id = ? AND message_id = ?;",
                (conversation_id, message_id),
            ).fetchone()
            if row:
                return self._row_to_job(row)

            job_id = str(uuid.uuid4())
            conn.execute(
                """
                INSERT INTO extraction_jobs (
                    id, conversation_id, message_id, status, retry_count, max_retries,
                    error_message, created_at, updated_at, completed_at
                ) VALUES (?, ?, ?, 'pending', 0, 3, NULL, ?, ?, NULL);
                """,
                (job_id, conversation_id, message_id, now, now),
            )
            return ExtractionJob(
                id=job_id,
                conversation_id=conversation_id,
                message_id=message_id,
                status=JobStatus.PENDING,
                retry_count=0,
                max_retries=3,
                created_at=now,
                updated_at=now,
            )

    def get_extraction_job(self, job_id: str) -> Optional[ExtractionJob]:
        """Fetch job by ID."""
        with self.get_connection() as conn:
            row = conn.execute("SELECT * FROM extraction_jobs WHERE id = ?;", (job_id,)).fetchone()
            return self._row_to_job(row) if row else None

    def list_extraction_jobs(
        self,
        status: Optional[JobStatus] = None,
        conversation_id: Optional[str] = None,
        limit: int = 50,
    ) -> List[ExtractionJob]:
        """List extraction jobs filtered by status or conversation."""
        query = "SELECT * FROM extraction_jobs WHERE 1=1"
        params: List[Any] = []
        if status is not None:
            query += " AND status = ?"
            params.append(status.value if isinstance(status, JobStatus) else status)
        if conversation_id is not None:
            query += " AND conversation_id = ?"
            params.append(conversation_id)
        query += " ORDER BY created_at ASC LIMIT ?;"
        params.append(limit)

        with self.get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [self._row_to_job(r) for r in rows]

    def claim_next_pending_job(self) -> Optional[ExtractionJob]:
        """Atomically claim the oldest pending job for processing."""
        now = utc_now_iso()
        with self.get_connection() as conn:
            row = conn.execute(
                """
                SELECT * FROM extraction_jobs
                WHERE status = 'pending' AND retry_count < max_retries
                ORDER BY created_at ASC
                LIMIT 1;
                """
            ).fetchone()
            if not row:
                return None

            job_id = row["id"]
            conn.execute(
                "UPDATE extraction_jobs SET status = 'processing', updated_at = ? WHERE id = ?;",
                (now, job_id),
            )
            claimed = conn.execute("SELECT * FROM extraction_jobs WHERE id = ?;", (job_id,)).fetchone()
            return self._row_to_job(claimed) if claimed else None

    def recover_stale_jobs(self, timeout_seconds: float = 300.0) -> int:
        """Reset stuck 'processing' jobs back to 'pending' after a server crash/restart."""
        now = utc_now_iso()
        with self.get_connection() as conn:
            # Any processing job on fresh startup or beyond timeout is reverted to pending
            cursor = conn.execute(
                """
                UPDATE extraction_jobs
                SET status = 'pending', updated_at = ?
                WHERE status = 'processing';
                """,
                (now,),
            )
            return cursor.rowcount

    def update_job_status(
        self,
        job_id: str,
        status: JobStatus,
        error_message: Optional[str] = None,
        increment_retry: bool = False,
    ) -> bool:
        """Update job execution state."""
        now = utc_now_iso()
        with self.get_connection() as conn:
            completed_at = now if status == JobStatus.COMPLETED else None
            sql = """
                UPDATE extraction_jobs
                SET status = ?, error_message = ?, updated_at = ?,
                    completed_at = COALESCE(?, completed_at),
                    retry_count = retry_count + ?
                WHERE id = ?;
            """
            cursor = conn.execute(
                sql,
                (
                    status.value if isinstance(status, JobStatus) else status,
                    error_message,
                    now,
                    completed_at,
                    1 if increment_retry else 0,
                    job_id,
                ),
            )
            return cursor.rowcount > 0

    def retry_failed_job(self, job_id: str) -> bool:
        """Reset a failed job to pending so it can be re-run."""
        now = utc_now_iso()
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                UPDATE extraction_jobs
                SET status = 'pending', error_message = NULL, updated_at = ?
                WHERE id = ?;
                """,
                (now, job_id),
            )
            return cursor.rowcount > 0

    # --------------------------------------------------------------------------
    # Hierarchical Summary Operations (Stage 6B)
    # --------------------------------------------------------------------------

    def save_summary(
        self,
        level: SummaryLevel,
        target_id: str,
        content: str,
        source_references: Optional[List[str]] = None,
    ) -> Summary:
        """Save or update a hierarchical summary for a given level and target."""
        import json
        now = utc_now_iso()
        refs_json = json.dumps(source_references or [])
        level_val = level.value if isinstance(level, SummaryLevel) else level

        with self.get_connection() as conn:
            # Check existing
            row = conn.execute(
                "SELECT id FROM summaries WHERE level = ? AND target_id = ?;",
                (level_val, target_id),
            ).fetchone()

            if row:
                summary_id = row["id"]
                conn.execute(
                    """
                    UPDATE summaries
                    SET content = ?, source_references = ?, updated_at = ?
                    WHERE id = ?;
                    """,
                    (content, refs_json, now, summary_id),
                )
            else:
                summary_id = str(uuid.uuid4())
                conn.execute(
                    """
                    INSERT INTO summaries (id, level, target_id, content, source_references, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?);
                    """,
                    (summary_id, level_val, target_id, content, refs_json, now, now),
                )

            saved = conn.execute("SELECT * FROM summaries WHERE id = ?;", (summary_id,)).fetchone()
            return self._row_to_summary(saved)

    def get_summary(self, level: SummaryLevel, target_id: str) -> Optional[Summary]:
        """Fetch summary for level and target."""
        level_val = level.value if isinstance(level, SummaryLevel) else level
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM summaries WHERE level = ? AND target_id = ?;",
                (level_val, target_id),
            ).fetchone()
            return self._row_to_summary(row) if row else None

    def list_summaries(self, level: Optional[SummaryLevel] = None) -> List[Summary]:
        """List summaries, optionally filtered by level."""
        query = "SELECT * FROM summaries WHERE 1=1"
        params: List[Any] = []
        if level is not None:
            query += " AND level = ?"
            params.append(level.value if isinstance(level, SummaryLevel) else level)
        query += " ORDER BY updated_at DESC;"

        with self.get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [self._row_to_summary(r) for r in rows]

    # --------------------------------------------------------------------------
    # Personality & Identity Operations (Stage 6C)
    # --------------------------------------------------------------------------

    def get_personality_profile(self) -> PersonalityProfile:
        """Fetch current evolving personality profile from database, or fallback to defaults."""
        with self.get_connection() as conn:
            row = conn.execute("SELECT * FROM personality_profile WHERE id = 1;").fetchone()
            if row:
                return PersonalityProfile(
                    warmth=row["warmth"],
                    humour=row["humour"],
                    playfulness=row["playfulness"],
                    directness=row["directness"],
                    formality=row["formality"],
                    conversational_energy=row["conversational_energy"],
                    emotional_expressiveness=row["emotional_expressiveness"],
                    intellectual_curiosity=row["intellectual_curiosity"],
                    initiative=row["initiative"],
                    familiarity=row["familiarity"],
                    version=row["version"],
                    updated_at=row["updated_at"],
                )
            # Create defaults if missing
            defaults = PersonalityProfile()
            now = utc_now_iso()
            conn.execute(
                """
                INSERT OR REPLACE INTO personality_profile (
                    id, warmth, humour, playfulness, directness, formality,
                    conversational_energy, emotional_expressiveness, intellectual_curiosity,
                    initiative, familiarity, version, updated_at
                ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?);
                """,
                (
                    defaults.warmth,
                    defaults.humour,
                    defaults.playfulness,
                    defaults.directness,
                    defaults.formality,
                    defaults.conversational_energy,
                    defaults.emotional_expressiveness,
                    defaults.intellectual_curiosity,
                    defaults.initiative,
                    defaults.familiarity,
                    now,
                ),
            )
            return defaults

    def update_personality_trait(
        self,
        trait_name: str,
        new_value: float,
        reason: str,
        is_explicit_request: bool = False,
        source_conversation_id: Optional[str] = None,
    ) -> PersonalityProfile:
        """Update a specific personality trait with full change audit tracking."""
        valid_traits = {
            "warmth", "humour", "playfulness", "directness", "formality",
            "conversational_energy", "emotional_expressiveness",
            "intellectual_curiosity", "initiative", "familiarity",
        }
        if trait_name not in valid_traits:
            raise ValueError(f"Invalid personality trait '{trait_name}'. Valid: {list(valid_traits)}")

        clamped_value = max(0.0, min(1.0, float(new_value)))
        current = self.get_personality_profile()
        previous_val = getattr(current, trait_name)

        now = utc_now_iso()
        record_id = str(uuid.uuid4())

        with self.get_connection() as conn:
            # 1. Update trait and bump version
            conn.execute(
                f"""
                UPDATE personality_profile
                SET {trait_name} = ?, version = version + 1, updated_at = ?
                WHERE id = 1;
                """,
                (clamped_value, now),
            )

            # 2. Record change in audit history
            conn.execute(
                """
                INSERT INTO personality_change_history (
                    id, trait_name, previous_value, new_value, reason,
                    is_explicit_request, source_conversation_id, applied_at, reverted_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL);
                """,
                (
                    record_id,
                    trait_name,
                    previous_val,
                    clamped_value,
                    reason,
                    1 if is_explicit_request else 0,
                    source_conversation_id,
                    now,
                ),
            )

        return self.get_personality_profile()

    def list_personality_changes(self, limit: int = 50) -> List[PersonalityChangeRecord]:
        """Fetch audit log of personality modifications."""
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, trait_name, previous_value, new_value, reason,
                       is_explicit_request, source_conversation_id, applied_at, reverted_at
                FROM personality_change_history
                ORDER BY applied_at DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()
            return [
                PersonalityChangeRecord(
                    id=r["id"],
                    trait_name=r["trait_name"],
                    previous_value=r["previous_value"],
                    new_value=r["new_value"],
                    reason=r["reason"],
                    is_explicit_request=bool(r["is_explicit_request"]),
                    source_conversation_id=r["source_conversation_id"],
                    applied_at=r["applied_at"],
                    reverted_at=r["reverted_at"],
                )
                for r in rows
            ]

    def revert_personality_change(self, change_id: str) -> Optional[PersonalityProfile]:
        """Revert a historical personality modification back to its previous value."""
        now = utc_now_iso()
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM personality_change_history WHERE id = ?;",
                (change_id,),
            ).fetchone()
            if not row or row["reverted_at"] is not None:
                return None

            trait_name = row["trait_name"]
            prev_value = row["previous_value"]

            # Revert the trait in profile
            conn.execute(
                f"""
                UPDATE personality_profile
                SET {trait_name} = ?, version = version + 1, updated_at = ?
                WHERE id = 1;
                """,
                (prev_value, now),
            )

            # Mark change record as reverted
            conn.execute(
                "UPDATE personality_change_history SET reverted_at = ? WHERE id = ?;",
                (now, change_id),
            )

        return self.get_personality_profile()

    # --------------------------------------------------------------------------
    # Internal Helpers
    # --------------------------------------------------------------------------


    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> ExtractionJob:
        """Map a sqlite3.Row into an ExtractionJob domain model."""
        return ExtractionJob(
            id=row["id"],
            conversation_id=row["conversation_id"],
            message_id=row["message_id"],
            status=JobStatus(row["status"]),
            retry_count=row["retry_count"],
            max_retries=row["max_retries"],
            error_message=row["error_message"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            completed_at=row["completed_at"],
        )

    @staticmethod
    def _row_to_summary(row: sqlite3.Row) -> Summary:
        """Map a sqlite3.Row into a Summary domain model."""
        import json
        refs = []
        try:
            refs = json.loads(row["source_references"])
        except Exception:
            refs = []
        return Summary(
            id=row["id"],
            level=SummaryLevel(row["level"]),
            target_id=row["target_id"],
            content=row["content"],
            source_references=refs,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )


    @staticmethod
    def _row_to_memory(row: sqlite3.Row) -> Memory:
        """Map a sqlite3.Row into a Memory domain model."""
        return Memory(
            id=row["id"],
            content=row["content"],
            category=MemoryCategory(row["category"]),
            epistemic_status=EpistemicStatus(row["epistemic_status"]),
            status=MemoryStatus(row["status"]),
            scope=MemoryScope(row["scope"]),
            branch_id=row["branch_id"],
            confidence=row["confidence"],
            source_conversation_id=row["source_conversation_id"],
            source_message_id=row["source_message_id"],
            source_description=row["source_description"],
            event_timestamp=row["event_timestamp"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            superseded_by=row["superseded_by"],
            correction_notes=row["correction_notes"],
            timezone_offset=row["timezone_offset"],
        )
