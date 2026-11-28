"""Hierarchical summarizer service (Stage 6B).

Provides three levels of structured summaries:
1. Conversation / Session summaries
2. Project / Topic summaries
3. User context summaries
"""

import logging
from typing import List, Optional

from app.memory.database import Database
from app.memory.models import Summary, SummaryLevel

logger = logging.getLogger("maaya.memory.summarizer")


class HierarchicalSummarizer:
    """Generates and updates structured summaries across three levels."""

    def __init__(self, db: Database):
        self.db = db

    def generate_conversation_summary(self, conversation_id: str) -> Optional[Summary]:
        """Generate a summary of a conversation from its messages and memories."""
        conv = self.db.get_conversation(conversation_id)
        if not conv:
            return None

        messages = self.db.get_messages(conversation_id)
        if not messages:
            return None

        # Extract active memories originating from this conversation
        memories = self.db.list_memories(source_conversation_id=conversation_id, limit=50)

        # Build concise factual summary
        user_msgs = [m.content for m in messages if m.role == "user"]
        assistant_msgs = [m.content for m in messages if m.role == "assistant"]

        summary_parts = [
            f"Conversation '{conv.title}' ({len(messages)} messages):",
        ]

        if user_msgs:
            summary_parts.append(f"- Key user topics: {'; '.join(user_msgs[:3])}")
        if assistant_msgs:
            summary_parts.append(f"- Assistant key points: {'; '.join([a[:80] + '...' for a in assistant_msgs[:2]])}")

        if memories:
            summary_parts.append("- Extracted durable memories:")
            for m in memories:
                summary_parts.append(f"  * [{m.category.value}] {m.content}")

        summary_content = "\n".join(summary_parts)
        source_refs = [m.id for m in memories] + [msg.id for msg in messages]

        return self.db.save_summary(
            level=SummaryLevel.CONVERSATION,
            target_id=conversation_id,
            content=summary_content,
            source_references=source_refs,
        )

    def generate_user_context_summary(self) -> Summary:
        """Synthesize overall active semantic preferences and procedural habits into a user context summary."""
        semantic_mems = self.db.list_memories(
            category=self.db._row_to_memory.__annotations__.get("category") or "semantic",
            limit=50,
        )
        # Filter for active semantic & procedural
        active_facts = [m for m in self.db.list_memories(limit=100) if m.status.value == "active" and m.category.value in ("semantic", "procedural")]

        parts = ["User Context & Operating Preferences:"]
        if active_facts:
            for m in active_facts[:15]:
                parts.append(f"- [{m.category.value} | {m.epistemic_status.value}] {m.content}")
        else:
            parts.append("- No persistent user preferences recorded yet.")

        content = "\n".join(parts)
        source_refs = [m.id for m in active_facts[:15]]

        return self.db.save_summary(
            level=SummaryLevel.USER_CONTEXT,
            target_id="user",
            content=content,
            source_references=source_refs,
        )

    def generate_project_summary(self, project_id: str, title: str, notes: List[str]) -> Summary:
        """Create or update a project/topic level summary."""
        parts = [f"Project '{title}' (ID: {project_id}):"]
        for note in notes:
            parts.append(f"- {note}")
        content = "\n".join(parts)

        return self.db.save_summary(
            level=SummaryLevel.PROJECT,
            target_id=project_id,
            content=content,
            source_references=[],
        )
