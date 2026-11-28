"""Model-independent extraction adapter interface and Gemma extraction implementation.

Provides an abstract interface (ExtractionModelAdapter) and a GemmaExtractionAdapter
that translates conversation turns into structured memory candidates.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
import logging
import re
from typing import Any, Dict, List, Optional

from app.engine.gemma import GemmaEngine
from app.memory.models import (
    EpistemicStatus,
    MemoryCategory,
    MemoryScope,
)

logger = logging.getLogger("maaya.memory.extractor")


@dataclass
class CandidateMemory:
    """An uncommitted candidate memory produced by an extraction adapter."""
    content: str
    category: MemoryCategory
    epistemic_status: EpistemicStatus
    confidence: float
    event_timestamp: Optional[str] = None
    source_description: Optional[str] = None
    scope: MemoryScope = MemoryScope.SHARED
    branch_id: Optional[str] = None


class ExtractionModelAdapter(ABC):
    """Abstract interface for LLM-based memory candidate extraction."""

    @abstractmethod
    async def extract_candidates(
        self,
        user_message: str,
        assistant_response: Optional[str] = None,
        context_notes: Optional[str] = None,
    ) -> List[CandidateMemory]:
        """Extract memory candidates from a user-assistant dialogue turn."""
        pass


EXTRACTION_SYSTEM_PROMPT = (
    "You are MAAYA's analytical memory extraction system. "
    "Analyze the following conversation turn and extract durable, meaningful information "
    "about the user or world into structured memory candidates.\n\n"
    "Categories:\n"
    "- semantic: stable facts, preferences, habits, interests, or beliefs\n"
    "- episodic: experiences, events, achievements, incidents with dates/times\n"
    "- procedural: workflows, instructions, decisions, repeatable processes\n"
    "- reflective: patterns, hypotheses, interpretations (must be inferred)\n\n"
    "Epistemic status:\n"
    "- explicitly_stated: directly stated by the user\n"
    "- inferred: deduced by pattern observation (not explicitly stated)\n"
    "- confirmed: explicitly verified by the user\n"
    "- corrected: a correction or update to a previous memory\n\n"
    "Distinctions:\n"
    "- Do NOT create memories for casual greetings, conversational filler, or transient chatter.\n"
    "- Distinguish hypotheticals ('I might learn Rust') from commitments or plans.\n"
    "- Do not record sensitive personal, financial, or medical details without explicit user direction.\n"
    "- Set confidence between 0.0 and 1.0.\n\n"
    "Output strictly valid JSON with no markdown formatting and no commentary:\n"
    "{\"memories\": [{\"content\": \"...\", \"category\": \"semantic|episodic|procedural|reflective\", "
    "\"epistemic_status\": \"explicitly_stated|inferred|confirmed|corrected\", \"confidence\": 0.9, "
    "\"event_timestamp\": null, \"source_description\": \"...\"}]}"
)


def parse_extraction_json(raw_text: str) -> List[Dict[str, Any]]:
    """Robustly extract and parse a JSON array or object containing memory candidates.

    Handles markdown code blocks (```json ... ```), partial text prefixes,
    and invalid formatting gracefully without raising exceptions.
    """
    if not raw_text or not raw_text.strip():
        return []

    text = raw_text.strip()

    # 1. Strip markdown fences if present
    if "```" in text:
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
        if match:
            text = match.group(1).strip()

    # 2. Try parsing directly
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            if "memories" in data and isinstance(data["memories"], list):
                return data["memories"]
            # Single memory object
            return [data]
        elif isinstance(data, list):
            return data
    except Exception:
        pass

    # 3. Fallback: Find the first '{' and last '}' or '[' and ']'
    try:
        start_curly = text.find("{")
        end_curly = text.rfind("}")
        if start_curly != -1 and end_curly > start_curly:
            slice_text = text[start_curly:end_curly + 1]
            data = json.loads(slice_text)
            if isinstance(data, dict):
                if "memories" in data and isinstance(data["memories"], list):
                    return data["memories"]
                return [data]
    except Exception:
        pass

    try:
        start_bracket = text.find("[")
        end_bracket = text.rfind("]")
        if start_bracket != -1 and end_bracket > start_bracket:
            slice_text = text[start_bracket:end_bracket + 1]
            data = json.loads(slice_text)
            if isinstance(data, list):
                return data
    except Exception:
        pass

    logger.warning("Could not parse JSON extraction from model output: %s", raw_text[:200])
    return []


def validate_and_sanitize_candidate(item: Dict[str, Any]) -> Optional[CandidateMemory]:
    """Validate a candidate dictionary and construct a sanitized CandidateMemory.

    Returns None if content is invalid, filler, or category is unrecognized.
    """
    if not isinstance(item, dict):
        return None

    content = item.get("content")
    if not isinstance(content, str) or not content.strip():
        return None
    content = content.strip()

    # Discard obvious greetings and filler words
    filler_patterns = [
        r"^(hello|hi|hey|good morning|good evening|good afternoon|thanks|thank you|bye|goodbye)[!.?\s]*$",
        r"^(yes|no|ok|okay|sure|cool|great|nice)[!.?\s]*$",
        r"^hello\s+there[!.?\s]*$",
    ]
    if any(re.match(p, content, re.IGNORECASE) for p in filler_patterns):
        return None

    # Sensitive filtering check: conservative handling for sensitive details
    sensitive_markers = ["password", "secret key", "credit card", "pin code", "cvv"]
    if any(marker in content.lower() for marker in sensitive_markers):
        logger.info("Skipping sensitive content extraction: %s", content[:30])
        return None

    # Validate category
    cat_str = str(item.get("category", "")).lower()
    try:
        category = MemoryCategory(cat_str)
    except ValueError:
        return None

    # Validate epistemic status
    ep_str = str(item.get("epistemic_status", "")).lower()
    try:
        epistemic_status = EpistemicStatus(ep_str)
    except ValueError:
        epistemic_status = EpistemicStatus.INFERRED

    # Enforce: Reflective memories must always be labeled inferred unless explicitly confirmed/corrected
    if category == MemoryCategory.REFLECTIVE and epistemic_status == EpistemicStatus.EXPLICITLY_STATED:
        epistemic_status = EpistemicStatus.INFERRED

    # Validate confidence
    confidence = 0.8
    if "confidence" in item:
        try:
            c = float(item["confidence"])
            if 0.0 <= c <= 1.0:
                confidence = c
        except Exception:
            confidence = 0.8

    event_ts = item.get("event_timestamp")
    if event_ts is not None and not isinstance(event_ts, str):
        event_ts = None

    source_desc = item.get("source_description")
    if source_desc is not None and not isinstance(source_desc, str):
        source_desc = None

    return CandidateMemory(
        content=content,
        category=category,
        epistemic_status=epistemic_status,
        confidence=confidence,
        event_timestamp=event_ts,
        source_description=source_desc,
    )


class GemmaExtractionAdapter(ExtractionModelAdapter):
    """Adapter invoking the local Gemma engine to extract candidate memories."""

    def __init__(self, engine: GemmaEngine):
        self.engine = engine

    async def extract_candidates(
        self,
        user_message: str,
        assistant_response: Optional[str] = None,
        context_notes: Optional[str] = None,
    ) -> List[CandidateMemory]:
        """Perform extraction using GemmaEngine with constrained JSON instruction."""
        prompt_parts = [f"User message: {user_message.strip()}"]
        if assistant_response:
            prompt_parts.append(f"Assistant response: {assistant_response.strip()}")
        if context_notes:
            prompt_parts.append(f"Context: {context_notes.strip()}")

        prompt = "\n".join(prompt_parts)

        try:
            # We temporarily format prompt with extraction system prompt
            result = await self.engine.generate(
                user_message=prompt,
                history=[{"role": "system", "content": EXTRACTION_SYSTEM_PROMPT}],
            )
            raw_output = result.text
        except Exception as exc:
            logger.warning("Extraction model inference failed: %s", exc)
            return []

        raw_items = parse_extraction_json(raw_output)
        candidates = []
        for item in raw_items:
            candidate = validate_and_sanitize_candidate(item)
            if candidate:
                candidates.append(candidate)

        return candidates
