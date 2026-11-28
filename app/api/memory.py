"""Memory API route handlers."""

import logging
from json import JSONDecodeError
from typing import Any, Dict, Optional
import uuid

from starlette.requests import Request
from starlette.responses import JSONResponse

from app.api.conversations import db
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
from app.memory.retrieval import MemoryRetrievalService
from app.memory.summarizer import HierarchicalSummarizer

logger = logging.getLogger("maaya.api.memory")

retrieval_service = MemoryRetrievalService(db)
summarizer = HierarchicalSummarizer(db)


def _job_to_dict(j: ExtractionJob) -> Dict[str, Any]:
    """Serialize an ExtractionJob domain object to a JSON-safe dictionary."""
    return {
        "id": j.id,
        "conversation_id": j.conversation_id,
        "message_id": j.message_id,
        "status": j.status.value,
        "retry_count": j.retry_count,
        "max_retries": j.max_retries,
        "error_message": j.error_message,
        "created_at": j.created_at,
        "updated_at": j.updated_at,
        "completed_at": j.completed_at,
    }


def _summary_to_dict(s: Summary) -> Dict[str, Any]:
    """Serialize a Summary domain object to a JSON-safe dictionary."""
    return {
        "id": s.id,
        "level": s.level.value,
        "target_id": s.target_id,
        "content": s.content,
        "source_references": s.source_references,
        "created_at": s.created_at,
        "updated_at": s.updated_at,
    }



def _memory_to_dict(m: Memory) -> Dict[str, Any]:
    """Serialize a Memory domain object to a JSON-safe dictionary."""
    return {
        "id": m.id,
        "content": m.content,
        "category": m.category.value,
        "epistemic_status": m.epistemic_status.value,
        "status": m.status.value,
        "scope": m.scope.value,
        "branch_id": m.branch_id,
        "confidence": m.confidence,
        "source_conversation_id": m.source_conversation_id,
        "source_message_id": m.source_message_id,
        "source_description": m.source_description,
        "event_timestamp": m.event_timestamp,
        "created_at": m.created_at,
        "updated_at": m.updated_at,
        "superseded_by": m.superseded_by,
        "correction_notes": m.correction_notes,
        "timezone_offset": m.timezone_offset,
    }


def _rel_to_dict(r: MemoryRelationship) -> Dict[str, Any]:
    """Serialize a MemoryRelationship domain object to a JSON-safe dictionary."""
    return {
        "id": r.id,
        "source_memory_id": r.source_memory_id,
        "target_memory_id": r.target_memory_id,
        "relationship_type": r.relationship_type.value,
        "created_at": r.created_at,
    }


async def create_memory_handler(request: Request) -> JSONResponse:
    """Handle POST /memories - Create a new memory record."""
    try:
        body = await request.json()
    except (JSONDecodeError, ValueError):
        return JSONResponse({"error": "Invalid JSON in request body"}, status_code=400)

    if not isinstance(body, dict):
        return JSONResponse({"error": "Request body must be a JSON object"}, status_code=400)

    # 1. Validate required fields
    content = body.get("content")
    if not isinstance(content, str) or not content.strip():
        return JSONResponse({"error": "Field 'content' must be a non-empty string"}, status_code=400)
    content = content.strip()

    category_raw = body.get("category")
    try:
        category = MemoryCategory(category_raw)
    except (ValueError, TypeError):
        return JSONResponse(
            {"error": f"Invalid category '{category_raw}'. Valid: {[c.value for c in MemoryCategory]}"},
            status_code=400,
        )

    epistemic_raw = body.get("epistemic_status")
    if epistemic_raw is None:
        epistemic_status = EpistemicStatus.INFERRED
    else:
        try:
            epistemic_status = EpistemicStatus(epistemic_raw)
        except (ValueError, TypeError):
            return JSONResponse(
                {"error": f"Invalid epistemic_status '{epistemic_raw}'. Valid: {[e.value for e in EpistemicStatus]}"},
                status_code=400,
            )

    # Optional fields
    status = MemoryStatus.ACTIVE
    if "status" in body:
        try:
            status = MemoryStatus(body["status"])
        except ValueError:
            return JSONResponse({"error": f"Invalid status '{body['status']}'"}, status_code=400)

    scope = MemoryScope.SHARED
    if "scope" in body:
        try:
            scope = MemoryScope(body["scope"])
        except ValueError:
            return JSONResponse({"error": f"Invalid scope '{body['scope']}'"}, status_code=400)

    confidence = body.get("confidence")
    if confidence is not None:
        try:
            confidence = float(confidence)
            if not (0.0 <= confidence <= 1.0):
                raise ValueError()
        except (ValueError, TypeError):
            return JSONResponse({"error": "Field 'confidence' must be a number between 0.0 and 1.0"}, status_code=400)

    memory_id = body.get("id") or str(uuid.uuid4())
    now = utc_now_iso()

    try:
        mem = Memory(
            id=memory_id,
            content=content,
            category=category,
            epistemic_status=epistemic_status,
            status=status,
            scope=scope,
            branch_id=body.get("branch_id"),
            confidence=confidence,
            source_conversation_id=body.get("source_conversation_id"),
            source_message_id=body.get("source_message_id"),
            source_description=body.get("source_description"),
            event_timestamp=body.get("event_timestamp"),
            created_at=now,
            updated_at=now,
            superseded_by=body.get("superseded_by"),
            correction_notes=body.get("correction_notes"),
            timezone_offset=body.get("timezone_offset"),
        )
        created = db.create_memory(mem)
        return JSONResponse(_memory_to_dict(created), status_code=201)
    except Exception as exc:
        logger.error("Failed to create memory: %s", exc)
        return JSONResponse({"error": "Failed to create memory record"}, status_code=500)


async def list_memories_handler(request: Request) -> JSONResponse:
    """Handle GET /memories - List memories with optional filtering."""
    params = request.query_params

    category = None
    if "category" in params:
        try:
            category = MemoryCategory(params["category"])
        except ValueError:
            return JSONResponse({"error": f"Invalid category '{params['category']}'"}, status_code=400)

    status = None
    if "status" in params:
        try:
            status = MemoryStatus(params["status"])
        except ValueError:
            return JSONResponse({"error": f"Invalid status '{params['status']}'"}, status_code=400)

    scope = None
    if "scope" in params:
        try:
            scope = MemoryScope(params["scope"])
        except ValueError:
            return JSONResponse({"error": f"Invalid scope '{params['scope']}'"}, status_code=400)

    branch_id = params.get("branch_id")
    source_conv_id = params.get("source_conversation_id")
    source_msg_id = params.get("source_message_id")

    limit = 100
    if "limit" in params:
        try:
            limit = max(1, min(500, int(params["limit"])))
        except ValueError:
            limit = 100

    memories = db.list_memories(
        category=category,
        status=status,
        scope=scope,
        branch_id=branch_id,
        source_conversation_id=source_conv_id,
        source_message_id=source_msg_id,
        limit=limit,
    )
    return JSONResponse([_memory_to_dict(m) for m in memories], status_code=200)


async def get_memory_handler(request: Request) -> JSONResponse:
    """Handle GET /memories/{memory_id} - Retrieve a specific memory record."""
    memory_id = request.path_params.get("memory_id")
    if not memory_id:
        return JSONResponse({"error": "Missing memory_id"}, status_code=400)

    mem = db.get_memory(memory_id)
    if not mem:
        return JSONResponse({"error": "Memory not found"}, status_code=404)

    return JSONResponse(_memory_to_dict(mem), status_code=200)


async def update_memory_handler(request: Request) -> JSONResponse:
    """Handle PATCH /memories/{memory_id} - Update or correct a memory."""
    memory_id = request.path_params.get("memory_id")
    if not memory_id:
        return JSONResponse({"error": "Missing memory_id"}, status_code=400)

    try:
        body = await request.json()
    except (JSONDecodeError, ValueError):
        return JSONResponse({"error": "Invalid JSON in request body"}, status_code=400)

    if not isinstance(body, dict):
        return JSONResponse({"error": "Request body must be a JSON object"}, status_code=400)

    content = body.get("content")
    if content is not None:
        if not isinstance(content, str) or not content.strip():
            return JSONResponse({"error": "Content cannot be empty"}, status_code=400)
        content = content.strip()

    epistemic_status = None
    if "epistemic_status" in body:
        try:
            epistemic_status = EpistemicStatus(body["epistemic_status"])
        except ValueError:
            return JSONResponse({"error": f"Invalid epistemic_status '{body['epistemic_status']}'"}, status_code=400)

    status = None
    if "status" in body:
        try:
            status = MemoryStatus(body["status"])
        except ValueError:
            return JSONResponse({"error": f"Invalid status '{body['status']}'"}, status_code=400)

    scope = None
    if "scope" in body:
        try:
            scope = MemoryScope(body["scope"])
        except ValueError:
            return JSONResponse({"error": f"Invalid scope '{body['scope']}'"}, status_code=400)

    confidence = body.get("confidence")
    if confidence is not None:
        try:
            confidence = float(confidence)
            if not (0.0 <= confidence <= 1.0):
                raise ValueError()
        except (ValueError, TypeError):
            return JSONResponse({"error": "Confidence must be between 0.0 and 1.0"}, status_code=400)

    correction_notes = body.get("correction_notes")
    branch_id = body.get("branch_id")

    updated = db.update_memory(
        memory_id=memory_id,
        content=content,
        epistemic_status=epistemic_status,
        status=status,
        confidence=confidence,
        correction_notes=correction_notes,
        scope=scope,
        branch_id=branch_id,
    )
    if not updated:
        return JSONResponse({"error": "Memory not found"}, status_code=404)

    return JSONResponse(_memory_to_dict(updated), status_code=200)


async def delete_memory_handler(request: Request) -> JSONResponse:
    """Handle DELETE /memories/{memory_id} - Soft-delete or hard-delete a memory."""
    memory_id = request.path_params.get("memory_id")
    if not memory_id:
        return JSONResponse({"error": "Missing memory_id"}, status_code=400)

    mem = db.get_memory(memory_id)
    if not mem:
        return JSONResponse({"error": "Memory not found"}, status_code=404)

    hard = request.query_params.get("hard", "false").lower() == "true"
    success = db.delete_memory(memory_id, hard_delete=hard)
    if success:
        return JSONResponse(
            {
                "status": "deleted",
                "id": memory_id,
                "hard_delete": hard,
            },
            status_code=200,
        )
    return JSONResponse({"error": "Failed to delete memory"}, status_code=500)


async def archive_memory_handler(request: Request) -> JSONResponse:
    """Handle POST /memories/{memory_id}/archive - Archive a memory."""
    memory_id = request.path_params.get("memory_id")
    if not memory_id:
        return JSONResponse({"error": "Missing memory_id"}, status_code=400)

    mem = db.get_memory(memory_id)
    if not mem:
        return JSONResponse({"error": "Memory not found"}, status_code=404)

    success = db.archive_memory(memory_id)
    if success:
        return JSONResponse(
            {
                "status": "archived",
                "id": memory_id,
            },
            status_code=200,
        )
    return JSONResponse({"error": "Failed to archive memory"}, status_code=500)



async def create_relationship_handler(request: Request) -> JSONResponse:
    """Handle POST /memories/relationships - Link two memories."""
    try:
        body = await request.json()
    except (JSONDecodeError, ValueError):
        return JSONResponse({"error": "Invalid JSON in request body"}, status_code=400)

    if not isinstance(body, dict):
        return JSONResponse({"error": "Request body must be a JSON object"}, status_code=400)

    source_id = body.get("source_memory_id")
    target_id = body.get("target_memory_id")
    rel_type_raw = body.get("relationship_type")

    if not source_id or not target_id:
        return JSONResponse({"error": "Both source_memory_id and target_memory_id are required"}, status_code=400)

    if source_id == target_id:
        return JSONResponse({"error": "A memory cannot have a relationship with itself"}, status_code=400)

    try:
        rel_type = RelationshipType(rel_type_raw)
    except (ValueError, TypeError):
        return JSONResponse(
            {"error": f"Invalid relationship_type '{rel_type_raw}'. Valid: {[r.value for r in RelationshipType]}"},
            status_code=400,
        )

    # Verify both memories exist
    if not db.get_memory(source_id):
        return JSONResponse({"error": f"Source memory '{source_id}' does not exist"}, status_code=404)
    if not db.get_memory(target_id):
        return JSONResponse({"error": f"Target memory '{target_id}' does not exist"}, status_code=404)

    rel_id = body.get("id") or str(uuid.uuid4())
    rel = MemoryRelationship(
        id=rel_id,
        source_memory_id=source_id,
        target_memory_id=target_id,
        relationship_type=rel_type,
        created_at=utc_now_iso(),
    )

    try:
        created = db.create_relationship(rel)
        return JSONResponse(_rel_to_dict(created), status_code=201)
    except Exception as exc:
        logger.warning("Duplicate or invalid relationship: %s", exc)
        return JSONResponse({"error": "Failed to create relationship (may already exist)"}, status_code=400)


async def list_relationships_handler(request: Request) -> JSONResponse:
    """Handle GET /memories/relationships - List relationships."""
    params = request.query_params
    memory_id = params.get("memory_id")

    rel_type = None
    if "relationship_type" in params:
        try:
            rel_type = RelationshipType(params["relationship_type"])
        except ValueError:
            return JSONResponse({"error": f"Invalid relationship_type '{params['relationship_type']}'"}, status_code=400)

    relationships = db.list_relationships(memory_id=memory_id, relationship_type=rel_type)
    return JSONResponse([_rel_to_dict(r) for r in relationships], status_code=200)


async def delete_relationship_handler(request: Request) -> JSONResponse:
    """Handle DELETE /memories/relationships/{relationship_id} - Delete a relationship."""
    rel_id = request.path_params.get("relationship_id")
    if not rel_id:
        return JSONResponse({"error": "Missing relationship_id"}, status_code=400)

    success = db.delete_relationship(rel_id)
    if success:
        return JSONResponse({"deleted": True, "id": rel_id}, status_code=200)
    return JSONResponse({"error": "Relationship not found"}, status_code=404)


# --------------------------------------------------------------------------
# Retrieval & Query Handlers (Stage 6B)
# --------------------------------------------------------------------------

async def query_memories_handler(request: Request) -> JSONResponse:
    """Handle GET /memories/search - Semantic/keyword query with branch isolation."""
    query = request.query_params.get("q", "")
    branch_id = request.query_params.get("branch_id")
    limit = int(request.query_params.get("limit", 5))

    retrieved = retrieval_service.retrieve_relevant_memories(
        query=query,
        branch_id=branch_id,
        max_results=limit,
    )
    return JSONResponse(
        [
            {
                "memory": _memory_to_dict(r.memory),
                "relevance_score": r.relevance_score,
                "matched_terms": r.matched_terms,
            }
            for r in retrieved
        ],
        status_code=200,
    )


# --------------------------------------------------------------------------
# Extraction Jobs Handlers (Stage 6B)
# --------------------------------------------------------------------------

async def list_extraction_jobs_handler(request: Request) -> JSONResponse:
    """Handle GET /memories/jobs - List background extraction jobs."""
    status_str = request.query_params.get("status")
    status = JobStatus(status_str) if status_str else None
    conv_id = request.query_params.get("conversation_id")

    jobs = db.list_extraction_jobs(status=status, conversation_id=conv_id)
    return JSONResponse([_job_to_dict(j) for j in jobs], status_code=200)


async def get_extraction_job_handler(request: Request) -> JSONResponse:
    """Handle GET /memories/jobs/{job_id} - Fetch a specific extraction job."""
    job_id = request.path_params.get("job_id")
    job = db.get_extraction_job(job_id)
    if not job:
        return JSONResponse({"error": "Job not found"}, status_code=404)
    return JSONResponse(_job_to_dict(job), status_code=200)


async def retry_extraction_job_handler(request: Request) -> JSONResponse:
    """Handle POST /memories/jobs/{job_id}/retry - Retry a failed job."""
    job_id = request.path_params.get("job_id")
    job = db.get_extraction_job(job_id)
    if not job:
        return JSONResponse({"error": "Job not found"}, status_code=404)

    success = db.retry_failed_job(job_id)
    if success:
        updated = db.get_extraction_job(job_id)
        return JSONResponse(_job_to_dict(updated), status_code=200)
    return JSONResponse({"error": "Failed to retry job"}, status_code=500)


# --------------------------------------------------------------------------
# Hierarchical Summary Handlers (Stage 6B)
# --------------------------------------------------------------------------

async def get_or_generate_summary_handler(request: Request) -> JSONResponse:
    """Handle GET /memories/summaries/{level}/{target_id} - Get or generate summary."""
    level_str = request.path_params.get("level")
    target_id = request.path_params.get("target_id")

    try:
        level = SummaryLevel(level_str)
    except ValueError:
        return JSONResponse({"error": f"Invalid summary level '{level_str}'"}, status_code=400)

    # Check if existing
    summary = db.get_summary(level, target_id)
    if not summary:
        # Generate on demand
        if level == SummaryLevel.CONVERSATION:
            summary = summarizer.generate_conversation_summary(target_id)
        elif level == SummaryLevel.USER_CONTEXT:
            summary = summarizer.generate_user_context_summary()

    if not summary:
        return JSONResponse({"error": "Summary not found or could not be generated"}, status_code=404)

    return JSONResponse(_summary_to_dict(summary), status_code=200)


async def list_summaries_handler(request: Request) -> JSONResponse:
    """Handle GET /memories/summaries - List stored summaries."""
    level_str = request.query_params.get("level")
    level = SummaryLevel(level_str) if level_str else None
    summaries = db.list_summaries(level=level)
    return JSONResponse([_summary_to_dict(s) for s in summaries], status_code=200)


