"""Identity and Personality inspection API route handlers (Stage 6C)."""

import logging
from json import JSONDecodeError
from typing import Any, Dict

from starlette.requests import Request
from starlette.responses import JSONResponse

from app.api.conversations import db
from app.identity.models import STABLE_IDENTITY

logger = logging.getLogger("maaya.api.identity")


async def get_identity_spec_handler(request: Request) -> JSONResponse:
    """Handle GET /identity - Inspect stable core identity specification."""
    return JSONResponse(
        {
            "name": STABLE_IDENTITY.name,
            "version": STABLE_IDENTITY.version,
            "archetype": STABLE_IDENTITY.archetype,
            "description": STABLE_IDENTITY.description,
            "foundational_values": STABLE_IDENTITY.foundational_values,
            "behavioral_boundaries": STABLE_IDENTITY.behavioral_boundaries,
            "persona_expressions": STABLE_IDENTITY.persona_expressions,
        },
        status_code=200,
    )


async def get_personality_handler(request: Request) -> JSONResponse:
    """Handle GET /identity/personality - Inspect current evolving personality profile."""
    profile = db.get_personality_profile()
    return JSONResponse(profile.to_dict(), status_code=200)


async def list_personality_changes_handler(request: Request) -> JSONResponse:
    """Handle GET /identity/personality/history - Inspect personality change audit log."""
    limit = int(request.query_params.get("limit", 50))
    changes = db.list_personality_changes(limit=limit)
    return JSONResponse([c.to_dict() for c in changes], status_code=200)


async def update_personality_trait_handler(request: Request) -> JSONResponse:
    """Handle PATCH /identity/personality - Update an evolving personality trait."""
    try:
        body = await request.json()
    except (JSONDecodeError, ValueError):
        return JSONResponse({"error": "Invalid JSON in request body"}, status_code=400)

    if not isinstance(body, dict):
        return JSONResponse({"error": "Request body must be a JSON object"}, status_code=400)

    trait_name = body.get("trait_name")
    new_value = body.get("new_value")
    reason = body.get("reason", "Manual personality update")
    is_explicit = bool(body.get("is_explicit_request", True))
    source_conv_id = body.get("source_conversation_id")

    if not trait_name or new_value is None:
        return JSONResponse({"error": "Both 'trait_name' and 'new_value' are required"}, status_code=400)

    try:
        updated_profile = db.update_personality_trait(
            trait_name=trait_name,
            new_value=float(new_value),
            reason=str(reason),
            is_explicit_request=is_explicit,
            source_conversation_id=source_conv_id,
        )
        return JSONResponse(updated_profile.to_dict(), status_code=200)
    except ValueError as ve:
        return JSONResponse({"error": str(ve)}, status_code=400)
    except Exception as exc:
        logger.error("Failed to update personality trait: %s", exc)
        return JSONResponse({"error": "Internal error updating personality"}, status_code=500)


async def revert_personality_change_handler(request: Request) -> JSONResponse:
    """Handle POST /identity/personality/history/{change_id}/revert - Revert a change."""
    change_id = request.path_params.get("change_id")
    if not change_id:
        return JSONResponse({"error": "Missing change_id"}, status_code=400)

    reverted_profile = db.revert_personality_change(change_id)
    if not reverted_profile:
        return JSONResponse({"error": "Change record not found or already reverted"}, status_code=404)

    return JSONResponse(reverted_profile.to_dict(), status_code=200)
