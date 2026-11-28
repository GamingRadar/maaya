"""Starlette Application entrypoint for MAAYA."""

from pathlib import Path
from starlette.applications import Starlette
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from app.api.chat import chat_handler
from app.api.conversations import (
    create_conversation_handler,
    delete_conversation_handler,
    get_conversation_handler,
    list_conversations_handler,
)
from app.api.identity import (
    get_identity_spec_handler,
    get_personality_handler,
    list_personality_changes_handler,
    revert_personality_change_handler,
    update_personality_trait_handler,
)
from app.api.memory import (
    archive_memory_handler,
    create_memory_handler,
    create_relationship_handler,
    delete_memory_handler,
    delete_relationship_handler,
    get_extraction_job_handler,
    get_memory_handler,
    get_or_generate_summary_handler,
    list_extraction_jobs_handler,
    list_memories_handler,
    list_relationships_handler,
    list_summaries_handler,
    query_memories_handler,
    retry_extraction_job_handler,
    update_memory_handler,
)
from app.config import settings

# Base directory paths
BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"


async def health_check(request) -> JSONResponse:
    """Basic health check endpoint."""
    return JSONResponse(
        {
            "status": "healthy",
            "app": settings.app.app_name,
            "environment": settings.app.environment,
        }
    )


async def index_page(request) -> HTMLResponse:
    """Serve the mobile-first chat UI template."""
    index_file = TEMPLATES_DIR / "index.html"
    content = index_file.read_text(encoding="utf-8")
    return HTMLResponse(content)


routes = [
    Route("/", endpoint=index_page, methods=["GET"]),
    Route("/health", endpoint=health_check, methods=["GET"]),
    Route("/chat", endpoint=chat_handler, methods=["POST"]),
    Route("/conversations", endpoint=create_conversation_handler, methods=["POST"]),
    Route("/conversations", endpoint=list_conversations_handler, methods=["GET"]),
    Route("/conversations/{conversation_id}", endpoint=get_conversation_handler, methods=["GET"]),
    Route("/conversations/{conversation_id}", endpoint=delete_conversation_handler, methods=["DELETE"]),
    Route("/identity", endpoint=get_identity_spec_handler, methods=["GET"]),
    Route("/identity/personality", endpoint=get_personality_handler, methods=["GET"]),
    Route("/identity/personality", endpoint=update_personality_trait_handler, methods=["PATCH"]),
    Route("/identity/personality/history", endpoint=list_personality_changes_handler, methods=["GET"]),
    Route("/identity/personality/history/{change_id}/revert", endpoint=revert_personality_change_handler, methods=["POST"]),
    Route("/memories", endpoint=create_memory_handler, methods=["POST"]),
    Route("/memories", endpoint=list_memories_handler, methods=["GET"]),
    Route("/memories/search", endpoint=query_memories_handler, methods=["GET"]),
    Route("/memories/jobs", endpoint=list_extraction_jobs_handler, methods=["GET"]),
    Route("/memories/jobs/{job_id}", endpoint=get_extraction_job_handler, methods=["GET"]),
    Route("/memories/jobs/{job_id}/retry", endpoint=retry_extraction_job_handler, methods=["POST"]),
    Route("/memories/summaries", endpoint=list_summaries_handler, methods=["GET"]),
    Route("/memories/summaries/{level}/{target_id}", endpoint=get_or_generate_summary_handler, methods=["GET"]),
    Route("/memories/relationships", endpoint=create_relationship_handler, methods=["POST"]),
    Route("/memories/relationships", endpoint=list_relationships_handler, methods=["GET"]),
    Route("/memories/relationships/{relationship_id}", endpoint=delete_relationship_handler, methods=["DELETE"]),
    Route("/memories/{memory_id}", endpoint=get_memory_handler, methods=["GET"]),
    Route("/memories/{memory_id}", endpoint=update_memory_handler, methods=["PATCH"]),
    Route("/memories/{memory_id}", endpoint=delete_memory_handler, methods=["DELETE"]),
    Route("/memories/{memory_id}/archive", endpoint=archive_memory_handler, methods=["POST"]),
    Mount("/static", app=StaticFiles(directory=str(STATIC_DIR)), name="static"),
]

app = Starlette(
    debug=settings.app.debug,
    routes=routes,
)


def start() -> None:
    """Run application via uvicorn bound strictly to the configured local interface."""
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.app.host,
        port=settings.app.port,
        reload=settings.app.debug,
    )


if __name__ == "__main__":
    start()
