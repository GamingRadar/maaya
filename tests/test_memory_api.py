"""Tests for MAAYA Memory API endpoints (Stage 6A).

Covers:
- POST /memories: Creation of semantic, episodic, procedural, reflective memories with validation
- GET /memories: Listing and filtering (category, status, scope, branch_id)
- GET /memories/{id}: Detail retrieval and 404 handling
- PATCH /memories/{id}: Updating content, confidence, notes, status, and superseding
- DELETE /memories/{id}: Soft delete by default and hard delete via query param ?hard=true
- POST /memories/relationships: Linking memories, self-reference prevention, duplicate handling
- GET /memories/relationships: Retrieval and filtering
- DELETE /memories/relationships/{id}: Deletion of relationships
"""

import pytest
from starlette.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_post_memory_all_categories():
    # 1. Semantic
    res = client.post("/memories", json={
        "category": "semantic",
        "content": "User prefers concise answers",
        "confidence": 0.9,
        "epistemic_status": "explicitly_stated",
    })
    assert res.status_code == 201
    data = res.json()
    assert data["category"] == "semantic"
    assert data["content"] == "User prefers concise answers"
    assert data["confidence"] == 0.9
    assert data["epistemic_status"] == "explicitly_stated"
    assert data["status"] == "active"
    assert data["scope"] == "shared"

    # 2. Episodic
    res = client.post("/memories", json={
        "category": "episodic",
        "content": "Discussed memory architecture design on Saturday afternoon",
        "epistemic_status": "confirmed",
        "event_timestamp": "2026-11-28T14:00:00Z",
    })
    assert res.status_code == 201
    assert res.json()["category"] == "episodic"
    assert res.json()["event_timestamp"] == "2026-11-28T14:00:00Z"

    # 3. Procedural
    res = client.post("/memories", json={
        "category": "procedural",
        "content": "Always run pytest with --no-warmup and quiet mode on Termux",
        "epistemic_status": "inferred",
        "confidence": 0.75,
    })
    assert res.status_code == 201
    assert res.json()["category"] == "procedural"

    # 4. Reflective
    res = client.post("/memories", json={
        "category": "reflective",
        "content": "MAAYA acts as a Holmesian partner, thoughtful and observant",
        "epistemic_status": "confirmed",
    })
    assert res.status_code == 201
    assert res.json()["category"] == "reflective"


def test_post_memory_validation_failures():
    # Missing content
    res = client.post("/memories", json={"category": "semantic"})
    assert res.status_code == 400
    assert "content" in res.json()["error"].lower()

    # Blank content
    res = client.post("/memories", json={"category": "semantic", "content": "   "})
    assert res.status_code == 400

    # Invalid category
    res = client.post("/memories", json={"category": "invalid_cat", "content": "test"})
    assert res.status_code == 400
    assert "Invalid category" in res.json()["error"]

    # Invalid epistemic_status
    res = client.post("/memories", json={
        "category": "semantic",
        "content": "test",
        "epistemic_status": "invalid_status",
    })
    assert res.status_code == 400
    assert "Invalid epistemic_status" in res.json()["error"]

    # Invalid confidence < 0.0 or > 1.0 or not a number
    res = client.post("/memories", json={
        "category": "semantic",
        "content": "test",
        "confidence": 1.5,
    })
    assert res.status_code == 400
    assert "between 0.0 and 1.0" in res.json()["error"]

    res = client.post("/memories", json={
        "category": "semantic",
        "content": "test",
        "confidence": -0.1,
    })
    assert res.status_code == 400

    res = client.post("/memories", json={
        "category": "semantic",
        "content": "test",
        "confidence": "high",
    })
    assert res.status_code == 400


def test_get_and_list_memories_with_filters():
    import uuid
    unique_branch = f"branch-test-{uuid.uuid4().hex[:8]}"

    # Create several memories
    res1 = client.post("/memories", json={
        "category": "semantic",
        "content": "Memory Filter 1",
        "scope": "shared",
    })
    assert res1.status_code == 201
    m1 = res1.json()

    res2 = client.post("/memories", json={
        "category": "episodic",
        "content": "Memory Filter 2",
        "scope": "branch",
        "branch_id": unique_branch,
    })
    assert res2.status_code == 201
    m2 = res2.json()

    # List all
    res = client.get("/memories")
    assert res.status_code == 200
    all_m = res.json()
    assert isinstance(all_m, list)
    assert len(all_m) >= 2

    # Filter by category
    res = client.get("/memories?category=semantic")
    assert res.status_code == 200
    sem = res.json()
    assert isinstance(sem, list)
    assert any(m["id"] == m1["id"] for m in sem)
    assert all(m["category"] == "semantic" for m in sem)

    # Filter by scope and branch_id
    res = client.get(f"/memories?scope=branch&branch_id={unique_branch}")
    assert res.status_code == 200
    br = res.json()
    assert isinstance(br, list)
    assert len(br) == 1
    assert br[0]["id"] == m2["id"]

    # Retrieve single memory
    res = client.get(f"/memories/{m1['id']}")
    assert res.status_code == 200
    assert res.json()["content"] == "Memory Filter 1"

    # Retrieve non-existent
    res = client.get("/memories/non-existent-id")
    assert res.status_code == 404


def test_patch_memory():
    res = client.post("/memories", json={
        "category": "semantic",
        "content": "Initial content for patch",
        "confidence": 0.5,
    })
    assert res.status_code == 201
    m = res.json()

    # Update content, confidence, notes, status
    patch_res = client.patch(f"/memories/{m['id']}", json={
        "content": "Corrected content for patch",
        "confidence": 0.95,
        "epistemic_status": "confirmed",
        "correction_notes": "Verified by user in chat",
        "status": "active",
    })
    assert patch_res.status_code == 200
    updated = patch_res.json()
    assert updated["content"] == "Corrected content for patch"
    assert updated["confidence"] == 0.95
    assert updated["epistemic_status"] == "confirmed"
    assert updated["correction_notes"] == "Verified by user in chat"

    # Patch non-existent
    res = client.patch("/memories/non-existent-id", json={"content": "new"})
    assert res.status_code == 404


def test_delete_memory_soft_and_hard():
    # Create memory 1
    res1 = client.post("/memories", json={
        "category": "semantic",
        "content": "To be soft-deleted by api",
    })
    assert res1.status_code == 201
    m1 = res1.json()

    # Soft delete (status='deleted')
    del_res = client.delete(f"/memories/{m1['id']}")
    assert del_res.status_code == 200
    assert del_res.json()["status"] == "deleted"

    # Query active memories: soft deleted should not appear in active list
    res = client.get("/memories?status=active")
    assert all(m["id"] != m1["id"] for m in res.json())

    # Archive test
    res_arch = client.post(f"/memories/{m1['id']}/archive")
    assert res_arch.status_code == 200
    assert res_arch.json()["status"] == "archived"

    # Create memory 2
    res2 = client.post("/memories", json={
        "category": "episodic",
        "content": "To be hard-deleted by api",
    })
    assert res2.status_code == 201
    m2 = res2.json()

    # Hard delete
    del_hard = client.delete(f"/memories/{m2['id']}?hard=true")
    assert del_hard.status_code == 200
    assert del_hard.json()["status"] == "deleted"

    # Check that it's completely gone
    res = client.get(f"/memories/{m2['id']}")
    assert res.status_code == 404


def test_memory_relationships_endpoints():
    res1 = client.post("/memories", json={
        "category": "semantic",
        "content": "User works with Python 3",
    })
    assert res1.status_code == 201
    m1 = res1.json()

    res2 = client.post("/memories", json={
        "category": "procedural",
        "content": "MAAYA provides Python 3 examples",
    })
    assert res2.status_code == 201
    m2 = res2.json()

    # Create relationship
    rel_res = client.post("/memories/relationships", json={
        "source_memory_id": m1["id"],
        "target_memory_id": m2["id"],
        "relationship_type": "supports",
        "description": "User's language preference justifies code style",
    })
    assert rel_res.status_code == 201
    rel = rel_res.json()
    assert rel["source_memory_id"] == m1["id"]
    assert rel["target_memory_id"] == m2["id"]
    assert rel["relationship_type"] == "supports"

    # Attempt self-referencing relationship
    self_res = client.post("/memories/relationships", json={
        "source_memory_id": m1["id"],
        "target_memory_id": m1["id"],
        "relationship_type": "relates_to",
    })
    assert self_res.status_code == 400
    assert "cannot have a relationship with itself" in self_res.json()["error"]

    # Attempt non-existent target
    non_target_res = client.post("/memories/relationships", json={
        "source_memory_id": m1["id"],
        "target_memory_id": "non-existent-id",
        "relationship_type": "relates_to",
    })
    assert non_target_res.status_code == 404

    # List relationships
    list_res = client.get(f"/memories/relationships?memory_id={m1['id']}")
    assert list_res.status_code == 200
    rels = list_res.json()
    assert isinstance(rels, list)
    assert len(rels) >= 1
    assert any(r["id"] == rel["id"] for r in rels)

    # Delete relationship
    del_res = client.delete(f"/memories/relationships/{rel['id']}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True
