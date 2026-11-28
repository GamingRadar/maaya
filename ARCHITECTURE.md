# MAAYA Architecture Specification

## 1. System Overview & Principles

MAAYA is an offline-first personal AI assistant and reflective thinking partner running natively on an Android device (Realme 3 Pro / Snapdragon 710) via Termux.

### Fundamental Principles

1. **Independent Memory (Decoupled from LLM):**
   The Language Model (LLM) is an ephemerally stateless reasoning engine, *not* the repository of truth. All persistent state, memory, ideas, projects, and metadata reside in a structured SQLite database.
2. **Offline-First & Air-Gapped Operation:**
   The entire application runs locally. The web server binds to `127.0.0.1` by default. No data or telemetry leaves the physical phone.
3. **Hardware-Conscious Design:**
   With 6 GB total physical RAM and Snapdragon 710 (Kryo 360 cores), resource efficiency is paramount:
   - Inference uses Gemma 3 1B IT Q4_K_M (~1 GB memory footprint).
   - Minimal Python footprint (< 100 MB).
   - No heavyweight JS single-page app frameworks (React/Next.js/Angular) running on the device.
4. **User Agency and Privacy Gates:**
   Emotional reflections and personal memories are never automatically saved or indexed without explicit confirmation. No background profiling or covert surveillance.

---

## 2. High-Level Architecture Diagram

```
+---------------------------------------------------------------+
|                      User Interface                           |
|       (Lightweight HTML5 + CSS + Vanilla JS Frontend)         |
+-------------------------------+-------------------------------+
                                | HTTP / JSON (127.0.0.1:8000)
+-------------------------------v-------------------------------+
|                       Starlette Backend                       |
|                                                               |
|  +--------------------+  +------------------+  +-----------+  |
|  |     app.api        |  |   app.projects   |  |app.services| |
|  | (REST endpoints)   |  | (Vault & Tasks)  |  | (Reminders)| |
|  +---------+----------+  +--------+---------+  +-----+-----+  |
|            |                      |                  |        |
|  +---------v----------------------v------------------v-----+  |
|  |                    app.memory                           |  |
|  |     (SQLite Repository & Context Window Assembler)      |  |
|  +----------------------------+----------------------------+  |
|                               | Assembled Prompt Context      |
|  +----------------------------v----------------------------+  |
|  |                    app.engine                           |  |
|  |  (Inference Adapter: llama-cli Subprocess / HTTP Server)|  |
+--+----------------------------+-------------------------------+
                                |
             +------------------v------------------+
             |             llama.cpp               |
             |  (Packaged Termux binary aarch64)   |
             |   Gemma 3 1B IT Q4_K_M GGUF Model   |
             +-------------------------------------+
```

---

## 3. Module Responsibilities

### `app.config`
- Single source of truth for configuration using typed settings (Python standard library `dataclasses` and `tomllib`).
- Loads settings with fallback defaults, allowing overrides via `config.toml` or environment variables without code modification.
- Avoids Rust or native build toolchains (such as `pydantic-core`), ensuring direct compatibility with Android Termux environments.
- Never commits secrets or personal paths to version control.

### `app.api`
- Exposes RESTful HTTP endpoints for chat (`POST /chat`), conversations (`POST /conversations`, `GET /conversations`, `GET /conversations/{id}`, `DELETE /conversations/{id}`), health checks (`GET /health`), and static assets via Starlette routing.
- Implements request validation using Python standard library dataclasses and types.
- Binds strictly to `127.0.0.1` to prevent unauthorized network access.
- Handles malformed JSON, empty messages, and payload size bounds cleanly without leaking internal traces.

### `app.engine` (Inference Subsystem)
- Abstracts LLM communication behind a clean interface: `GemmaEngine.generate(user_message, history=None)`.
- **Primary Adapter (`GemmaEngine`):** Executes the Termux-packaged `llama-cli` executable via asynchronous subprocess (`asyncio.create_subprocess_exec`) without `shell=True`.
- **Multi-Turn Context Prompting:** Injects chronological previous dialogue turns formatted with Gemma turn tags (`<start_of_turn>user`, `<start_of_turn>model`), enabling multi-turn conversational context while bounding history to recent turns (`max_history_turns`).
- **Concurrency Serialization:** Enforces strict single-process execution using `asyncio.Lock` to ensure multiple concurrent requests cannot exhaust the phone's RAM.
- **Output Sanitization:** Strips llama.cpp banners, timing stats, echoed prompts, and Gemma turn tokens `<start_of_turn>` / `<end_of_turn>`.
- **Fault Tolerance:** Robust handling of timeouts, missing binaries, missing models, non-zero exits, and empty responses.
- Handles parameter translation (context length, temperature, top-p, thread limits).

### `app.memory` (Persistence & Model-Independent Knowledge Storage)
- Encapsulates SQLite operations using Python standard library `sqlite3` (no heavy ORM overhead on mobile).
- Connection management: connection-per-operation with WAL mode (`PRAGMA journal_mode = WAL`) and foreign key constraints enabled (`PRAGMA foreign_keys = ON`).
- Automatic schema migration mechanism (`schema_version` table) enabling non-destructive upgrades across development phases.
- **Conversations & Messages (Phase 5 - Schema v1):**
  - `conversations` table: stores conversation ID, title, `created_at`, `updated_at`.
  - `messages` table: stores message ID, `conversation_id`, `role`, `content`, `created_at`, `status`.
  - Messages cascade on conversation deletion.
  - Transactions are committed atomically immediately after writing user messages and assistant responses; transactions are never held open across model generation.
- **Model-Independent Memory Architecture (Stage 6A - Schema v2):**
  - Completely decouples knowledge, facts, and identity memories from the transient language model.
  - Four distinct memory categories:
    - `semantic`: Facts, domain concepts, preferences, world knowledge.
    - `episodic`: Events, interactions, experiences with `event_timestamp`.
    - `procedural`: Instructions, routines, habits, and workflows.
    - `reflective`: Realizations, synthesized insights, and identity observations.
  - **Epistemic Tracking & Provenance:**
    - Epistemic status: `explicitly_stated`, `inferred`, `confirmed`, `corrected`.
    - Confidence: Validated float between `0.0` and `1.0` (or `None`).
    - Source links: `source_conversation_id`, `source_message_id`, `source_description`.
  - **Lifecycle & Auditing:**
    - Status: `active`, `archived`, `superseded`, `deleted`.
    - Superseding: Atomic pointer `superseded_by` with `correction_notes`.
    - Temporal audit: `created_at`, `updated_at`, `timezone_offset`.
  - **Branch Isolation:**
    - `scope`: `shared` (global cross-conversation memory) vs `branch` (isolated sandbox memory).
    - `branch_id`: Unique identifier for isolated branches/experiments.
  - **Memory Relationships (`memory_relationships` table):**
    - Directed links between memories: `supersedes`, `supports`, `contradicts`, `relates_to`, `part_of`, `caused_by`.
    - Enforces non-self-referencing and unique `(source_memory_id, target_memory_id, relationship_type)`.
    - Cascading deletion when either referenced memory is hard-deleted.
  - **Automatic Memory Extraction & Durable Processing (Stage 6B - Schema v3):**
    - Pluggable `ExtractionModelAdapter` interface cleanly separating extraction prompts from storage logic.
    - `GemmaExtractionAdapter` issues compact JSON extraction prompts to the local LLM.
    - Validates model output, strips markdown fences, filters casual greetings and filler utterances, and guards against sensitive data indexing.
    - Durable SQLite job queue (`extraction_jobs` table) with retry counting and crash recovery (`recover_stale_jobs`).
    - Decoupled from user response latency via asynchronous background processing.
  - **Deduplication & Conflict Awareness (Stage 6B):**
    - Token overlap Jaccard similarity and normalization matching.
    - Detects explicit user corrections to atomically supersede older facts.
    - Preserves conflicting information by linking memories via `CONTRADICTS` relationships rather than silently clobbering truth.
  - **Memory Retrieval & Strict Branch Isolation (Stage 6B):**
    - Scored retrieval based on keyword matching, category weights, and epistemic confidence.
    - Strict branch scoping: shared context cannot leak branch memories; branch context can access shared + its own branch memories without cross-branch pollution.
    - Injects top-k memories into chat prompt as labeled background context without overriding system instructions.
  - **Hierarchical Summaries (Stage 6B):**
    - `summaries` table tracks structured summaries at 3 levels: `conversation`, `project`, and `user_context`.
    - Retains traceability to source messages and memories without replacing raw conversation logs.
- **Note on Future Scope:** Stage 6B establishes automated extraction, durable jobs, retrieval, and hierarchical summaries. Semantic embeddings, vector databases, and UI graph visualization belong to later stages.

### `app.identity` (Identity & Evolving Personality - Stage 6C)
- Decouples MAAYA's core identity, foundational ethics, and companion persona from the underlying language model.
- **`IdentitySpecification` (`STABLE_IDENTITY`):** Code/config-backed invariant principles:
  - Personal AI companion combining executive assistant capability with warm companionship.
  - Invariant core values: honesty and intellectual integrity, respect for autonomy, emotional sensitivity, intellectual curiosity, respectful disagreement, reliability, and privacy.
  - Strict behavioral boundaries: no fabrication of facts or actions, clear epistemic distinctions (knowledge vs inference), no sycophancy, and rejection of emotional manipulation, guilt, or possessiveness.
  - Natural companion expressions: authentic warmth, celebrating milestones, acknowledging reconnects without simulated work claims.
- **`PersonalityProfile` (SQLite Schema v4):**
  - Evolving traits captured on a normalized [0.0, 1.0] scale (`warmth`, `directness`, `humour`, `playfulness`, `formality`, `conversational_energy`, `emotional_expressiveness`, `intellectual_curiosity`, `initiative`, `familiarity`).
  - Full audit tracking in `personality_change_history` table (previous value, new value, reason, explicit vs inferred, timestamps, and one-click reversion).
  - Explicit separation: MAAYA's evolving personality is stored separately from user perceptions and user memories.
- **`ContextAssembler` (Model-Independent Assembly):**
  - Builds modular system prompts combining stable identity, behavioral boundaries, persona expressions, personality tone guidance, temporary session mood, and retrieved background memories.
  - Explicitly protects core identity and safety guidelines from hostile prompts or contradictory retrieved memories.
  - Enables zero-friction model migration: the assembled prompt context is pure text with role turns, requiring no model-specific token dependencies.

### `app.awareness` (Conversational & Emotional Awareness - Stage 6D)
- Fast, deterministic intent and emotional cue analysis layer (runs in <1ms without extra LLM passes).
- **`ConversationalAnalyzer`:**
  - Multi-intent classification: `greeting`, `sharing_experience`, `direct_question`, `seeking_information`, `exploring_idea`, `seeking_advice`, `venting`, `seeking_support`, `instruction_request`, `planning_commitment`, `reflecting`, `closing`, `ambiguous`.
  - Emotional signals with confidence: `excitement`, `happiness`, `sadness`, `frustration`, `anger`, `anxiety`, `uncertainty`, `disappointment`, `fatigue`, `neutral`.
  - Distinguishes transient feelings from durable memories (transient emotions are never automatically saved to long-term memory).
  - Enforces "listen before solving" strategy (`AdvicePosturing.LISTEN_ONLY` vs `ACKNOWLEDGE_FIRST` vs `ADVICE_REQUESTED`).
  - Dynamic response styles: `minimal`, `listening`, `empathetic`, `conversational`, `informative`, `analytical`, `practical`, `celebratory`, `closing`.
  - Response depth bounding (`minimal`, `brief`, `normal`, `detailed`, `structured`) and closure awareness (strictly suppresses formulaic follow-up questions upon conversation exit).
- Supplies concise guidance into `ContextAssembler` to direct model tone without leaking classifier metadata.

### `app.projects` (Idea Vault & Planning)
- Manages discrete user projects, goals, decisions, and related tasks.
- Links project notes and decisions to conversations where they originated.
- Distinct from broad conversational memory to allow purposeful project reviews.

### `app.services`
- **Reminders & Scheduler:** Lightweight task scheduling suitable for mobile environments without background process guarantees.
- **Journal & Reflection:** Secure, user-controlled entries with strict permission boundaries.
- **Voice / TTS Interface:** Abstraction for dispatching text-to-speech requests to Android native services (e.g. via Termux:API `termux-tts-speak`).

---

## 4. Mobile Execution & Lifecycle Considerations

1. **Android Low Memory Killer (OOM):**
   Android aggressively terminates background processes when physical memory is pressured. The backend state must be committed atomically to SQLite after every message so no state is lost if the process is terminated.
2. **Process Management:**
   Long-running background services on stock Android (Realme UI) may be stopped by battery optimization. A foreground notification or Termux wake-lock (`termux-wake-lock`) should be maintained during active usage sessions.
3. **Subprocess Concurrency:**
   The phone's Snapdragon 710 contains 2 performance cores (Gold) and 6 efficiency cores (Silver). CPU thread usage is capped at 4 threads to prevent thermal buildup and allow background system operations to run smoothly.

