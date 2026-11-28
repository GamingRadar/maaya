# MAAYA

**Offline-First Personal AI Companion**

MAAYA is a personal AI companion designed to act as a thoughtful second perspective: someone who listens, remembers important ideas and projects, helps organise daily life, and supports reflection.

Its personality is inspired by the collaborative dynamic between Sherlock Holmes and Dr. John Watson: intelligent, observant, thoughtful, curious, supportive, and occasionally challenging.

MAAYA is **not** a generic chatbot, a therapist, or an autonomous decision-maker.

---

## Target Hardware & Runtime Environment

MAAYA is engineered specifically to run entirely on mobile hardware without cloud reliance:

- **Target Device:** Realme 3 Pro (Android 11 / Realme UI 2.0, non-rooted, stock Android).
- **SoC:** Qualcomm Snapdragon 710 (`sdm710`), 8 cores (2x Kryo 360 Gold @ 2.2 GHz + 6x Kryo 360 Silver @ 1.7 GHz).
- **Architecture:** ARM64 / aarch64.
- **Physical Memory:** 6 GB RAM.
- **Storage:** 64 GB onboard storage.
- **AI Inference Engine:** `llama.cpp` packaged via Termux (`llama-cli` v1.0.0).
- **Model:** Gemma 3 1B IT Q4_K_M (`google_gemma-3-1b-it-Q4_K_M.gguf`).
- **Observed Performance:** ~6.8–7.2 tokens/second at 1,024–2,048 context lengths with zero thermal throttling or crashes.

> **Important Architecture Principle:**
> The primary execution environment is the Android phone inside Termux. The development laptop is purely an editor/workstation and is **never** used as an inference host or cloud backend.

---

## Core Capabilities (Roadmap)

- **Configurable Personality:** Natural conversational companion with distinct analytical and supportive traits.
- **Decoupled Memory System:** SQLite-backed persistence independent of language model state.
- **Idea Vault & Project Tracking:** Explicit logging of projects, decisions, ideas, and tasks.
- **Privacy-Guaranteed Reflection:** Optional personal journal with strict user consent gates before storing sensitive reflections.
- **Reminders & Daily Planning:** Lightweight offline scheduling and action items.
- **Local Voice Support:** Native Android Text-to-Speech (TTS) and offline Speech-to-Text (STT).
- **Private Cross-Device Access:** Local network / WireGuard / Tailscale access for laptop-to-phone UI viewing without cloud exposure.

---

## Technology Stack

- **Backend:** Python (Starlette + Uvicorn) bound strictly to `127.0.0.1`.
- **Database:** SQLite (embedded, zero-configuration, robust ACID guarantees).
- **Inference Runtime:** `llama.cpp` (Termux packaged build).
- **Frontend:** Lightweight HTML5, modern CSS, and minimal vanilla JavaScript (no heavy node build steps or large bundle frameworks).
- **Audio/Voice:** Android native subsystem (TTS / speech APIs).

---

## Directory Layout

```text
maaya/
├── README.md              # Project overview, hardware details, workflow
├── ARCHITECTURE.md        # Technical architecture, module contracts, boundaries
├── .gitignore             # Exclusions for Python env, SQLite databases, models
├── requirements.txt       # Minimal, mobile-friendly Python dependencies
├── config.example.toml    # Reference non-secret configuration
├── app/                   # Backend application package
│   ├── __init__.py
│   ├── main.py            # Starlette application entrypoint
│   ├── config.py          # Configuration loader
│   ├── api/               # API route definitions
│   ├── engine/            # Inference engine adapters (subprocess / HTTP)
│   ├── memory/            # SQLite schemas and memory management
│   ├── projects/          # Project tracking and idea vault logic
│   └── services/          # Supporting services (reminders, planning, journal)
├── tests/                 # Unit and contract tests
└── docs/                  # Architecture notes, hardware testing logs, runbooks
```

---

## Development Workflow

1. **Laptop Development:**
   - Author, review, and test code on the laptop.
   - Run unit tests and static validation.
   - Commit and push changes to the private GitHub repository.
2. **Phone Deployment via Termux:**
   - Pull latest commits via `git pull` inside Termux on the phone.
   - Update Python environment if dependencies change (`pip install -r requirements.txt`).
   - Run the local application and verify performance against the phone's CPU and memory constraints.
3. **Model & Data Isolation:**
   - Model files (`*.gguf`) remain stored exclusively in `~/MAAYA/models/` on the phone.
   - Personal databases (`*.db`) remain on the phone and are never tracked in Git.

---

## Getting Started

### Local Development / Linting on Laptop

```bash
# Create and activate virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Copy example configuration
cp config.example.toml config.toml

# Run basic tests
pytest
```

### Running on Android (Termux)

```bash
cd ~/MAAYA
git pull
pip install -r requirements.txt
python -m app.main
```

### Accessing the Web Chat Interface

1. Start the server inside Termux:
   ```bash
   python -m app.main
   ```
2. Open your Android browser (Chrome, Firefox, etc.) on the phone and navigate to:
   ```text
   http://127.0.0.1:8000
   ```
3. **Conversations and Persistence (Phase 5):**
   - Click the hamburger menu icon (top left) to open the **Conversations Drawer**.
   - Create new conversations or switch between previous chats.
   - All conversations, user messages, and model responses are stored locally in SQLite (`data/maaya.db`).
   - Conversations survive browser reloads, server restarts, and phone reboots.
   - Gemma 3 1B automatically receives previous conversation turns (up to the configured `max_history_turns`) for multi-turn dialogue context.
   - Delete conversations deliberately with the trash icon (includes confirmation).

### Database Management & Backup

- **Database Location:** `data/maaya.db` (and SQLite WAL files `data/maaya.db-wal`, `data/maaya.db-shm`).
- **Backup:**
  ```bash
  # Safe backup using SQLite .backup or file copy when server is idle
  mkdir -p backups
  sqlite3 data/maaya.db ".backup 'backups/maaya_backup_$(date +%Y%m%d_%H%M%S).db'"
  ```
- **Restore:**
  ```bash
  # Stop the server, then restore:
  cp backups/your_backup.db data/maaya.db
  ```

### Testing the Chat API via cURL

In another Termux session or local shell:

```bash
# Health check
curl -X GET http://127.0.0.1:8000/health

# Create a conversation
curl -X POST http://127.0.0.1:8000/conversations \
  -H "Content-Type: application/json" \
  -d '{"title": "Test Chat"}'
# Response: {"id": "<conv_id>", "title": "Test Chat", ...}

# List conversations
curl -X GET http://127.0.0.1:8000/conversations

# Send a message into a conversation (with history context)
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Hello MAAYA, introduce yourself briefly.", "conversation_id": "<conv_id>"}'

# Retrieve conversation history
curl -X GET http://127.0.0.1:8000/conversations/<conv_id>

# Delete a conversation
curl -X DELETE http://127.0.0.1:8000/conversations/<conv_id>
```

---

## Memory Subsystem (Stage 6A)

MAAYA's memory foundation is **model-independent**: memories, knowledge, reflections, and procedures are stored in SQLite independently of the LLM inference engine.

### Memory Categories
- **`semantic`**: Facts, user preferences, domain knowledge, world understanding.
- **`episodic`**: Experiences, interactions, events with timestamps.
- **`procedural`**: Habits, workflows, step-by-step instructions.
- **`reflective`**: Thoughts, realizations, identity insights, synthesized observations.

### Epistemic Status & Provenance
- Statuses: `explicitly_stated` (stated by user), `inferred` (deduced by MAAYA), `confirmed` (verified with user), `corrected` (user updated/overwrote).
- Optional confidence rating: float from `0.0` to `1.0`.
- Provenance tracking: `source_conversation_id`, `source_message_id`, `source_description`.
- Branch isolation: `scope` (`shared` vs `branch`) and `branch_id`.

### Memory REST API Endpoints

```bash
# Create a memory
curl -X POST http://127.0.0.1:8000/memories \
  -H "Content-Type: application/json" \
  -d '{
    "category": "semantic",
    "content": "User prefers concise answers",
    "confidence": 0.95,
    "epistemic_status": "explicitly_stated"
  }'

# List memories with optional filtering
curl -X GET "http://127.0.0.1:8000/memories?category=semantic&status=active"

# Retrieve a single memory
curl -X GET http://127.0.0.1:8000/memories/<memory_id>

# Update / correct a memory
curl -X PATCH http://127.0.0.1:8000/memories/<memory_id> \
  -H "Content-Type: application/json" \
  -d '{
    "content": "User prefers concise, code-first answers",
    "confidence": 0.98,
    "epistemic_status": "confirmed",
    "correction_notes": "Clarified during Python discussion"
  }'

# Soft-delete a memory
curl -X DELETE http://127.0.0.1:8000/memories/<memory_id>

# Archive a memory
curl -X POST http://127.0.0.1:8000/memories/<memory_id>/archive

# Hard-delete a memory
curl -X DELETE "http://127.0.0.1:8000/memories/<memory_id>?hard=true"

# Search memories (keyword / branch isolated)
curl -X GET "http://127.0.0.1:8000/memories/search?q=python"

# List durable extraction jobs
curl -X GET http://127.0.0.1:8000/memories/jobs

# Retry a failed extraction job
curl -X POST http://127.0.0.1:8000/memories/jobs/<job_id>/retry

# Get or generate a conversation summary
curl -X GET http://127.0.0.1:8000/memories/summaries/conversation/<conv_id>

# Get or generate the user context summary
curl -X GET http://127.0.0.1:8000/memories/summaries/user_context/user

# Link two memories with a typed relationship
curl -X POST http://127.0.0.1:8000/memories/relationships \
  -H "Content-Type: application/json" \
  -d '{
    "source_memory_id": "<mem1_id>",
    "target_memory_id": "<mem2_id>",
    "relationship_type": "supports",
    "description": "Explains user workflow preference"
  }'

# List relationships
curl -X GET "http://127.0.0.1:8000/memories/relationships?memory_id=<mem1_id>"

# Delete relationship
curl -X DELETE http://127.0.0.1:8000/memories/relationships/<rel_id>
```

---

## Identity & Evolving Personality (Stage 6C)

MAAYA's identity is **model-independent**: her core character, ethics, and companion persona belong to the system, not the underlying language model.

### 1. Stable Core Identity & Values
- **Archetype:** Thoughtful personal companion and executive thinking partner (inspired by the Holmes-Watson analytical and supportive dynamic).
- **Invariant Core Values:** Honesty and intellectual integrity (never fabricate facts or claim unperformed actions), respect for user autonomy, warmth without emotional manipulation, intellectual curiosity, respectful disagreement without sycophancy, discretion, and privacy.
- **Behavioral Boundaries:** Reject artificial jealousy, guilt, or possessiveness; distinguish verified facts from inferences; never end every response formulaically with a question.

### 2. Evolving Personality Profile
Captured in SQLite (`personality_profile` table) on a [0.0, 1.0] scale with versioning and full audit logging (`personality_change_history` table):
- `warmth`, `humour`, `playfulness`, `directness`, `formality`, `conversational_energy`, `emotional_expressiveness`, `intellectual_curiosity`, `initiative`, `familiarity`.
- Historical changes can be inspected and reverted.

### 3. Model-Independent Context Assembler (`app/identity/context_assembler.py`)
Modular prompt assembly combining:
1. Stable Identity & Archetype
2. Foundational Values & Behavioral Boundaries
3. Natural Companion Persona Expressions
4. Evolving Personality Tone Guidance
5. Temporary Session Mood/Posture
6. Decoupled Retrieved User Memories (strictly guarded from overriding identity)
7. Chronological Conversation History

### 4. Identity & Personality REST Endpoints

```bash
# Inspect stable core identity specification
curl -X GET http://127.0.0.1:8000/identity

# Inspect current evolving personality profile
curl -X GET http://127.0.0.1:8000/identity/personality

# Update an evolving personality trait
curl -X PATCH http://127.0.0.1:8000/identity/personality \
  -H "Content-Type: application/json" \
  -d '{
    "trait_name": "directness",
    "new_value": 0.85,
    "reason": "User prefers more concise and candid responses",
    "is_explicit_request": true
  }'

# View personality change audit history
curl -X GET http://127.0.0.1:8000/identity/personality/history

# Revert a personality change
curl -X POST http://127.0.0.1:8000/identity/personality/history/<change_id>/revert
```

---

## Conversational & Emotional Awareness (Stage 6D)

Stage 6D introduces lightweight, sub-millisecond intent and emotional awareness without running expensive or redundant LLM passes.

### 1. Conversational Intent Detection
Recognizes single and multiple intents:
- `greeting`, `sharing_experience`, `direct_question`, `seeking_information`, `exploring_idea`, `seeking_advice`, `venting`, `seeking_support`, `instruction_request`, `planning_commitment`, `reflecting`, `closing`, `ambiguous`.

### 2. Emotional Signal Awareness
Interprets transient emotional cues with uncertainty:
- `excitement`, `happiness`, `sadness`, `frustration`, `anger`, `anxiety`, `uncertainty`, `disappointment`, `fatigue`, `neutral`.
- Transient emotional observations are **never** stored as permanent memories or mistaken for personality changes.

### 3. Response Strategy & "Listen Before Solving"
- **Advice vs. Listening:**
  - `listen_only`: User is venting or expressing frustration. Solicits validation and active listening without unsolicited action lists.
  - `acknowledge`: User is expressing distress. Validates emotional reality before offering practical suggestions.
  - `advise`: Explicit advice requested by user.
  - `explore`: Collaborative brainstorming on ideas.
- **Response Styles:**
  - `minimal`, `listening`, `empathetic`, `conversational`, `informative`, `analytical`, `practical`, `celebratory`, `closing`.
- **Response Depth & Closure Awareness:**
  - Understands when a short answer is enough (`minimal`, `brief`, `normal`, `detailed`, `structured`).
  - Automatically identifies farewells / goodnight closures: provides minimal, warm sign-offs and strictly disables formulaic follow-up questions.





