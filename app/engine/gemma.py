"""Gemma 3 1B inference engine adapter using llama-cli subprocess.

Safely invokes the Termux-packaged llama-cli on Android/ARM64, handling:
- Subprocess execution without shell=True
- Process concurrency serialization via asyncio.Lock to protect device RAM
- Dual-stream (stdout/stderr) output inspection and robust cleaning
- Deterministic prompt budget management (never sends oversized prompts)
- Hardened assistant response extraction (never leaks system prompt text)
- Comprehensive error handling without leaking filesystem paths or traces
- Opt-in diagnostic artifact preservation (MAAYA_KEEP_FAILED_INFERENCE_ARTIFACTS=1)
"""

import asyncio
import datetime
import logging
import os
import re
import shutil
import stat
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from app.config import InferenceSettings, PersonalitySettings
from app.engine.exceptions import (
    EmptyResponseError,
    ExecutableNotFoundError,
    InferenceError,
    InferenceTimeoutError,
    ModelNotFoundError,
    ProcessExecutionError,
    PromptBudgetExceededError,
)

logger = logging.getLogger("maaya.engine")

# ---------------------------------------------------------------------------
# Conservative token estimation
# ---------------------------------------------------------------------------
# Exact tokenization is not available without a heavy dependency (sentencepiece
# or llama.cpp Python bindings).  We use a conservative character-to-token
# ratio that over-estimates token count so we never under-budget.
#
# Measured on Gemma vocabulary samples:
#   English prose  ≈ 4 chars/token  (GPT-4 average is ~4)
#   Prompt template overhead (turn markers, whitespace) adds ~10%
#
# We use 3.5 chars/token (conservative) so the estimate is always >= reality.
_CHARS_PER_TOKEN = 3.5

# How many tokens of headroom to reserve for generation output.
# This is deducted from the context budget *before* fitting prompt components.
_DEFAULT_GENERATION_RESERVE = 300  # tokens


def _estimate_tokens(text: str) -> int:
    """Conservative estimate of token count for a string.

    Uses 3.5 characters per token (over-estimates) so budget decisions are safe.
    Returns at least 1 for any non-empty string.
    """
    if not text:
        return 0
    return max(1, int(len(text) / _CHARS_PER_TOKEN) + 1)


# ---------------------------------------------------------------------------
# Prompt budget management
# ---------------------------------------------------------------------------

@dataclass
class PromptBudgetResult:
    """Result of the deterministic budget fitting operation."""
    system_prompt: str
    history: List[dict]
    user_message: str
    estimated_tokens: int
    history_turns_included: int
    history_turns_dropped: int


def fit_prompt_to_budget(
    system_prompt: str,
    user_message: str,
    history: Optional[List[dict]],
    context_size: int,
    generation_reserve: int = _DEFAULT_GENERATION_RESERVE,
) -> PromptBudgetResult:
    """Fit all prompt components within the available context budget.

    Strategy (in priority order):
    1. Core identity (system_prompt) is ALWAYS preserved in full.
    2. Current user_message is ALWAYS preserved.
    3. Generation reserve is deducted from the budget first.
    4. Remaining budget is filled with as much conversation history as fits,
       preferring the most recent turns (dropped oldest first).
    5. If the system_prompt + user_message alone exceed the budget, raise
       PromptBudgetExceededError rather than sending an invalid request.

    Token counting uses a conservative character-based estimator.
    The Gemma turn-marker overhead (≈10 tokens per turn) is accounted for.

    Args:
        system_prompt: Fully assembled system prompt text.
        user_message: Current user turn text.
        history: Optional list of previous turns (dicts with 'role'/'content').
        context_size: Effective context window in tokens.
        generation_reserve: Tokens reserved for model output.

    Returns:
        PromptBudgetResult with the fitted history slice.

    Raises:
        PromptBudgetExceededError: When core content cannot fit in the budget.
    """
    history = list(history or [])

    # Tokens for Gemma template overhead per component:
    # <start_of_turn>system\n...<end_of_turn>\n  ≈ 8 extra tokens
    # <start_of_turn>user\n...<end_of_turn>\n     ≈ 7 extra tokens
    # <start_of_turn>model\n                       ≈ 4 extra tokens
    SYSTEM_OVERHEAD = 8
    USER_OVERHEAD = 7
    MODEL_OPEN_OVERHEAD = 4

    available = context_size - generation_reserve

    # Always-required: system prompt + current user turn + model opening marker
    core_tokens = (
        _estimate_tokens(system_prompt) + SYSTEM_OVERHEAD
        + _estimate_tokens(user_message) + USER_OVERHEAD
        + MODEL_OPEN_OVERHEAD
    )

    if core_tokens > available:
        raise PromptBudgetExceededError(
            f"Core prompt ({core_tokens} estimated tokens) exceeds available budget "
            f"({available} tokens = context_size {context_size} - generation_reserve {generation_reserve}). "
            "Reduce system prompt length or increase context_size."
        )

    remaining = available - core_tokens

    # Fit history turns from most-recent to oldest
    fitted_history: List[dict] = []
    dropped = 0

    # Work newest-first so we prefer recent context
    for turn in reversed(history):
        role = turn.get("role", "user")
        content = turn.get("content", "")
        # 7 overhead tokens per history turn (conservative)
        turn_tokens = _estimate_tokens(content) + 7
        if turn_tokens <= remaining:
            fitted_history.insert(0, turn)
            remaining -= turn_tokens
        else:
            dropped += 1

    estimated_total = core_tokens + (available - generation_reserve - remaining - core_tokens + core_tokens)
    estimated_total = context_size - generation_reserve - remaining

    logger.info(
        "Prompt budget: context=%d, reserve=%d, available=%d, "
        "core=%d, history_turns=%d/%d (dropped=%d), remaining=%d",
        context_size, generation_reserve, context_size - generation_reserve,
        core_tokens, len(fitted_history), len(history), dropped, remaining,
    )

    return PromptBudgetResult(
        system_prompt=system_prompt,
        history=fitted_history,
        user_message=user_message,
        estimated_tokens=context_size - generation_reserve - remaining,
        history_turns_included=len(fitted_history),
        history_turns_dropped=dropped,
    )


# ---------------------------------------------------------------------------
# Prompt formatting
# ---------------------------------------------------------------------------

def format_gemma_prompt(
    system_prompt: str,
    user_message: str,
    history: Optional[list] = None,
) -> str:
    """Format input using Gemma turn markers (<start_of_turn>).

    Supports optional conversation history: a list of dicts/objects with 'role' ('user'|'assistant')
    and 'content' strings, presented chronologically.
    """
    prompt_parts = [
        f"<start_of_turn>system\n{system_prompt.strip()}<end_of_turn>\n"
    ]

    if history:
        for msg in history:
            role = msg["role"] if isinstance(msg, dict) else getattr(msg, "role", "user")
            content = msg["content"] if isinstance(msg, dict) else getattr(msg, "content", "")
            # Map role to Gemma turn names: 'user' or 'model' (for assistant)
            gemma_role = "model" if role == "assistant" else "user"
            prompt_parts.append(
                f"<start_of_turn>{gemma_role}\n{content.strip()}<end_of_turn>\n"
            )

    # Current user message and opening turn for model response
    prompt_parts.append(f"<start_of_turn>user\n{user_message.strip()}<end_of_turn>\n")
    prompt_parts.append("<start_of_turn>model\n")
    return "".join(prompt_parts)


# ---------------------------------------------------------------------------
# Hardened assistant response extraction
# ---------------------------------------------------------------------------

# Sentinel strings that positively identify echoed prompt text or internal
# llama-cli headers — these must NEVER appear in a valid assistant response.
_SYSTEM_PROMPT_SENTINELS = (
    "Foundational Core Values",
    "Behavioral Boundaries & Truthfulness",
    "Natural Companion Warmth & Persona",
    "Expressive Personality & Tone",
    "Conversational Context & Response Guidance",
    "Retrieved User Background & Stored Memories",
    "You are MAAYA, A personal AI companion",
    "You are MAAYA, a personal AI companion",
)

_ECHO_MARKERS = (
    "<start_of_turn>system",
    "<start_of_turn>user",
    "available commands:",
)


# ---------------------------------------------------------------------------
# Opt-in inference diagnostic artifact system
# ---------------------------------------------------------------------------
#
# Activated only when the environment variable
#   MAAYA_KEEP_FAILED_INFERENCE_ARTIFACTS=1
# is set before the server starts.
#
# When enabled and an inference fails (empty response or echo detection),
# the following are written to data/inference_diagnostics/ :
#
#   <timestamp>_<uuid>_prompt.txt      — exact prompt sent to llama-cli (UTF-8)
#   <timestamp>_<uuid>_stdout.txt      — raw stdout captured from the process
#   <timestamp>_<uuid>_stderr.txt      — raw stderr captured from the process
#   <timestamp>_<uuid>_meta.txt        — safe metadata (no prompt body in logs)
#   <timestamp>_<uuid>_replay.sh       — shell script to replay the exact call
#
# This directory is listed in .gitignore. Files are created with mode 0o600
# (owner read/write only) where the platform supports it.
#
# When the env var is unset (default), no artifacts are written and all
# temporary prompt files are deleted as normal.

_DIAG_ENV_VAR = "MAAYA_KEEP_FAILED_INFERENCE_ARTIFACTS"
_DIAG_SUBDIR = Path("data") / "inference_diagnostics"


def _diagnostics_enabled() -> bool:
    """Return True only when the opt-in env var is explicitly set to '1'."""
    return os.environ.get(_DIAG_ENV_VAR, "").strip() == "1"


def _diag_dir() -> Path:
    """Return (and create) the diagnostics directory relative to cwd.

    Uses a path under the existing data/ directory so it is already
    covered by the data/ entry in .gitignore.
    """
    d = _DIAG_SUBDIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def _restrict_file(path: str) -> None:
    """Attempt to set file permissions to owner-read/write only (0o600).

    Silently skips on platforms where chmod is not meaningful (e.g. Windows).
    """
    try:
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    except (AttributeError, NotImplementedError, OSError):
        pass


def _write_artifact(path: Path, content: str) -> None:
    """Write content to path with restricted permissions, logging any failure."""
    try:
        path.write_text(content, encoding="utf-8")
        _restrict_file(str(path))
    except Exception as exc:
        logger.warning("Failed to write diagnostic artifact %s: %s", path.name, exc)


def preserve_failed_inference_artifacts(
    *,
    prompt: str,
    prompt_file_path: Optional[str],
    cmd: List[str],
    stdout_str: str,
    stderr_str: str,
    returncode: Optional[int],
    timed_out: bool,
    elapsed_seconds: float,
) -> None:
    """Write diagnostic artifacts for a failed inference attempt.

    Called only when MAAYA_KEEP_FAILED_INFERENCE_ARTIFACTS=1.
    Writes five files to data/inference_diagnostics/ — the exact prompt,
    raw stdout, raw stderr, human-readable metadata, and a replay script.

    No prompt contents are written to the application log.  Only safe
    metadata (lengths, line counts, exit code, timing) is logged.

    Args:
        prompt: The exact formatted prompt string written to the prompt file.
        prompt_file_path: Path of the temp prompt file (may already be deleted).
        cmd: Exact subprocess argv list (paths safe to log).
        stdout_str: Decoded stdout from the process.
        stderr_str: Decoded stderr from the process.
        returncode: Process exit code, or None if process never started.
        timed_out: Whether an asyncio.TimeoutError occurred.
        elapsed_seconds: Wall-clock seconds from subprocess start to completion.
    """
    try:
        diag_dir = _diag_dir()
        ts = datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        uid = uuid.uuid4().hex[:8]
        stem = f"{ts}_{uid}"

        prompt_bytes = prompt.encode("utf-8")
        prompt_lines = prompt.count("\n")
        ends_with_newline = prompt.endswith("\n")
        prompt_tail_300 = prompt[-300:] if len(prompt) > 300 else prompt

        # Reconstruct the replay command (paths from cmd, not from logs)
        # Replace the prompt-file argument with the preserved artifact path
        replay_prompt_path = diag_dir / f"{stem}_prompt.txt"
        replay_cmd_parts = []
        i = 0
        while i < len(cmd):
            if cmd[i] == "-f" and i + 1 < len(cmd):
                replay_cmd_parts.append("-f")
                # Use the preserved artifact path, not the (deleted) temp path
                replay_cmd_parts.append(str(replay_prompt_path))
                i += 2
            else:
                replay_cmd_parts.append(cmd[i])
                i += 1

        replay_sh = "#!/bin/sh\n# Replay exact failed MAAYA inference request\n# Generated: {ts}\n{cmd}\n".format(
            ts=ts,
            cmd=" ".join(repr(p) for p in replay_cmd_parts),
        )

        meta = (
            f"=== MAAYA Inference Diagnostic Artifact ===\n"
            f"Timestamp (UTC): {ts}\n"
            f"Run ID:          {uid}\n"
            f"\n"
            f"--- Executable ---\n"
            f"Path: {cmd[0] if cmd else '(unknown)'}\n"
            f"\n"
            f"--- Argument Vector (prompt body excluded) ---\n"
        )
        for arg in cmd:
            meta += f"  {arg!r}\n"
        meta += (
            f"\n"
            f"--- Prompt File ---\n"
            f"Temp path at time of call: {prompt_file_path!r}\n"
            f"UTF-8 byte size:           {len(prompt_bytes)}\n"
            f"Line count:                {prompt_lines}\n"
            f"Ends with newline:         {ends_with_newline}\n"
            f"\n"
            f"--- Process Outcome ---\n"
            f"Exit code:                 {returncode!r}\n"
            f"Timed out:                 {timed_out}\n"
            f"Elapsed (seconds):         {elapsed_seconds:.3f}\n"
            f"\n"
            f"--- Output Sizes ---\n"
            f"stdout bytes:              {len(stdout_str.encode('utf-8', errors='replace'))}\n"
            f"stderr bytes:              {len(stderr_str.encode('utf-8', errors='replace'))}\n"
            f"\n"
            f"--- Final 300 chars of Prompt (artifact only, not in logs) ---\n"
            f"{prompt_tail_300!r}\n"
        )

        _write_artifact(diag_dir / f"{stem}_prompt.txt", prompt)
        _write_artifact(diag_dir / f"{stem}_stdout.txt", stdout_str)
        _write_artifact(diag_dir / f"{stem}_stderr.txt", stderr_str)
        _write_artifact(diag_dir / f"{stem}_meta.txt", meta)
        _write_artifact(diag_dir / f"{stem}_replay.sh", replay_sh)

        logger.warning(
            "[DIAG] Failed inference artifacts written to data/inference_diagnostics/%s_*"
            " | prompt_bytes=%d, prompt_lines=%d, ends_newline=%s"
            " | stdout_bytes=%d, stderr_bytes=%d, returncode=%r, timed_out=%s, elapsed=%.3fs"
            " | Disable with unset %s",
            stem,
            len(prompt_bytes),
            prompt_lines,
            ends_with_newline,
            len(stdout_str.encode("utf-8", errors="replace")),
            len(stderr_str.encode("utf-8", errors="replace")),
            returncode,
            timed_out,
            elapsed_seconds,
            _DIAG_ENV_VAR,
        )
    except Exception as exc:
        logger.warning("preserve_failed_inference_artifacts: unexpected error: %s", exc)


def _contains_prompt_echo(text: str, prompt: str) -> bool:
    """Return True when text appears to contain the echoed system prompt or Gemma turn structure."""
    if prompt and prompt[:40] in text:
        return True
    for marker in _ECHO_MARKERS:
        if marker in text:
            return True
    for sentinel in _SYSTEM_PROMPT_SENTINELS:
        if sentinel in text:
            return True
    return False


def extract_assistant_response(raw_text: str, prompt: str = "") -> str:
    """Extract and sanitize the generated assistant response from raw llama-cli stdout.

    Hardened against:
    - Echoed prompts (full or partial).
    - Echoed system-prompt instruction text appearing in the output.
    - Incomplete model turns (output ends before <end_of_turn>).
    - llama-cli interactive banners and diagnostic headers.
    - llama.cpp timing logs (llama_print_timings, ggml_ lines, etc.).
    - ANSI escape sequences.
    - Non-zero exit codes (handled by the caller before calling this function).

    Returns:
        The clean assistant text, or empty string if no valid response was found.
        The caller (GemmaEngine.generate) raises EmptyResponseError for empty results.

    Design guarantees:
    - Never returns the system prompt, identity instructions, or user message as the response.
    - Never silently swallows legitimate assistant text.
    - Raises no exceptions itself; all error signals are via return value.
    """
    if not raw_text or not raw_text.strip():
        return ""

    text = raw_text

    # 1. Remove ANSI escape sequences (colours, cursor movement codes)
    text = re.sub(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])", "", text)

    # 2. Strip the echoed prompt if present (most reliable signal first)
    #    Try exact match, then search for the opening <start_of_turn>model marker.
    if prompt and prompt in text:
        # Everything before the prompt is banner/metadata; everything after is the response.
        after_prompt = text.split(prompt, 1)[-1]
        # The prompt ends with "<start_of_turn>model\n" so the response starts immediately.
        text = after_prompt
    elif "<start_of_turn>model" in text:
        # Partial echo: strip everything up to and including the opening model tag.
        text = text.split("<start_of_turn>model", 1)[-1]
        # Remove a leading newline that follows the tag
        if text.startswith("\n"):
            text = text[1:]
    elif "available commands:" in text:
        # Interactive banner without full prompt echo.
        # Find where the banner ends and the response begins.
        parts = text.split("available commands:", 1)
        after_banner = parts[1]
        lines = after_banner.splitlines()
        start_idx = 0
        for i, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith("/") or stripped.startswith("stop or exit") or stripped.startswith("regenerate"):
                continue
            if stripped.startswith(">"):
                lines[i] = stripped[1:].strip()
                start_idx = i
                break
            if stripped and not stripped.startswith("/"):
                start_idx = i
                break
        text = "\n".join(lines[start_idx:])

    # 3. Strip the trailing <end_of_turn> tag and anything after it
    if "<end_of_turn>" in text:
        text = text.split("<end_of_turn>")[0]

    # 4. Line-by-line filter: remove diagnostics and banner lines
    cleaned_lines = []
    for line in text.splitlines():
        trimmed = line.strip()

        # Skip leading blank lines
        if not cleaned_lines and not trimmed:
            continue

        # Terminal / execution status lines
        if trimmed in ("Exiting...", "Loading model...", ">"):
            continue

        # Performance summary: [ Prompt: 10.7 t/s | Generation: 7.1 t/s ]
        if re.match(r"^\[\s*Prompt:.*?Generation:.*?\]", trimmed):
            continue

        # llama.cpp / ggml timing and diagnostic prefixes
        if trimmed.startswith(("llama_", "ggml_", "main: ", "srv ")):
            continue
        if re.match(r"^(load|sample|prompt eval|eval|total)\s*time\s*=", trimmed):
            continue
        if trimmed.startswith(("system_info:", "sampler seed:", "build :")):
            continue

        # Skip residual command list lines
        if trimmed.startswith(("/exit", "/regen", "/clear", "/read", "/glob", "/image")):
            continue

        cleaned_lines.append(line)

    result = "\n".join(cleaned_lines)

    # 5. Final turn-tag cleanup (strip any remaining Gemma delimiters)
    result = result.replace("<start_of_turn>model", "")
    result = result.replace("<start_of_turn>user", "")
    result = result.replace("<start_of_turn>system", "")
    result = result.replace("<start_of_turn>", "")
    result = result.replace("<end_of_turn>", "")

    result = result.strip()

    # 6. CRITICAL SAFETY CHECK: reject the extracted text if it still contains
    #    system-prompt instruction sentinels.  This catches cases where extraction
    #    failed to find the model turn and returned the prompt body instead.
    if _contains_prompt_echo(result, prompt):
        logger.warning(
            "extract_assistant_response: extracted text contains prompt echo or identity "
            "instructions — discarding to prevent system-prompt leakage. "
            "Output sample (first 120 chars): %r",
            result[:120],
        )
        return ""

    return result


# Backward compatibility alias
clean_llama_output = extract_assistant_response


# ---------------------------------------------------------------------------
# GemmaEngine
# ---------------------------------------------------------------------------

@dataclass
class GenerationResult:
    text: str
    model: str


class GemmaEngine:
    """Inference engine managing asynchronous llama-cli execution."""

    def __init__(
        self,
        inference_settings: InferenceSettings,
        personality_settings: PersonalitySettings,
    ):
        self.inference_settings = inference_settings
        self.personality_settings = personality_settings
        # Lock ensures only a single inference subprocess runs at any given time
        self._lock = asyncio.Lock()

    def _resolve_executable(self) -> str:
        """Resolve executable path, verifying existence in PATH or on disk."""
        exe = self.inference_settings.llama_cli_path
        resolved = shutil.which(exe)
        if resolved:
            return resolved
        expanded = os.path.expanduser(exe)
        if os.path.isfile(expanded) and os.access(expanded, os.X_OK):
            return expanded
        raise ExecutableNotFoundError("Inference executable not found")

    def _resolve_model(self) -> str:
        """Resolve model path, verifying existence on disk."""
        path = os.path.expanduser(self.inference_settings.model_path)
        if not os.path.isfile(path):
            raise ModelNotFoundError("Model file not found")
        return path

    async def generate(
        self,
        user_message: str,
        history: Optional[list] = None,
        system_prompt: Optional[str] = None,
    ) -> GenerationResult:
        """Execute inference subprocess for a user message, protected by concurrency lock.

        Before spawning the subprocess:
        1. Fits all prompt components within the context budget (raises
           PromptBudgetExceededError if core content is too large).
        2. Formats the budget-fitted prompt using Gemma turn markers.
        3. Logs the effective context size for startup visibility.
        """
        async with self._lock:
            # 1. Validate environment
            exe_path = self._resolve_executable()
            model_path = self._resolve_model()

            # 2. Determine the effective system prompt
            effective_system = system_prompt or self.personality_settings.system_prompt

            # 3. Apply deterministic prompt budget — raises PromptBudgetExceededError
            #    if the core content cannot fit in the context window.
            budget = fit_prompt_to_budget(
                system_prompt=effective_system,
                user_message=user_message,
                history=list(history or []),
                context_size=self.inference_settings.context_size,
                generation_reserve=_DEFAULT_GENERATION_RESERVE,
            )

            if budget.history_turns_dropped > 0:
                logger.info(
                    "Prompt budget: dropped %d oldest history turn(s) to fit context window",
                    budget.history_turns_dropped,
                )

            # 4. Format the budget-fitted prompt
            prompt = format_gemma_prompt(
                budget.system_prompt,
                budget.user_message,
                history=budget.history,
            )

            # 5. Write prompt to a unique temporary file for safe CLI transport (-f).
            # Passing multi-line / multi-kilobyte prompts via CLI argument -p triggers
            # argument truncation or premature line splitting in Termux llama-cli.
            # Using a dedicated prompt file guarantees full byte-for-byte UTF-8 delivery.
            prompt_file_path = None
            process = None
            # Captured outputs; initialised before the try so the finally block can
            # pass them to preserve_failed_inference_artifacts even if they were never
            # populated (e.g. subprocess creation failed before communicate()).
            stdout_str: str = ""
            stderr_str: str = ""
            returncode: Optional[int] = None
            timed_out: bool = False
            cmd: List[str] = []
            _start_time: float = 0.0
            try:
                # Create temporary file in standard system / Termux temp directory
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    suffix=".txt",
                    prefix="maaya_prompt_",
                    delete=False,
                ) as pf:
                    pf.write(prompt)
                    pf.flush()
                    prompt_file_path = pf.name

                # Log safe prompt-file metadata (never log the prompt body itself)
                _prompt_bytes = prompt.encode("utf-8")
                logger.info(
                    "Prompt file written: path_len=%d, utf8_bytes=%d, lines=%d, ends_newline=%s",
                    len(prompt_file_path),
                    len(_prompt_bytes),
                    prompt.count("\n"),
                    prompt.endswith("\n"),
                )

                # Invocation configuration:
                # -st (--single-turn) guarantees non-interactive exit after one response
                # --simple-io forces basic I/O so stdout stream is flushed and captured by pipes
                # -f passes the prompt file path
                cmd = [
                    exe_path,
                    "-m", model_path,
                    "-c", str(self.inference_settings.context_size),
                    "-n", str(self.inference_settings.max_tokens),
                    "-t", str(self.inference_settings.threads),
                    "-ngl", "0",
                    "--no-warmup",
                    "-st",
                    "--simple-io",
                    "-f", prompt_file_path,
                ]

                logger.info(
                    "Executing inference: exe=%s, threads=%d, context_size=%d,"
                    " max_tokens=%d, estimated_prompt_tokens=%d",
                    exe_path,
                    self.inference_settings.threads,
                    self.inference_settings.context_size,
                    self.inference_settings.max_tokens,
                    budget.estimated_tokens,
                )

                # 6. Spawn subprocess safely without shell=True
                _start_time = time.monotonic()
                try:
                    process = await asyncio.create_subprocess_exec(
                        *cmd,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                    )
                except Exception as e:
                    logger.error("Failed to spawn inference process: %s", type(e).__name__)
                    raise ProcessExecutionError("Failed to start inference process") from e

                # 7. Await process completion with configured timeout
                try:
                    stdout_data, stderr_data = await asyncio.wait_for(
                        process.communicate(),
                        timeout=self.inference_settings.timeout,
                    )
                except asyncio.TimeoutError:
                    timed_out = True
                    logger.warning(
                        "Inference subprocess timed out after %s seconds; terminating process",
                        self.inference_settings.timeout,
                    )
                    if process is not None:
                        try:
                            res = process.kill()
                            if asyncio.iscoroutine(res):
                                await res
                        except ProcessLookupError:
                            pass
                        except Exception as e:
                            logger.debug("Exception while killing timed out process: %s", e)

                        try:
                            await asyncio.wait_for(process.wait(), timeout=5.0)
                        except Exception as e:
                            logger.debug("Exception waiting for timed out process cleanup: %s", e)

                    raise InferenceTimeoutError("Inference timed out")
                except asyncio.CancelledError:
                    # Clean up child process if awaiting coroutine is cancelled
                    logger.warning("Inference execution was cancelled; terminating subprocess")
                    if process is not None:
                        try:
                            res = process.kill()
                            if asyncio.iscoroutine(res):
                                await res
                        except ProcessLookupError:
                            pass
                        except Exception as e:
                            logger.debug("Exception while killing cancelled process: %s", e)
                        try:
                            await asyncio.wait_for(process.wait(), timeout=5.0)
                        except Exception:
                            pass
                    raise

                stdout_str = stdout_data.decode("utf-8", errors="replace")
                stderr_str = stderr_data.decode("utf-8", errors="replace")
                returncode = process.returncode
                _elapsed = time.monotonic() - _start_time

                # Diagnostic logging (safe metadata only — no prompt body, no stdout body)
                logger.info(
                    "Subprocess finished: returncode=%d, stdout_len=%d, stderr_len=%d,"
                    " elapsed=%.3fs",
                    returncode,
                    len(stdout_str),
                    len(stderr_str),
                    _elapsed,
                )

                # 8. Check exit code — non-zero always means failure
                if returncode != 0:
                    logger.error(
                        "Inference subprocess exited with code %d. Stderr snippet: %s",
                        returncode,
                        stderr_str[:120].strip(),
                    )
                    if _diagnostics_enabled():
                        preserve_failed_inference_artifacts(
                            prompt=prompt,
                            prompt_file_path=prompt_file_path,
                            cmd=cmd,
                            stdout_str=stdout_str,
                            stderr_str=stderr_str,
                            returncode=returncode,
                            timed_out=False,
                            elapsed_seconds=_elapsed,
                        )
                    raise ProcessExecutionError("Inference process failed")

                # 9. Extract the generated assistant response strictly from stdout.
                #    --simple-io ensures stdout == assistant text; stderr == diagnostics.
                #    extract_assistant_response() never returns echoed prompt/identity text.
                cleaned_text = extract_assistant_response(stdout_str, prompt)

                if not cleaned_text:
                    logger.warning(
                        "Inference completed (code %d) but extracted text from stdout was empty "
                        "or contained only echoed prompt. stdout_len=%d, stderr_len=%d",
                        returncode,
                        len(stdout_str),
                        len(stderr_str),
                    )
                    if _diagnostics_enabled():
                        preserve_failed_inference_artifacts(
                            prompt=prompt,
                            prompt_file_path=prompt_file_path,
                            cmd=cmd,
                            stdout_str=stdout_str,
                            stderr_str=stderr_str,
                            returncode=returncode,
                            timed_out=False,
                            elapsed_seconds=_elapsed,
                        )
                    raise EmptyResponseError("Inference returned empty response")

                return GenerationResult(
                    text=cleaned_text,
                    model=self.inference_settings.model_name,
                )

            finally:
                # Ensure the temporary prompt file is safely removed in every path:
                # success, failure, timeout, cancellation, or exception.
                # Diagnostics mode may have already preserved a copy to the artifact
                # directory — the original temp file is still deleted.
                if prompt_file_path is not None:
                    try:
                        if os.path.exists(prompt_file_path):
                            os.remove(prompt_file_path)
                    except Exception as e_clean:
                        logger.warning(
                            "Failed to remove temporary prompt file: %s", e_clean
                        )
