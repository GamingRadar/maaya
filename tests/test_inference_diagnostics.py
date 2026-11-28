"""Tests for the opt-in inference diagnostic artifact system.

Covers:
  D1.  Diagnostics are DISABLED by default (env var absent).
  D2.  Diagnostics produce all five artifact files on a failed empty-response inference.
  D3.  Artifact filenames are unique across concurrent calls.
  D4.  A SUCCESSFUL inference does NOT write diagnostic artifacts.
  D5.  Diagnostics produce artifacts on a non-zero exit-code failure.
  D6.  Prompt body is NOT written to ordinary application logs.
  D7.  Existing cleanup behaviour: prompt temp file removed on success.
  D8.  Existing cleanup behaviour: prompt temp file removed on failure.
  D9.  Existing cancellation behaviour: prompt temp file removed on CancelledError.
  D10. Diagnostic artifact contains required metadata fields.
  D11. Diagnostic replay script contains the executable path and -f flag.
  D12. preserve_failed_inference_artifacts is safe to call even when dir creation fails.

All tests use mocked subprocesses — no physical device or model required.
Async tests use asyncio.run() to avoid Windows/anyio event-loop issues.
"""

import asyncio
import logging
import os
import stat
import tempfile
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.config import InferenceSettings, PersonalitySettings
from app.engine.exceptions import (
    EmptyResponseError,
    InferenceTimeoutError,
    ProcessExecutionError,
)
from app.engine.gemma import (
    GemmaEngine,
    _DIAG_ENV_VAR,
    _diagnostics_enabled,
    preserve_failed_inference_artifacts,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_engine(tmp_path: Path, context_size: int = 2048, timeout: float = 10.0) -> GemmaEngine:
    dummy_model = tmp_path / "model.gguf"
    dummy_model.write_text("dummy")
    inf_cfg = InferenceSettings(
        llama_cli_path="llama-cli",
        model_path=str(dummy_model),
        context_size=context_size,
        max_tokens=64,
        timeout=timeout,
    )
    return GemmaEngine(inf_cfg, PersonalitySettings())


def _run(coro):
    return asyncio.run(coro)


def _make_success_proc(stdout: bytes, stderr: bytes = b"") -> AsyncMock:
    proc = AsyncMock()
    proc.returncode = 0
    proc.communicate = AsyncMock(return_value=(stdout, stderr))
    return proc


def _make_fail_proc(returncode: int = 1, stderr: bytes = b"error") -> AsyncMock:
    proc = AsyncMock()
    proc.returncode = returncode
    proc.communicate = AsyncMock(return_value=(b"", stderr))
    return proc


# ---------------------------------------------------------------------------
# D1. Diagnostics disabled by default
# ---------------------------------------------------------------------------

class TestDiagnosticsDisabledByDefault:

    def test_env_var_absent_means_disabled(self, monkeypatch):
        monkeypatch.delenv(_DIAG_ENV_VAR, raising=False)
        assert _diagnostics_enabled() is False

    def test_env_var_set_to_zero_means_disabled(self, monkeypatch):
        monkeypatch.setenv(_DIAG_ENV_VAR, "0")
        assert _diagnostics_enabled() is False

    def test_env_var_set_to_empty_means_disabled(self, monkeypatch):
        monkeypatch.setenv(_DIAG_ENV_VAR, "")
        assert _diagnostics_enabled() is False

    def test_env_var_set_to_one_means_enabled(self, monkeypatch):
        monkeypatch.setenv(_DIAG_ENV_VAR, "1")
        assert _diagnostics_enabled() is True

    def test_env_var_set_to_one_with_whitespace_means_enabled(self, monkeypatch):
        monkeypatch.setenv(_DIAG_ENV_VAR, "  1  ")
        assert _diagnostics_enabled() is True

    def test_no_artifacts_written_on_failed_inference_when_disabled(self, tmp_path, monkeypatch):
        """With diagnostics off, a failed inference produces no artifact files."""
        monkeypatch.delenv(_DIAG_ENV_VAR, raising=False)
        engine = _make_engine(tmp_path)
        # stdout echoes the system prompt — sentinel fires, EmptyResponseError raised
        sentinel_stdout = b"You are MAAYA, A personal AI companion designed to act as a thoughtful second perspective...\n"
        proc = _make_success_proc(sentinel_stdout)

        diag_dir = tmp_path / "data" / "inference_diagnostics"

        with patch("shutil.which", return_value="/mock/llama-cli"):
            with patch("asyncio.create_subprocess_exec", return_value=proc):
                with patch("app.engine.gemma._DIAG_SUBDIR", diag_dir):
                    with pytest.raises(EmptyResponseError):
                        _run(engine.generate("Hi Maaya"))

        # No diagnostic directory should have been created
        assert not diag_dir.exists() or list(diag_dir.iterdir()) == []


# ---------------------------------------------------------------------------
# D2. All five artifact files written on empty-response failure when enabled
# ---------------------------------------------------------------------------

class TestArtifactsOnEmptyResponseFailure:

    def test_five_artifacts_written_on_sentinel_triggered_failure(self, tmp_path, monkeypatch):
        monkeypatch.setenv(_DIAG_ENV_VAR, "1")
        engine = _make_engine(tmp_path)
        sentinel_stdout = (
            b"You are MAAYA, A personal AI companion designed to act as a thoughtful "
            b"second perspective...\nFoundational Core Values\n"
        )
        proc = _make_success_proc(sentinel_stdout)
        diag_dir = tmp_path / "data" / "inference_diagnostics"

        with patch("shutil.which", return_value="/mock/llama-cli"):
            with patch("asyncio.create_subprocess_exec", return_value=proc):
                with patch("app.engine.gemma._DIAG_SUBDIR", diag_dir):
                    with pytest.raises(EmptyResponseError):
                        _run(engine.generate("Hi"))

        files = list(diag_dir.iterdir())
        suffixes = {f.name.split("_", 2)[-1] for f in files}
        assert any(s.endswith("_prompt.txt") for s in {f.name for f in files}), \
            f"prompt.txt missing; files={[f.name for f in files]}"
        assert any(s.endswith("_stdout.txt") for s in {f.name for f in files})
        assert any(s.endswith("_stderr.txt") for s in {f.name for f in files})
        assert any(s.endswith("_meta.txt") for s in {f.name for f in files})
        assert any(s.endswith("_replay.sh") for s in {f.name for f in files})
        assert len(files) == 5

    def test_prompt_artifact_contains_exact_prompt(self, tmp_path, monkeypatch):
        monkeypatch.setenv(_DIAG_ENV_VAR, "1")
        engine = _make_engine(tmp_path)
        sentinel_stdout = b"You are MAAYA, A personal AI companion designed to act as a thoughtful second perspective...\n"
        proc = _make_success_proc(sentinel_stdout)
        diag_dir = tmp_path / "data" / "inference_diagnostics"

        with patch("shutil.which", return_value="/mock/llama-cli"):
            with patch("asyncio.create_subprocess_exec", return_value=proc):
                with patch("app.engine.gemma._DIAG_SUBDIR", diag_dir):
                    with pytest.raises(EmptyResponseError):
                        _run(engine.generate("unique-user-message-xyz"))

        prompt_files = [f for f in diag_dir.iterdir() if f.name.endswith("_prompt.txt")]
        assert len(prompt_files) == 1
        content = prompt_files[0].read_text(encoding="utf-8")
        assert "unique-user-message-xyz" in content
        assert "<start_of_turn>model\n" in content

    def test_stdout_artifact_contains_raw_stdout(self, tmp_path, monkeypatch):
        monkeypatch.setenv(_DIAG_ENV_VAR, "1")
        engine = _make_engine(tmp_path)
        raw_stdout = b"You are MAAYA, A personal AI companion designed to act as a thoughtful second perspective...\n"
        proc = _make_success_proc(raw_stdout)
        diag_dir = tmp_path / "data" / "inference_diagnostics"

        with patch("shutil.which", return_value="/mock/llama-cli"):
            with patch("asyncio.create_subprocess_exec", return_value=proc):
                with patch("app.engine.gemma._DIAG_SUBDIR", diag_dir):
                    with pytest.raises(EmptyResponseError):
                        _run(engine.generate("Hi"))

        stdout_files = [f for f in diag_dir.iterdir() if f.name.endswith("_stdout.txt")]
        assert len(stdout_files) == 1
        content = stdout_files[0].read_text(encoding="utf-8")
        assert "You are MAAYA" in content

    def test_meta_artifact_contains_required_metadata_fields(self, tmp_path, monkeypatch):
        monkeypatch.setenv(_DIAG_ENV_VAR, "1")
        engine = _make_engine(tmp_path)
        raw_stdout = b"You are MAAYA, A personal AI companion designed to act as a thoughtful second perspective...\n"
        proc = _make_success_proc(raw_stdout, b"ggml info\n")
        diag_dir = tmp_path / "data" / "inference_diagnostics"

        with patch("shutil.which", return_value="/mock/llama-cli"):
            with patch("asyncio.create_subprocess_exec", return_value=proc):
                with patch("app.engine.gemma._DIAG_SUBDIR", diag_dir):
                    with pytest.raises(EmptyResponseError):
                        _run(engine.generate("test meta"))

        meta_files = [f for f in diag_dir.iterdir() if f.name.endswith("_meta.txt")]
        assert len(meta_files) == 1
        meta = meta_files[0].read_text(encoding="utf-8")
        assert "UTF-8 byte size" in meta
        assert "Line count" in meta
        assert "Ends with newline" in meta
        assert "Exit code" in meta
        assert "stdout bytes" in meta
        assert "stderr bytes" in meta
        assert "Elapsed" in meta
        assert "Timed out" in meta
        # Final 300 chars of prompt must be in meta, not in ordinary logs
        assert "Final 300 chars of Prompt" in meta

    def test_replay_script_contains_executable_and_f_flag(self, tmp_path, monkeypatch):
        monkeypatch.setenv(_DIAG_ENV_VAR, "1")
        engine = _make_engine(tmp_path)
        raw_stdout = b"You are MAAYA, A personal AI companion designed to act as a thoughtful second perspective...\n"
        proc = _make_success_proc(raw_stdout)
        diag_dir = tmp_path / "data" / "inference_diagnostics"

        with patch("shutil.which", return_value="/data/data/com.termux/files/usr/bin/llama-cli"):
            with patch("asyncio.create_subprocess_exec", return_value=proc):
                with patch("app.engine.gemma._DIAG_SUBDIR", diag_dir):
                    with pytest.raises(EmptyResponseError):
                        _run(engine.generate("replay test"))

        replay_files = [f for f in diag_dir.iterdir() if f.name.endswith("_replay.sh")]
        assert len(replay_files) == 1
        replay = replay_files[0].read_text(encoding="utf-8")
        assert "llama-cli" in replay
        assert "-f" in replay
        assert "-c" in replay
        assert "-n" in replay
        # Must reference the preserved prompt artifact, not the deleted temp path
        assert "_prompt.txt" in replay


# ---------------------------------------------------------------------------
# D3. Artifact filenames are unique
# ---------------------------------------------------------------------------

class TestArtifactFilenameUniqueness:

    def test_sequential_failures_produce_distinct_artifact_sets(self, tmp_path, monkeypatch):
        monkeypatch.setenv(_DIAG_ENV_VAR, "1")
        engine = _make_engine(tmp_path)
        sentinel_stdout = b"You are MAAYA, A personal AI companion designed to act as a thoughtful second perspective...\n"
        diag_dir = tmp_path / "data" / "inference_diagnostics"

        for _ in range(3):
            proc = _make_success_proc(sentinel_stdout)
            with patch("shutil.which", return_value="/mock/llama-cli"):
                with patch("asyncio.create_subprocess_exec", return_value=proc):
                    with patch("app.engine.gemma._DIAG_SUBDIR", diag_dir):
                        with pytest.raises(EmptyResponseError):
                            _run(engine.generate("Hi"))

        all_files = list(diag_dir.iterdir())
        # 3 failures × 5 artifacts = 15 files
        assert len(all_files) == 15
        stems = {f.name.rsplit("_", 1)[0] for f in all_files}
        # Each failure run has a unique stem (timestamp + uuid)
        assert len(stems) >= 3, f"Expected at least 3 unique stems, got: {stems}"


# ---------------------------------------------------------------------------
# D4. Successful inference does NOT produce artifacts
# ---------------------------------------------------------------------------

class TestNoArtifactsOnSuccess:

    def test_successful_inference_leaves_no_artifact_files(self, tmp_path, monkeypatch):
        monkeypatch.setenv(_DIAG_ENV_VAR, "1")
        engine = _make_engine(tmp_path)
        proc = _make_success_proc(b"Hello! I'm here to help.\n")
        diag_dir = tmp_path / "data" / "inference_diagnostics"

        with patch("shutil.which", return_value="/mock/llama-cli"):
            with patch("asyncio.create_subprocess_exec", return_value=proc):
                with patch("app.engine.gemma._DIAG_SUBDIR", diag_dir):
                    result = _run(engine.generate("Hi"))

        assert result.text == "Hello! I'm here to help."
        # No artifacts
        assert not diag_dir.exists() or list(diag_dir.iterdir()) == []


# ---------------------------------------------------------------------------
# D5. Artifacts on non-zero exit code
# ---------------------------------------------------------------------------

class TestArtifactsOnNonZeroExit:

    def test_artifacts_written_on_nonzero_exit_when_enabled(self, tmp_path, monkeypatch):
        monkeypatch.setenv(_DIAG_ENV_VAR, "1")
        engine = _make_engine(tmp_path)
        proc = _make_fail_proc(returncode=1, stderr=b"CUDA error\n")
        diag_dir = tmp_path / "data" / "inference_diagnostics"

        with patch("shutil.which", return_value="/mock/llama-cli"):
            with patch("asyncio.create_subprocess_exec", return_value=proc):
                with patch("app.engine.gemma._DIAG_SUBDIR", diag_dir):
                    with pytest.raises(ProcessExecutionError):
                        _run(engine.generate("Hi"))

        files = list(diag_dir.iterdir())
        assert len(files) == 5
        meta = next(f for f in files if f.name.endswith("_meta.txt"))
        meta_text = meta.read_text(encoding="utf-8")
        assert "Exit code" in meta_text
        assert "1" in meta_text


# ---------------------------------------------------------------------------
# D6. Prompt body NOT in ordinary application logs
# ---------------------------------------------------------------------------

class TestPromptNotInLogs:

    def test_prompt_body_absent_from_log_records(self, tmp_path, monkeypatch, caplog):
        """The prompt body must never appear in ordinary logger output."""
        monkeypatch.delenv(_DIAG_ENV_VAR, raising=False)
        engine = _make_engine(tmp_path)
        proc = _make_success_proc(b"I'm here!\n")
        secret_phrase = "SUPER_SECRET_USER_PHRASE_42"

        with caplog.at_level(logging.DEBUG, logger="maaya.engine"):
            with patch("shutil.which", return_value="/mock/llama-cli"):
                with patch("asyncio.create_subprocess_exec", return_value=proc):
                    _run(engine.generate(secret_phrase))

        for record in caplog.records:
            assert secret_phrase not in record.getMessage(), (
                f"Prompt body leaked into log record: {record.getMessage()!r}"
            )


# ---------------------------------------------------------------------------
# D7 & D8. Existing cleanup behaviour preserved
# ---------------------------------------------------------------------------

class TestExistingCleanupPreserved:

    def test_temp_file_removed_after_successful_inference(self, tmp_path, monkeypatch):
        monkeypatch.delenv(_DIAG_ENV_VAR, raising=False)
        engine = _make_engine(tmp_path)
        proc = _make_success_proc(b"Success response\n")
        captured_path = []

        async def mock_exec(*args, **kwargs):
            f_idx = list(args).index("-f")
            captured_path.append(args[f_idx + 1])
            return proc

        with patch("shutil.which", return_value="/mock/llama-cli"):
            with patch("asyncio.create_subprocess_exec", side_effect=mock_exec):
                _run(engine.generate("Hello"))

        assert len(captured_path) == 1
        assert not os.path.exists(captured_path[0]), "Temp file must be removed on success"

    def test_temp_file_removed_after_failed_inference(self, tmp_path, monkeypatch):
        monkeypatch.delenv(_DIAG_ENV_VAR, raising=False)
        engine = _make_engine(tmp_path)
        proc = _make_fail_proc(returncode=1)
        captured_path = []

        async def mock_exec(*args, **kwargs):
            f_idx = list(args).index("-f")
            captured_path.append(args[f_idx + 1])
            return proc

        with patch("shutil.which", return_value="/mock/llama-cli"):
            with patch("asyncio.create_subprocess_exec", side_effect=mock_exec):
                with pytest.raises(ProcessExecutionError):
                    _run(engine.generate("Hello"))

        assert len(captured_path) == 1
        assert not os.path.exists(captured_path[0]), "Temp file must be removed on failure"


# ---------------------------------------------------------------------------
# D9. Cancellation still removes temp file
# ---------------------------------------------------------------------------

class TestCancellationCleanup:

    def test_cancellation_removes_temp_file(self, tmp_path, monkeypatch):
        monkeypatch.delenv(_DIAG_ENV_VAR, raising=False)
        engine = _make_engine(tmp_path)
        proc = AsyncMock()
        proc.kill = MagicMock()
        proc.wait = AsyncMock(return_value=None)
        proc.communicate = AsyncMock(side_effect=asyncio.CancelledError())
        captured_path = []

        async def mock_exec(*args, **kwargs):
            f_idx = list(args).index("-f")
            captured_path.append(args[f_idx + 1])
            return proc

        async def run_and_cancel():
            task = asyncio.create_task(engine.generate("Hello"))
            await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        with patch("shutil.which", return_value="/mock/llama-cli"):
            with patch("asyncio.create_subprocess_exec", side_effect=mock_exec):
                _run(run_and_cancel())

        assert len(captured_path) == 1
        assert not os.path.exists(captured_path[0]), "Temp file must be removed on cancellation"


# ---------------------------------------------------------------------------
# D10. Diagnostic meta file contains all required fields
# ---------------------------------------------------------------------------

class TestMetaFieldCompleteness:

    def test_meta_has_all_required_keys(self, tmp_path, monkeypatch):
        monkeypatch.setenv(_DIAG_ENV_VAR, "1")
        diag_dir = tmp_path / "data" / "inference_diagnostics"
        diag_dir.mkdir(parents=True, exist_ok=True)

        with patch("app.engine.gemma._diag_dir", return_value=diag_dir):
            preserve_failed_inference_artifacts(
                prompt="<start_of_turn>user\nHello<end_of_turn>\n<start_of_turn>model\n",
                prompt_file_path="/tmp/maaya_prompt_abc.txt",
                cmd=["/usr/bin/llama-cli", "-m", "/models/model.gguf", "-c", "2048",
                     "-n", "256", "-t", "2", "-ngl", "0", "--no-warmup", "-st",
                     "--simple-io", "-f", "/tmp/maaya_prompt_abc.txt"],
                stdout_str="You are MAAYA, A personal AI companion...\n",
                stderr_str="ggml info\n",
                returncode=0,
                timed_out=False,
                elapsed_seconds=1.234,
            )

        meta_files = [f for f in diag_dir.iterdir() if f.name.endswith("_meta.txt")]
        assert len(meta_files) == 1
        meta = meta_files[0].read_text(encoding="utf-8")

        required_fields = [
            "UTF-8 byte size",
            "Line count",
            "Ends with newline",
            "Exit code",
            "Timed out",
            "Elapsed",
            "stdout bytes",
            "stderr bytes",
            "Final 300 chars of Prompt",
            "Argument Vector",
        ]
        for field in required_fields:
            assert field in meta, f"Required field missing from meta: {field!r}"


# ---------------------------------------------------------------------------
# D11. Replay script references preserved prompt artifact
# ---------------------------------------------------------------------------

class TestReplayScriptCorrectness:

    def test_replay_script_references_preserved_prompt_not_temp_path(self, tmp_path, monkeypatch):
        monkeypatch.setenv(_DIAG_ENV_VAR, "1")
        diag_dir = tmp_path / "data" / "inference_diagnostics"
        diag_dir.mkdir(parents=True, exist_ok=True)

        with patch("app.engine.gemma._diag_dir", return_value=diag_dir):
            preserve_failed_inference_artifacts(
                prompt="Hello world\n",
                prompt_file_path="/tmp/maaya_prompt_deleted.txt",
                cmd=["/usr/bin/llama-cli", "-m", "/model.gguf", "-c", "2048",
                     "-n", "256", "-t", "2", "-ngl", "0", "--no-warmup", "-st",
                     "--simple-io", "-f", "/tmp/maaya_prompt_deleted.txt"],
                stdout_str="",
                stderr_str="",
                returncode=0,
                timed_out=False,
                elapsed_seconds=0.5,
            )

        replay_files = [f for f in diag_dir.iterdir() if f.name.endswith("_replay.sh")]
        assert len(replay_files) == 1
        replay = replay_files[0].read_text(encoding="utf-8")

        # Must reference the preserved artifact, not the original deleted temp path
        assert "maaya_prompt_deleted.txt" not in replay
        assert "_prompt.txt" in replay
        assert "llama-cli" in replay


# ---------------------------------------------------------------------------
# D12. preserve_failed_inference_artifacts is safe if dir creation fails
# ---------------------------------------------------------------------------

class TestArtifactPreservationRobustness:

    def test_safe_when_diag_dir_cannot_be_created(self, tmp_path, monkeypatch):
        """If the diagnostic directory cannot be created, the function logs a warning
        and does not raise — inference error handling must continue normally."""
        monkeypatch.setenv(_DIAG_ENV_VAR, "1")

        def raise_on_mkdir(*args, **kwargs):
            raise PermissionError("Cannot create directory")

        with patch("app.engine.gemma._diag_dir", side_effect=raise_on_mkdir):
            # Must not raise
            preserve_failed_inference_artifacts(
                prompt="test",
                prompt_file_path="/tmp/test.txt",
                cmd=["/usr/bin/llama-cli", "-f", "/tmp/test.txt"],
                stdout_str="",
                stderr_str="",
                returncode=0,
                timed_out=False,
                elapsed_seconds=0.1,
            )
