"""Run model-written Python where it cannot see the host or the network.

Docker is the real boundary: no network, a memory cap, a read-only root, and
only the work directory mounted. `SANDBOX_MODE=local` is the demo and CI path.
It is a subprocess with a timeout, an import blocklist, and a path allowlist.
It is not a substitute for the container. See docs/LIMITATIONS.md.
"""

from __future__ import annotations

import ast
import os
import signal
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

from pydantic import BaseModel, Field

from skeptic.config import Settings, get_settings

FORBIDDEN_MODULES = frozenset(
    {
        "os",
        "subprocess",
        "socket",
        "shutil",
        "ctypes",
        "importlib",
        "urllib",
        "requests",
        "http",
        "ftplib",
        "pickle",
        "pty",
        "tty",
    }
)
FORBIDDEN_CALLS = frozenset({"__import__", "eval", "exec", "compile", "system", "popen"})


class RunResult(BaseModel):
    stdout: str
    stderr: str
    error: str | None = None
    artifacts: list[str] = Field(default_factory=list)
    timed_out: bool = False


class UnsafeCode(Exception):
    """Raised before execution when the AST contains a blocked import or call."""


PREAMBLE = """
import builtins as _b
import io as _io
import os as _os
import sys as _sys
import sysconfig as _sysconfig
from pathlib import Path as _Path

_WORKDIR = _Path(_os.environ["SKEPTIC_WORKDIR"]).resolve()
_ALLOWED_ROOTS = [_WORKDIR]
for _entry in (_sys.prefix, _sys.base_prefix, getattr(_sys, "base_exec_prefix", "")):
    if _entry:
        _ALLOWED_ROOTS.append(_Path(_entry).resolve())
for _key in ("stdlib", "platstdlib", "purelib", "platlib"):
    _entry = _sysconfig.get_path(_key)
    if _entry:
        _ALLOWED_ROOTS.append(_Path(_entry).resolve())

def _allowed(path):
    try:
        if isinstance(path, int):
            return True
        resolved = _Path(path).resolve()
    except (OSError, ValueError, RuntimeError):
        return False
    for root in _ALLOWED_ROOTS:
        try:
            resolved.relative_to(root)
            return True
        except ValueError:
            continue
    return False

def _guard_open(file, *args, **kwargs):
    if not isinstance(file, int) and not _allowed(file):
        raise PermissionError("sandbox blocked path outside workdir: " + str(file))
    return _REAL_OPEN(file, *args, **kwargs)

def _guard_os_open(path, flags, mode=0o777, *, dir_fd=None):
    if dir_fd is None and not _allowed(path):
        raise PermissionError("sandbox blocked path outside workdir: " + str(path))
    if dir_fd is None:
        return _REAL_OS_OPEN(path, flags, mode)
    return _REAL_OS_OPEN(path, flags, mode, dir_fd=dir_fd)

_REAL_OPEN = _b.open
_REAL_OS_OPEN = _os.open
_b.open = _guard_open
_io.open = _guard_open
_os.open = _guard_os_open
"""


def strip_code_fence(code: str) -> str:
    text = code.strip()
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _root_module(name: str | None) -> str:
    if not name:
        return ""
    return name.split(".", 1)[0]


def assert_code_safe(code: str) -> None:
    """Reject imports and calls the local sandbox cannot safely allow.

    Docker mode still runs this check. A blocked import fails the same way
    in both modes, which keeps the tests honest when Docker is not installed.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise UnsafeCode(f"syntax error: {exc}") from exc
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = _root_module(alias.name)
                if root in FORBIDDEN_MODULES:
                    raise UnsafeCode(f"blocked import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = _root_module(node.module)
            if root in FORBIDDEN_MODULES:
                raise UnsafeCode(f"blocked import: {node.module}")
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in FORBIDDEN_CALLS:
                raise UnsafeCode(f"blocked call: {func.id}")
            if isinstance(func, ast.Attribute) and func.attr in FORBIDDEN_CALLS:
                raise UnsafeCode(f"blocked call: {func.attr}")


def build_docker_command(work: Path, settings: Settings | None = None) -> list[str]:
    """Arguments for the container. Kept pure so tests can lock the flags."""
    settings = settings or get_settings()
    return [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--memory",
        settings.sandbox_memory,
        "--cpus",
        settings.sandbox_cpus,
        "--pids-limit",
        str(settings.sandbox_pids_limit),
        "--read-only",
        "--tmpfs",
        "/tmp",
        "-v",
        f"{work}:/work:rw",
        "-e",
        "SKEPTIC_WORKDIR=/work",
        "-e",
        "HOME=/tmp",
        "-e",
        "MPLCONFIGDIR=/tmp",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "PYTHONUNBUFFERED=1",
        settings.docker_image,
        "python",
        "/work/step.py",
    ]


def _kill_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        return


def _run_process(command: list[str], work: Path, env: dict[str, str], timeout: float) -> tuple[str, str, int, bool]:
    proc = subprocess.Popen(
        command,
        cwd=work,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_group(proc.pid)
        stdout, stderr = proc.communicate()
        stderr = (stderr or "") + "\nTimeoutExpired: sandbox killed the process"
    code = proc.returncode if proc.returncode is not None else -1
    return stdout or "", stderr or "", code, timed_out


def _local_env(work: Path) -> dict[str, str]:
    # Host environment is dropped so API keys never reach generated code.
    return {
        "SKEPTIC_WORKDIR": str(work),
        "HOME": str(work),
        "MPLCONFIGDIR": str(work),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
    }


def _collect_artifacts(work: Path, inputs: set[str]) -> list[str]:
    skip = set(inputs) | {"step.py"}
    produced = [path for path in work.rglob("*") if path.is_file() and path.name not in skip]
    if not produced:
        return []
    durable = Path(os.getenv("SKEPTIC_ARTIFACT_DIR", "data/artifacts")) / uuid.uuid4().hex
    durable.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for path in produced:
        dest = durable / path.name
        dest.write_bytes(path.read_bytes())
        saved.append(str(dest))
    return saved


def _finish(stdout: str, stderr: str, returncode: int, timed_out: bool, artifacts: list[str]) -> RunResult:
    error: str | None = None
    if timed_out:
        error = "timeout"
    elif returncode != 0:
        detail = (stderr or stdout or f"exit {returncode}").strip()
        error = detail[-2000:]
    return RunResult(
        stdout=stdout[-20000:],
        stderr=stderr[-4000:],
        error=error,
        artifacts=artifacts,
        timed_out=timed_out,
    )


def run_code(
    code: str,
    files: dict[str, bytes] | None = None,
    timeout: float | None = None,
) -> RunResult:
    """Execute `code` with `files` placed in the work directory.

    The generated program should read `/work/data.csv` when a CSV was provided.
    Local mode rewrites that prefix to the real temporary directory.
    """
    settings = get_settings()
    timeout = settings.sandbox_timeout_seconds if timeout is None else timeout
    cleaned = strip_code_fence(code)
    try:
        assert_code_safe(cleaned)
    except UnsafeCode as exc:
        return RunResult(stdout="", stderr=str(exc), error=str(exc), artifacts=[])

    with tempfile.TemporaryDirectory(prefix="skeptic-") as tmp:
        work = Path(tmp).resolve()
        inputs: set[str] = set()
        for name, payload in (files or {}).items():
            filename = Path(name).name
            (work / filename).write_bytes(payload)
            inputs.add(filename)
        if settings.sandbox_mode == "docker":
            script = PREAMBLE + "\n" + cleaned
            (work / "step.py").write_text(script)
            command = build_docker_command(work, settings)
            env = {"PATH": os.environ.get("PATH", "")}
            stdout, stderr, returncode, timed_out = _run_process(command, work, env, timeout)
        else:
            local_code = cleaned.replace("/work", work.as_posix())
            (work / "step.py").write_text(PREAMBLE + "\n" + local_code)
            stdout, stderr, returncode, timed_out = _run_process(
                [sys.executable, str(work / "step.py")],
                work,
                _local_env(work),
                timeout,
            )
        artifacts = _collect_artifacts(work, inputs)
    return _finish(stdout, stderr, returncode, timed_out, artifacts)
