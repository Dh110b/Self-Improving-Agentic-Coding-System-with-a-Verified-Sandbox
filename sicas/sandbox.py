"""Sandbox backends. The sandbox is part of the method, not plumbing.

DockerSandbox  - real isolation: no network, CPU/mem/pids limits, read-only root FS, non-root,
                 all capabilities dropped, fresh throwaway container per command.
                 Optional gVisor (`runtime="runsc"`).
LocalSandbox   - DEV ONLY. A subprocess with scrubbed env + timeout. NOT isolated (no network
                 block, host FS visible). Arbitrary shell is disabled. Refused for real LLMs
                 unless explicitly overridden on the CLI.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

MAX_OUT = 20_000


@dataclass
class ExecResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    duration: float = 0.0


def _clip(s: str) -> str:
    return s if len(s) <= MAX_OUT else s[:MAX_OUT] + "\n...[truncated]"


class Sandbox(ABC):
    isolated: bool = False
    name: str = "abstract"

    @abstractmethod
    def run_python(self, args: list[str], workdir: Path, timeout: int = 20,
                   readonly: bool = False) -> ExecResult:
        """Run `python <args>` with workdir mounted as /work (cwd)."""

    @abstractmethod
    def run_shell(self, cmd: str, workdir: Path, timeout: int = 20) -> ExecResult:
        """Run a shell command string (agent `shell` tool)."""


class LocalSandbox(Sandbox):
    """Subprocess sandbox. With `harden=True` (Linux only) each command additionally runs with
    resource limits, as an unprivileged user when started as root, and without network when
    `unshare -n` works. Every step is probed once and silently skipped if the host refuses it, and
    `describe()` says what is actually enforced. It is still NOT a container: `isolated` stays False."""
    isolated = False
    name = "local"

    def __init__(self, allow_shell: bool = False, harden: bool = False, mem_mb: int = 1024,
                 max_procs: int = 128):
        self.allow_shell = allow_shell
        self.harden = bool(harden) and os.name == "posix"
        self.mem_mb, self.max_procs = mem_mb, max_procs
        self.drop_user = self.harden and os.geteuid() == 0
        self.no_net = False
        if self.harden:  # strongest combination the host accepts (each is probed, none is assumed)
            for net, drop in ((True, self.drop_user), (False, self.drop_user), (False, False)):
                if self._probe(net, drop):
                    self.no_net, self.drop_user = net, drop
                    break
            else:
                self.harden = False

    def describe(self) -> str:
        if not self.harden:
            return "local subprocess, no isolation"
        return (f"local subprocess + rlimits(mem={self.mem_mb}MB, procs={self.max_procs}) "
                f"+ unprivileged user={self.drop_user} + network blocked={self.no_net}")

    def _probe(self, net: bool, drop: bool) -> bool:
        try:
            p = subprocess.run([sys.executable, "-c", "print(1)"], capture_output=True, timeout=15,
                               preexec_fn=lambda: self._limit(net, drop))
            return p.returncode == 0 and p.stdout.strip() == b"1"
        except Exception:
            return False

    def _limit(self, net: bool, drop: bool):  # runs in the child, between fork and exec (posix only)
        import ctypes
        import resource
        limit = self.mem_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 1024 * 1024, 64 * 1024 * 1024))
        os.setsid()
        if net and ctypes.CDLL(None, use_errno=True).unshare(0x40000000) != 0:  # CLONE_NEWNET
            raise OSError("unshare(CLONE_NEWNET) refused")
        if drop:
            os.setgroups([])
            os.setgid(65534)
            os.setuid(65534)
        # applied last: a per-user process cap would otherwise block the exec itself
        resource.setrlimit(resource.RLIMIT_NPROC, (self.max_procs, self.max_procs))

    def _env(self) -> dict[str, str]:
        keep = {"PATH", "SYSTEMROOT", "TEMP", "TMP", "COMSPEC"}
        env = {k: v for k, v in os.environ.items() if k.upper() in keep}
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        return env

    def _run(self, argv: list[str] | str, workdir: Path, timeout: int, shell: bool = False):
        t0 = time.time()
        kw, scratch = {}, None
        if self.harden:
            kw["preexec_fn"] = lambda: self._limit(self.no_net, self.drop_user)
            if self.drop_user:
                # the unprivileged user cannot reach private parent folders (e.g. a mounted Drive):
                # run in a private world-readable copy of the work dir instead
                scratch = Path(tempfile.mkdtemp(prefix="sicas_sbx_", dir="/tmp"))
                shutil.copytree(workdir, scratch, dirs_exist_ok=True)
                for dp, dn, fn in os.walk(scratch):
                    for n in dn:
                        os.chmod(os.path.join(dp, n), 0o777)
                    for n in fn:
                        os.chmod(os.path.join(dp, n), 0o666)
                os.chmod(scratch, 0o777)
                os.chmod(scratch.parent, 0o1777)
        cwd = str(scratch or workdir)
        try:
            p = subprocess.run(argv, cwd=cwd, env=self._env(), capture_output=True,
                               text=True, timeout=timeout, shell=shell, errors="replace", **kw)
            return ExecResult(p.returncode, _clip(p.stdout), _clip(p.stderr), False,
                              time.time() - t0)
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or b"")
            out = out.decode(errors="replace") if isinstance(out, bytes) else out
            return ExecResult(124, _clip(out), "TIMEOUT", True, time.time() - t0)
        finally:
            if scratch:
                shutil.rmtree(scratch, ignore_errors=True)

    def run_python(self, args, workdir, timeout=20, readonly=False):
        # -E ignores PYTHON* env vars, -s skips user site-packages.
        return self._run([sys.executable, "-E", "-s", *args], workdir, timeout)

    def run_shell(self, cmd, workdir, timeout=20):
        if not self.allow_shell:
            return ExecResult(126, "", "shell tool is disabled in the non-isolated local "
                              "sandbox; use the Docker sandbox.", False, 0.0)
        return self._run(cmd, workdir, timeout, shell=True)


class DockerSandbox(Sandbox):
    isolated = True
    name = "docker"

    def __init__(self, image: str = "python:3.11-slim", memory: str = "512m", cpus: float = 1.0,
                 pids: int = 128, runtime: str | None = None):
        self.image, self.memory, self.cpus, self.pids, self.runtime = (
            image, memory, cpus, pids, runtime)

    @staticmethod
    def available() -> bool:
        if not shutil.which("docker"):
            return False
        try:
            return subprocess.run(["docker", "info"], capture_output=True,
                                  timeout=15).returncode == 0
        except Exception:
            return False

    def _docker_argv(self, workdir: Path, readonly: bool, inner: list[str]) -> list[str]:
        try:  # container user is non-root; let it write the mounted dir (best effort)
            if os.name != "nt":
                os.chmod(workdir, 0o777)
        except OSError:
            pass
        argv = ["docker", "run", "--rm", "--network", "none",
                "--memory", self.memory, "--memory-swap", self.memory,
                "--cpus", str(self.cpus), "--pids-limit", str(self.pids),
                "--read-only", "--tmpfs", "/tmp:rw,size=64m",
                "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                "--user", "65534:65534", "-e", "PYTHONDONTWRITEBYTECODE=1",
                "-v", f"{workdir.resolve()}:/work:{'ro' if readonly else 'rw'}", "-w", "/work"]
        if self.runtime:
            argv += ["--runtime", self.runtime]
        return argv + [self.image, *inner]

    def _run(self, argv: list[str], timeout: int) -> ExecResult:
        t0 = time.time()
        name = f"sicas-{os.getpid()}-{uuid.uuid4().hex[:12]}"  # unique even across threads
        argv = argv[:2] + ["--name", name] + argv[2:]
        try:
            p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout + 10,
                               errors="replace")
            return ExecResult(p.returncode, _clip(p.stdout), _clip(p.stderr), False,
                              time.time() - t0)
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "kill", name], capture_output=True)
            return ExecResult(124, "", "TIMEOUT", True, time.time() - t0)

    def run_python(self, args, workdir, timeout=20, readonly=False):
        inner = ["timeout", str(timeout), "python", *args]
        return self._run(self._docker_argv(workdir, readonly, inner), timeout)

    def run_shell(self, cmd, workdir, timeout=20):
        inner = ["timeout", str(timeout), "sh", "-c", cmd]
        return self._run(self._docker_argv(workdir, False, inner), timeout)


def get_sandbox(kind: str = "auto", runtime: str | None = None) -> Sandbox:
    if kind in ("auto", "docker") and DockerSandbox.available():
        return DockerSandbox(runtime=runtime)
    if kind == "docker":
        raise RuntimeError("Docker requested but not available (is the daemon running?)")
    return LocalSandbox(harden=os.environ.get("SICAS_HARDEN") == "1")
