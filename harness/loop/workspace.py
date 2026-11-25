"""Run the CLI on a disposable copy. Only validated text outputs go back to the judge."""
import hashlib
import os
from contextlib import contextmanager
import time
import fcntl
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path


def snapshot(root):
    states = {}
    for p in root.rglob("*"):
        rel = p.relative_to(root)
        if rel.parts[0] == ".git":
            continue
        if p.is_symlink():
            states[str(rel)] = ("link", os.readlink(p))
        elif p.is_file():
            with p.open("rb") as stream:
                states[str(rel)] = ("file", hashlib.file_digest(stream, "sha256").hexdigest())
    return states


RATE_LIMITED = ("429 Too Many Requests", "rate limit exceeded", "Rate limit reached", "overloaded_error")
QUOTA_GONE = ("hit your", "usage limit", "out of usage credits", "OAuth session expired", "Failed to authenticate",
              "Please run /login", "quota exceeded")
QUOTA_RC = 77


@contextmanager
def agent_slot():
    """全局限制同时运行的 agent 会话数（多题并行时 codex 会 429）。HARNESS_AGENT_SLOTS，默认 2。"""
    n = max(1, int(os.environ.get("HARNESS_AGENT_SLOTS", "2")))
    d = Path(os.environ.get("HARNESS_SLOT_DIR", Path.home() / ".harness-agent-slots"))
    d.mkdir(parents=True, exist_ok=True)
    while True:
        for i in range(n):
            f = open(d / f"{i}.lock", "w")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                f.close()
                continue
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
                f.close()
            return
        time.sleep(3)


def run_limited(cmd, cwd, log: Path, timeout: int, retries: int = 3) -> int:
    """在 agent 槽位里运行一次 agent；遇到 429 退避重试，额度/登录失效返回 QUOTA_RC。"""
    for attempt in range(retries + 1):
        with agent_slot(), log.open("a" if attempt else "w") as f:
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            try:
                proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT,
                                        start_new_session=True)
            except OSError as e:
                print(e, file=f)
                return 127
            try:
                rc = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                rc = 124
            finally:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
        tail = log.read_text(errors="ignore")[-6000:]
        if any(k in tail for k in QUOTA_GONE):
            return QUOTA_RC
        if rc and any(k in tail for k in RATE_LIMITED) and attempt < retries:
            time.sleep(60 * (attempt + 1))
            continue
        return rc
    return rc


def scratch_path(rel: str) -> bool:
    parts = Path(rel).parts
    return "scratch" in parts or "__pycache__" in parts or any(x.startswith(".") for x in parts)


def session(repo, inputs, outputs, cmd, timeout, log, *, overrides=None, destinations=None):
    with tempfile.TemporaryDirectory(prefix="kernel-round-") as tmp:
        root = Path(tmp)
        for rel in inputs:
            src = repo / rel
            if src.is_file() and src.resolve().is_relative_to(repo):
                dest = root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dest)
        for rel, source in (overrides or {}).items():
            shutil.copyfile(source, root / rel)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        before = snapshot(root)
        rc = run_limited(cmd, root, log, timeout)
        if rc == 127:
            return 127
        after = snapshot(root)
        changed = {p for p in before.keys() | after.keys() if before.get(p) != after.get(p)}
        # 草稿、缓存这类副产物不算越权，直接丢弃，不让一次多写的临时文件暂停整个搜索。
        changed = {p for p in changed if not scratch_path(p)}
        if rc:
            return rc
        if changed - outputs or any(after.get(p, (None,))[0] != "file" for p in changed):
            return 126
        for rel in changed:
            shutil.copyfile(root / rel, (destinations or {}).get(rel, repo / rel))
        return 0
