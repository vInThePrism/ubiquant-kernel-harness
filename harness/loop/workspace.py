"""Run the CLI on a disposable copy. Only validated text outputs go back to the judge."""
import hashlib
import os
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
        with log.open("w") as f:
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            try:
                proc = subprocess.Popen(cmd, cwd=root, env=env, stdout=f, stderr=subprocess.STDOUT,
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
