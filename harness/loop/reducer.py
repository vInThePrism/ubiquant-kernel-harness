"""Reduce repeatable schedule-verifier failures to deletion-minimal line fixtures."""
import hashlib
from pathlib import Path
from harness.schedule import lower, ScheduleError


def reduce_failure(source, lang, reason):
    def reproduces(lines):
        try:
            lower("".join(lines), lang, required=True)
        except ScheduleError as exc:
            return str(exc) == reason
        return False
    lines = source.splitlines(keepends=True)
    if not reproduces(lines):
        return None
    width = max(1, len(lines) // 2)
    while width:
        i = 0
        while i < len(lines):
            trial = lines[:i] + lines[i+width:]
            if reproduces(trial):
                lines = trial
                i = 0 if width == 1 else i
            else:
                i += width
        width //= 2
    return "".join(lines)


def archive(repo, cfg, source, reason):
    key = hashlib.sha256((cfg.lang + reason).encode()).hexdigest()[:16]
    root = repo / "archive/regressions" / cfg.slug / key
    root.mkdir(parents=True, exist_ok=True)
    test = root / "test_reproducer.py"
    if test.exists():
        return str(test.relative_to(repo))
    minimal = reduce_failure(source.read_text(), cfg.lang, reason)
    if minimal is None:
        return None
    test.write_text("import pytest\nfrom harness.schedule import ScheduleError, lower\n\n"
                    f"def test_reproducer():\n    with pytest.raises(ScheduleError) as exc:\n"
                    f"        lower({minimal!r}, {cfg.lang!r}, required=True)\n"
                    f"    assert str(exc.value) == {reason!r}\n")
    return str(test.relative_to(repo))
