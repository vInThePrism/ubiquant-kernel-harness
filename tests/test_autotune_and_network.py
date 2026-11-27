"""零 token 自动调参、agent 断网识别、远程模式的 prompt 精简。"""
import hashlib
from pathlib import Path
from types import SimpleNamespace

from harness.loop import autotune, workspace
from harness.loop.driver import REMOTE_TOOLS, REMOTE_TOOLS_TEXT, sweep_hint


def test_extend_only_when_best_is_on_the_edge():
    assert autotune.extend("4", ["2", "3", "4"]) == ["5"]
    assert autotune.extend("256", ["64", "128", "256"]) == ["512"]
    assert autotune.extend("64", ["64", "128", "256"]) == ["32"]
    assert autotune.extend("3", ["2", "3", "4"]) == []          # 内点最优：不用再扫
    assert autotune.extend("true", ["true", "false"]) == []
    assert autotune.extend("4096", ["1024", "2048", "4096"]) == []   # 超过上限


def test_plan_marks_and_remembers(tmp_path):
    cfg = SimpleNamespace(dir=tmp_path)
    champion = tmp_path / "solution.cu"
    champion.write_text("#define COLS 64 // swept 16,32,64 -> 64\nconstexpr int kS = 3; // swept 2,3,4 -> 3\n")
    marked, new = autotune.plan(cfg, champion)
    assert new == {"COLS": ["128"]}
    assert "#define COLS 64 // @sweep 64,128\n" in marked and "swept 2,3,4 -> 3" in marked
    autotune.remember(cfg, champion, new)
    assert autotune.plan(cfg, champion) is None                  # 128 已试过：同一冠军不再重复


def test_network_failure_is_not_an_agent_failure(tmp_path, monkeypatch):
    log = tmp_path / "log.txt"
    script = tmp_path / "agent.sh"
    script.write_text("#!/bin/sh\necho 'ERROR: Reconnecting... 5/5'\necho 'error sending request for url'\nexit 1\n")
    script.chmod(0o755)
    monkeypatch.setenv("HARNESS_AGENT_LEAN", "0")
    assert workspace.run_limited([str(script)], tmp_path, log, 30) == workspace.NETWORK_RC


def test_remote_prompt_drops_local_compile_tools():
    tpl = (Path(__file__).resolve().parents[1] / "harness/loop/round_prompt.md").read_text()
    out = REMOTE_TOOLS.sub(lambda _: REMOTE_TOOLS_TEXT, tpl)
    assert "--fragment" not in out and "没有 nvcc" in out and "## 静态检查" in out
    assert "至少标 2 个参数" in sweep_hint()
