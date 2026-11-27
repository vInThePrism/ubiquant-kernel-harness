"""精简 agent 环境与 prompt 内联。"""
from pathlib import Path
from types import SimpleNamespace

from harness.loop import agent_env
from harness.loop.driver import context_block


def test_lean_config_keeps_model_drops_plugins_and_mcp():
    user = {"model": "gpt-6.1-sol", "model_reasoning_effort": "medium",
            "mcp_servers": {"x": {"command": "npx"}}, "plugins": {"superpowers": {"enabled": True}},
            "model_providers": {"azure": {"base_url": "https://x", "wire_api": "responses"}}}
    text = agent_env.lean_config(user)
    assert 'model = "gpt-6.1-sol"' in text and "[model_providers.azure]" in text
    assert "mcp" not in text.split("\n", 1)[1] and "superpowers" not in text


def test_claude_gets_only_supported_flags(monkeypatch):
    monkeypatch.setitem(agent_env._cache, "claude", ["--strict-mcp-config"])
    cmd, env = agent_env.prepare(["claude", "-p", "hi"], {})
    assert cmd == ["claude", "--strict-mcp-config", "-p", "hi"]
    monkeypatch.setenv("HARNESS_AGENT_LEAN", "0")
    assert agent_env.prepare(["claude", "-p", "hi"], {})[0] == ["claude", "-p", "hi"]


def test_codex_uses_lean_home_when_login_works(monkeypatch, tmp_path):
    monkeypatch.setitem(agent_env._cache, "codex", tmp_path)
    cmd, env = agent_env.prepare(["codex", "exec", "x"], {"PATH": "/bin"})
    assert env["CODEX_HOME"] == str(tmp_path) and cmd == ["codex", "exec", "x"]


def test_context_block_inlines_small_files(tmp_path):
    folder = tmp_path / "problems/p"
    (folder / "spec").mkdir(parents=True)
    (folder / "notes.md").write_text("\n".join(f"line {i}" for i in range(200)))
    (folder / "wins_traps.md").write_text("trap A")
    (folder / "spec/problem_latex.md").write_text("softmax")
    seed = tmp_path / "solution.cu"
    seed.write_text("__global__ void k() {}")
    cfg = SimpleNamespace(dir=folder, slug="p", solution="problems/p/solution.cu")
    text = context_block(cfg, seed)
    assert "line 199" in text and "line 100" not in text and "trap A" in text
    assert "__global__ void k() {}" in text and "不要再用 cat" in text
