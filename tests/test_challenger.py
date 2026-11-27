"""挑战者孵化、启动诊断、两遍读下限、补充侦察。"""
import json
import time
from types import SimpleNamespace

import pytest

from harness.loop import driver
from harness.loop.driver import (State, headroom_lines, incubation_text, launch_text, load_challenger,
                                 record_structures, update_challenger)


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "REPO", tmp_path)
    monkeypatch.setattr(driver, "_LIMITS_CACHE", {"at": time.time() + 1e9, "value": (3.6e6, 2.8)})
    folder = tmp_path / "problems/p"
    (folder / "scratch").mkdir(parents=True)
    (tmp_path / "archive/candidates/p").mkdir(parents=True)
    from harness import refs
    monkeypatch.setattr(refs, "load", lambda slug: [])
    return SimpleNamespace(dir=folder, slug="p", solution="problems/p/solution/solution.cu")


LAUNCH = [{"name": "k", "grid": [64, 1, 1], "block": [256, 1, 1], "regs": 96, "smem": 65536, "resident": 1, "us": 80.0}]


def make_structure_round(cfg, ts="1795716000111111"):
    cand = driver.REPO / "archive/candidates/p" / (ts + ".cu")
    cand.write_text("constexpr int kVariant = 0; // swept 0,1,2 -> 0\n")
    rows = [{"label": "kVariant=0", "us": 31.0, "chosen": True}, {"label": "kVariant=1", "us": 82.9, "launches": LAUNCH},
            {"label": "kVariant=2", "us": 45.9}]
    record_structures(cfg, {"ts": ts}, {"variants": "0=冠军; 1=quack cluster 拆行; 2=共享内存驻留"}, rows, 2, 31.0)


def test_fastest_new_variant_enters_incubation(cfg):
    make_structure_round(cfg)
    ch = load_challenger(cfg)
    assert ch["desc"] == "共享内存驻留" and ch["best_us"] == 45.9 and ch["case_index"] == 2
    assert "进入孵化期" in (cfg.dir / "structures.md").read_text()
    text = incubation_text(cfg, State(), ch)
    assert "第 1/3 轮" in text and "+14.90" in text and "不要换成别的结构" in text


def test_incubation_improves_then_abandons_when_gap_stalls(cfg):
    make_structure_round(cfg)
    st = State()
    for i, cand_us in enumerate((44.0, 44.5, 44.2)):
        st.challenger = load_challenger(cfg)
        ts = f"17957160002{i}0000"
        (driver.REPO / "archive/candidates/p" / (ts + ".cu")).write_text("x")
        update_challenger(cfg, st, {"ts": ts, "decision": "lose",
                                    "case_deltas": [{"index": 2, "cand": cand_us, "ref": 31.0}]})
    data = json.loads((cfg.dir / "scratch/challenger.json").read_text())
    assert data["best_us"] == 44.0 and data["rounds"] == 3 and data["active"] is True   # 差距从 14.9 缩到 13.0
    st.challenger = load_challenger(cfg)
    update_challenger(cfg, st, {"ts": "1795716000390000", "decision": "lose",
                                "case_deltas": [{"index": 2, "cand": 50.0, "ref": 31.0}]})
    assert load_challenger(cfg) is not None


def test_promotion_ends_incubation(cfg):
    make_structure_round(cfg)
    st = State(challenger=load_challenger(cfg))
    update_challenger(cfg, st, {"ts": "1795716000990000", "decision": "keep", "total_us": 520.1})
    assert load_challenger(cfg) is None and "转正" in (cfg.dir / "structures.md").read_text()


def test_launch_text_shows_waves():
    text = launch_text(LAUNCH)
    assert "64 个 CTA × 256 线程" in text and "96 寄存器" in text and "64 KB" in text and "波数 0.82" in text


def test_two_pass_floor_shown_when_far_from_one_pass(monkeypatch):
    monkeypatch.setattr(driver, "_LIMITS_CACHE", {"at": time.time() + 1e9, "value": (3.6e6, 2.8)})
    cases = [{"name": "x", "median_us": 31.0, "min_bytes": 67_108_864, "in_bytes": 33_554_432}]
    line = headroom_lines(SimpleNamespace(), cases, [{"name": "x", "runtime_us": 29.5}])[0]
    assert "若输入要读两遍：下限 27.96" in line and "调参数没用" in line


def test_more_prompt_lists_existing_repos():
    from harness.refs.__main__ import MORE_PROMPT
    text = MORE_PROMPT.format(existing="- pytorch/pytorch")
    assert "pytorch/pytorch" in text and "只写这些新仓库" in text
