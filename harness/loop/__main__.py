"""python -m harness.loop --problem gemm-relu --agent codex --rounds 20

agent 可选 agents.toml 里的任何条目；同一题可在不同轮换 agent（--agent claude,codex 轮流）。"""
import argparse, json
from .driver import ProblemCfg, load_state, one_round

ap = argparse.ArgumentParser()
ap.add_argument("--problem", required=True)
ap.add_argument("--agent", default="claude", help="逗号分隔则轮流使用，如 claude,codex")
ap.add_argument("--rounds", type=int, default=10)
ap.add_argument("--margin", type=float, default=0.03, help="相对提升阈值（平台噪声约 ±8%%）")
ap.add_argument("--plateau", type=int, default=4, help="连续无提升多少轮后强制换路线")
ap.add_argument("--timeout", type=int, default=1800, help="单轮 agent 超时（秒）")
a = ap.parse_args()
cfg = ProblemCfg.load(a.problem)
st = load_state(cfg)
agents = a.agent.split(",")
for i in range(a.rounds):
    rec = one_round(cfg, agents[i % len(agents)], st, margin=a.margin, plateau_n=a.plateau, timeout_s=a.timeout)
    print(json.dumps({k: rec.get(k) for k in ("ts", "agent", "decision", "total_us", "points", "hypothesis")},
                     ensure_ascii=False), flush=True)
