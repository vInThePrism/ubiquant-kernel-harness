"""python -m harness.loop --problem gemm-relu --agent codex --rounds 20 --eval local+platform

--eval:  platform        只用平台（无 GPU 时）
         local           只用本地 GPU（ncu 摘要自动进入上下文）
         local+platform  本地先筛，本地确认变快才提交平台（推荐，有 GPU 时）"""
import argparse, json
import fcntl
from .driver import baseline, ProblemCfg, load_state, one_round, reflect

ap = argparse.ArgumentParser()
ap.add_argument("--problem", required=True)
ap.add_argument("--agent", default="claude", help="逗号分隔则轮流，如 claude,codex")
ap.add_argument("--reflect-agent", default=None, help="反思轮用的 agent（默认同 --agent 的第一个）")
ap.add_argument("--rounds", type=int, default=10)
ap.add_argument("--eval", dest="eval_mode", default="platform", choices=["platform", "local", "local+platform"])
ap.add_argument("--margin", type=float, default=None, help="相对提升阈值（本地噪声小可设 0.01）")
ap.add_argument("--plateau", type=int, default=4, help="连续无提升多少轮后要求诊断")
ap.add_argument("--reflect-every", type=int, default=4, help="每多少轮做一次反思（0=只在停滞时）")
ap.add_argument("--timeout", type=int, default=1800, help="单个 agent 会话超时（秒）")
a = ap.parse_args()
cfg = ProblemCfg.load(a.problem)
if cfg.lang not in {"cuda", "cute"} or (a.eval_mode != "platform" and cfg.lang != "cuda"):
    ap.error("local backend supports CUDA C++; platform supports CUDA C++ and CuTe DSL")
if a.rounds < 1 or a.timeout < 1:
    ap.error("rounds and timeout must be positive")
if a.margin is None:
    a.margin = 0.01 if a.eval_mode == "local" else 0.08
if not 0 <= a.margin < 1 or a.plateau < 1 or a.reflect_every < 0:
    ap.error("invalid margin, plateau or reflection interval")
lock_path = cfg.dir / "scratch/loop.lock"
lock_path.parent.mkdir(parents=True, exist_ok=True)
lock = lock_path.open("a")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    ap.error("another loop owns this problem in this checkout")
st = load_state(cfg, a.eval_mode)
baseline(cfg, a.eval_mode, st)
agents = a.agent.split(",")
ragent = a.reflect_agent or agents[0]
for i in range(a.rounds):
    due = (a.reflect_every and st.n_rounds > 0 and st.n_rounds % a.reflect_every == 0) or (st.no_gain_rounds > 0 and st.no_gain_rounds % a.plateau == 0)
    if due and st.n_rounds > 0:
        print(json.dumps({"reflect": reflect(cfg, ragent, st, a.timeout)}, ensure_ascii=False), flush=True)
    rec = one_round(cfg, agents[i % len(agents)], st, margin=a.margin, plateau_n=a.plateau,
                    timeout_s=a.timeout, eval_mode=a.eval_mode)
    print(json.dumps({k: rec.get(k) for k in ("ts", "agent", "decision", "total_us", "backend", "points",
                                               "from_insight", "predicted_total_us", "hypothesis")},
                     ensure_ascii=False), flush=True)
    if rec.get("agent_rc") in (124, 126, 127) or rec.get("status") in ("CANCELLED", "HARNESS_ERROR", "DriverError"):
        raise SystemExit(f"search paused: {rec.get('reason')}")
