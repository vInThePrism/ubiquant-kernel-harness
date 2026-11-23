"""python -m harness.loop --problem gemm-relu --agent codex --rounds 20 --eval local+platform

--eval:  platform        只用平台（无 GPU 时）
         local           只用本地 GPU（ncu 摘要自动进入上下文）
         local+platform  本地先筛，本地确认变快才提交平台（推荐，有 GPU 时）"""
import argparse, json
import fcntl
from pathlib import Path
from .driver import baseline, ProblemCfg, load_state, one_round, reflect

ap = argparse.ArgumentParser()
ap.add_argument("--problem", required=True)
ap.add_argument("--lang", choices=["cuda", "cute"], help="select sibling .cu or .py solution")
ap.add_argument("--agent", default="claude", help="逗号分隔则轮流，如 claude,codex")
ap.add_argument("--reflect-agent", default=None, help="反思轮用的 agent（默认同 --agent 的第一个）")
ap.add_argument("--rounds", type=int, default=10)
ap.add_argument("--eval", dest="eval_mode", default="platform", choices=["platform", "local", "local+platform"])
ap.add_argument("--margin", type=float, default=None, help="相对提升阈值（本地噪声小可设 0.01）")
ap.add_argument("--plateau", type=int, default=4, help="连续无提升多少轮后要求诊断")
ap.add_argument("--reflect-every", type=int, default=4, help="每多少轮做一次反思（0=只在停滞时）")
ap.add_argument("--timeout", type=int, default=1800, help="单个 agent 会话超时（秒）")
ap.add_argument("--branch-every", type=int, default=3, help="fork a per-case winner every N proposals (0 disables)")
ap.add_argument("--sanitize", action="append", choices=["racecheck", "synccheck"], help="check local edge cases before timing")
ap.add_argument("--max-submissions", type=int, help="platform calls per invocation including baseline and confirmations")
a = ap.parse_args()
if a.max_submissions is not None and a.max_submissions < 1:
    ap.error("--max-submissions must be positive")
if a.branch_every < 0:
    ap.error("--branch-every must be nonnegative")
cfg = ProblemCfg.load(a.problem)
if a.sanitize:
    if a.eval_mode == "platform":
        ap.error("--sanitize requires a local evaluation worker")
    cfg.sanitizers = tuple(dict.fromkeys(a.sanitize))
if a.lang and a.lang != cfg.lang:
    cfg.lang = a.lang
    suffix = ".py" if a.lang == "cute" else ".cu"
    cfg.solution = str(Path(cfg.solution).with_suffix(suffix))
    if not (cfg.dir.parents[1] / cfg.solution).is_file():
        ap.error(f"missing seed {cfg.solution}")
if cfg.lang not in {"cuda", "cute"}:
    ap.error("supported languages: cuda or cute")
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
st.submissions_left = a.max_submissions
baseline(cfg, a.eval_mode, st)
agents = a.agent.split(",")
ragent = a.reflect_agent or agents[0]
for i in range(a.rounds):
    if a.eval_mode != "local" and st.submissions_left == 0:
        print(json.dumps({"stop": "platform submission budget exhausted"}), flush=True)
        break
    due = (a.reflect_every and st.n_rounds > 0 and st.n_rounds % a.reflect_every == 0) or (st.no_gain_rounds > 0 and st.no_gain_rounds % a.plateau == 0)
    if due and st.n_rounds > 0:
        print(json.dumps({"reflect": reflect(cfg, ragent, st, a.timeout)}, ensure_ascii=False), flush=True)
    rec = one_round(cfg, agents[i % len(agents)], st, margin=a.margin, plateau_n=a.plateau,
                    timeout_s=a.timeout, eval_mode=a.eval_mode, branch_every=a.branch_every)
    print(json.dumps({k: rec.get(k) for k in ("ts", "agent", "decision", "total_us", "backend", "points",
                                               "from_insight", "predicted_total_us", "hypothesis")},
                     ensure_ascii=False), flush=True)
    if rec.get("agent_rc") in (124, 126, 127) or rec.get("status") in ("CANCELLED", "HARNESS_ERROR", "DriverError"):
        raise SystemExit(f"search paused: {rec.get('reason')}")
