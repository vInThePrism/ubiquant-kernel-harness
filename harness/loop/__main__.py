"""python -m harness.loop --problem gemm-relu --agent codex --rounds 20 --eval local+platform

--eval:  platform        只用平台（无 GPU 时）
         local           只用本地 GPU（ncu 摘要自动进入上下文）
         local+platform  本地先筛，本地确认变快才提交平台（推荐，有 GPU 时）"""
import argparse, json, os, signal, socket, subprocess, time
import fcntl

# 一键窗口被关掉时，stdout 管道断开：直接退出，而不是带着 BrokenPipeError 继续跑成孤儿进程。
signal.signal(signal.SIGPIPE, signal.SIG_DFL)
PARENT = os.getppid()


def network_up() -> bool:
    for host in ("chatgpt.com", "api.anthropic.com", "api.openai.com"):
        try:
            socket.create_connection((host, 443), timeout=8).close()
            return True
        except OSError:
            continue
    return False


def wait_for_network(limit_s: float) -> bool:
    """agent 连不上网时等网络恢复（每分钟检查一次），不消耗任何 token。"""
    from harness.loop import progress
    deadline = time.time() + limit_s
    while time.time() < deadline:
        if network_up():
            return True
        progress.set_phase(f"网络断开，等待恢复（最多再等 {int(deadline - time.time()) // 60} 分钟）")
        time.sleep(60)
    return network_up()
from pathlib import Path
from .driver import REPO, autotune_round, near_limit, baseline, ProblemCfg, load_state, one_round, reflect, resume_disconnected_candidate

ap = argparse.ArgumentParser()
ap.add_argument("--problem", required=True)
ap.add_argument("--lang", choices=["cuda", "cute"], help="select sibling .cu or .py solution")
ap.add_argument("--agent", default="claude", help="逗号分隔则轮流，如 claude,codex")
ap.add_argument("--skip-unavailable-claude", action="store_true",
                help="honor the one-click launcher's Claude health check for multi-agent search")
ap.add_argument("--reflect-agent", default=None, help="反思轮用的 agent（默认同 --agent 的第一个）")
ap.add_argument("--rounds", type=int, default=10)
ap.add_argument("--eval", dest="eval_mode", default="platform", choices=["platform", "local", "local+platform"])
ap.add_argument("--gpu-ssh", default=os.getenv("HARNESS_GPU_SSH"), help="SSH alias of the GPU worker")
ap.add_argument("--gpu-python", default=os.getenv("HARNESS_GPU_PYTHON", "python3"), help="Python on the GPU worker")
ap.add_argument("--margin", type=float, default=None, help="单轨提升阈值（双轨筛选只比较实测耗时）")
ap.add_argument("--plateau", type=int, default=4, help="连续无提升多少轮后要求诊断")
ap.add_argument("--reflect-every", type=int, default=0, help="每多少轮做一次反思（0=只在连续 --plateau 轮无提升时；反思轮 37–46 万 token）")
ap.add_argument("--timeout", type=int, default=1800, help="单个 agent 会话超时（秒）")
ap.add_argument("--profile-memory", action="store_true", help="collect Nsight Systems allocation evidence on the profiled shape")
ap.add_argument("--calibration", type=Path, help="local FP32 roofline from python -m harness.sol.calibrate")
ap.add_argument("--roofline-target", type=float, default=.9)
ap.add_argument("--dispatch", action="store_true", help="fit a GEMM CUDA threshold from local measurements")
ap.add_argument("--family", action="append", help="one concurrent proposal per named family per round")
ap.add_argument("--beam-width", type=int, default=3)
ap.add_argument("--branch-every", type=int, default=3, help="fork a per-case winner every N proposals (0 disables)")
ap.add_argument("--sanitize", action="append", choices=["racecheck", "synccheck"], help="check local edge cases before timing")
ap.add_argument("--evolve", action="store_true",
                help="after a novel failure, an agent drafts a verifier rule; it is gated, then waits for `harness.evolve accept`")
ap.add_argument("--evolve-agent", help="agent for rule proposals (default: first --agent)")
ap.add_argument("--evolve-accept", choices=["none", "warning", "error"], default="none",
                help="无人值守时自动安装通过门禁的规则（warning=只提示不拦截）；none=等人工 harness.evolve accept")
ap.add_argument("--auto-distill", action="store_true",
                help="有 --teacher-agent 且还没有里程碑时自动蒸馏：先用 problem.toml/oracles.toml 的参考，"
                     "没有参考时在停滞后用本仓库最新参考代际")
ap.add_argument("--teacher-agent", help="ForgeKernel arch agent: diagnose + patch the milestone at a plateau or an exhausted decision graph")
ap.add_argument("--warm-cap", type=int, default=3000, help="KOPE Q_w: tokens of same-problem experience per prompt (0 = off)")
ap.add_argument("--cold-cap", type=int, default=1200, help="KOPE Q_c: tokens of cross-problem transfer per prompt")
ap.add_argument("--context-window", type=int, default=200_000, help="KOPE W: the coding agent's context window")
ap.add_argument("--max-submissions", type=int, help="platform calls per invocation including baseline and confirmations")
ap.add_argument("--target-us", type=float, help="总耗时达到该值即停（练习赛 1.5 倍封顶：t_std/1.5）")
a = ap.parse_args()
if a.skip_unavailable_claude and a.reflect_agent and a.reflect_agent != "claude":
    selected = a.agent.split(",")
    if "codex" in selected:
        a.agent = ",".join(agent for agent in selected if agent != "claude")
if a.max_submissions is not None and a.max_submissions < 1:
    ap.error("--max-submissions must be positive")
if a.branch_every < 0:
    ap.error("--branch-every must be nonnegative")
cfg = ProblemCfg.load(a.problem)
cfg.profile_memory = a.profile_memory
if cfg.profile_memory and a.eval_mode == "platform":
    ap.error("--profile-memory needs a local device")
if cfg.contest == "local-only" and a.eval_mode != "local":
    ap.error("local-only example requires --eval local")
if a.dispatch and a.eval_mode == "platform":
    ap.error("dispatch needs local boundary validation")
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
if a.beam_width < 1 or a.rounds < 1 or a.timeout < 1:
    ap.error("rounds and timeout must be positive")
if a.margin is None:
    a.margin = {"platform": 0.08, "local": 0.01, "local+platform": 0.0}[a.eval_mode]
if not 0 <= a.margin < 1 or a.plateau < 1 or a.reflect_every < 0:
    ap.error("invalid margin, plateau or reflection interval")
from . import progress
progress.bind(cfg.slug)
progress.set_phase("启动", quiet=True, round=None, session=None)
lock_path = cfg.dir / "scratch/loop.lock"
lock_path.parent.mkdir(parents=True, exist_ok=True)
lock = lock_path.open("a")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    ap.error("another loop owns this problem in this checkout")
if a.gpu_ssh and a.eval_mode != "platform":
    if a.dispatch or a.profile_memory:
        ap.error("--dispatch and --profile-memory currently require a GPU on this machine")
    if not (cfg.dir / "local.py").is_file():
        # 新题还没有 A 轨适配器：退回只用平台的 B 轨，而不是整题跳过。
        print(json.dumps({"track": "B only", "reason": f"{cfg.slug}: 缺少 local.py，本题只用平台评测"},
                         ensure_ascii=False), flush=True)
        a.eval_mode = "platform"
        if a.margin is None or a.margin == 0.0:
            a.margin = 0.08
    else:
        from .remote import RemoteGpu
        try:
            cfg.gpu_worker = RemoteGpu(a.gpu_ssh, a.gpu_python, REPO, cfg.slug)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            # 不走 ap.error：那会刷 usage，编排器看到的只是参数错误。
            raise SystemExit(f"search paused: remote GPU unavailable: {exc}")
        if getattr(cfg.gpu_worker, "emulation", None):
            print(json.dumps({"emulation": cfg.gpu_worker.emulation}, ensure_ascii=False), flush=True)
from harness.spec_text import write_for as _spec_latex
if not (cfg.dir / "spec" / "problem_latex.md").exists():
    _spec_latex(cfg.dir / "spec")
from harness import refs as _refs
if not _refs.load(cfg.slug) and not __import__("os").environ.get("HARNESS_NO_REFS"):  # 老题没有参考：先准备开源强参考，再开始搜索
    import shutil as _sh, subprocess as _sp, sys as _sys
    _scout = a.reflect_agent or ("claude" if _sh.which("claude") else a.agent.split(",")[0])
    _r = _sp.run([_sys.executable, "-m", "harness.refs", "prepare", "--problem", cfg.slug, "--agent", _scout],
                 cwd=cfg.dir.parents[1], capture_output=True, text=True)
    print(json.dumps({"refs": _r.stdout.strip()[-400:] or _r.stderr.strip()[-400:]}, ensure_ascii=False), flush=True)
    cfg.oracle = ProblemCfg.load(a.problem).oracle  # prepare 只会改 problem.toml 的 oracle
st = load_state(cfg, a.eval_mode)
st.submissions_left = a.max_submissions
baseline(cfg, a.eval_mode, st)
if a.eval_mode != "platform" and os.getenv("HARNESS_NCU") != "0":
    # ⑦ 写法库硬件指纹：冠军 + 最新几个写法在目标用例上的 ncu 指纹（每个源码只测一次；无计数器权限时立即跳过）
    try:
        from .driver import fingerprint_library
        _fp = fingerprint_library(cfg, st)
        if _fp:
            print(json.dumps({"fingerprints": _fp}, ensure_ascii=False), flush=True)
    except Exception as _exc:  # noqa: BLE001 —— 指纹只是参考信息，失败不影响搜索
        print(json.dumps({"fingerprints_error": str(_exc)[:200]}, ensure_ascii=False), flush=True)
calibrated_bound = None
if a.calibration:
    import math
    from harness.sol.calibrate import bound
    from harness.sol.problems import REGISTRY
    cal = json.loads(a.calibration.read_text())
    baseline_row = st.recent[-1]
    data = json.loads((cfg.dir.parents[1] / baseline_row["evidence"]).read_text())
    uuid = data["observations"][0]["result"].get("environment", {}).get("uuid")
    definition = REGISTRY.get(cfg.slug)
    if (a.eval_mode != "local" or not definition or definition.compute_dtype != cal.get("dtype") or
            not uuid or cal.get("uuid") != uuid or not 0 < a.roofline_target <= 1 or
            not all(math.isfinite(cal[k]) and cal[k] > 0 for k in ("bytes_per_us", "flops_per_us"))):
        ap.error("calibration must match the local GPU and compute dtype and contain positive rates")
    calibrated_bound = bound(baseline_row["local_cases"], definition, cal)
agents = a.agent.split(",")
all_agents = list(agents)
benched: dict[str, float] = {}  # agent -> 额度恢复的时间戳（不再永久剔除：codex 3:29 恢复后要能接着用）


def quota_reset_at(agent: str) -> float:
    """从该 agent 最新日志里读 “try again at 3:29 PM”；读不到就 20 分钟后再试。"""
    import re, datetime as dt
    logs = sorted((REPO / "logs").glob(f"{cfg.slug}-*-{agent}*.log"), key=lambda q: q.stat().st_mtime)
    text = logs[-1].read_text(errors="replace")[-4000:] if logs else ""
    m = re.search(r"try again at (\d{1,2}):(\d{2})\s*([AP]M)?", text, re.I)
    if m:
        h, mi = int(m.group(1)), int(m.group(2))
        if m.group(3):
            h = h % 12 + (12 if m.group(3).upper() == "PM" else 0)
        now = dt.datetime.now()
        t = now.replace(hour=h, minute=mi, second=0, microsecond=0)
        if t <= now:
            t += dt.timedelta(days=1)
        return t.timestamp() + 60
    return time.time() + 1200


def refresh_agents() -> None:
    for name, until in list(benched.items()):
        if time.time() >= until:
            del benched[name]
            agents[:] = [x for x in all_agents if x not in benched]
            print(json.dumps({"agent_back": name, "active": agents}), flush=True)


if a.evolve:
    cfg.evolve_agent = a.evolve_agent or agents[0]
    cfg.evolve_accept = a.evolve_accept


def maybe_distill():
    if not (a.teacher_agent and a.auto_distill):
        return
    from .distill_auto import maybe_distill as run
    out = run(cfg, a.teacher_agent, st, a.plateau, a.timeout)
    if out:
        print(json.dumps({"distill": out}, ensure_ascii=False), flush=True)


maybe_distill()
cfg.warm_cap, cfg.cold_cap, cfg.context_window = a.warm_cap, a.cold_cap, a.context_window
ragent = a.reflect_agent or agents[0]
resume = resume_disconnected_candidate(cfg, a.eval_mode)
for i in range(a.rounds):
    if os.getppid() != PARENT:   # 编排器已退出：不再作为孤儿继续消耗额度
        raise SystemExit("orchestrator exited")
    refresh_agents()
    if a.target_us and st.best_total_us and st.best_total_us <= a.target_us:
        print(json.dumps({"stop": "target reached", "best_total_us": st.best_total_us}), flush=True)
        break
    if a.eval_mode != "local" and st.submissions_left == 0:
        print(json.dumps({"stop": "platform submission budget exhausted"}), flush=True)
        break
    if a.eval_mode == "local+platform" and os.getenv("HARNESS_STOP_NEAR_LIMIT", "0") == "1" \
            and (why := near_limit(cfg, st)):
        # 默认不停：没满分就继续优化。只有显式设 HARNESS_STOP_NEAR_LIMIT=1 才在接近极限时停下
        print(json.dumps({"stop": "near measured limit", "detail": why}, ensure_ascii=False), flush=True)
        break
    if calibrated_bound and st.best_total_us and st.no_gain_rounds >= a.plateau:
        efficiency = calibrated_bound / st.best_total_us
        if a.roofline_target <= efficiency <= 1:
            print(json.dumps({"stop": "calibrated roofline plateau", "efficiency": efficiency}), flush=True)
            break
    maybe_distill()
    due = (a.reflect_every and st.n_rounds > 0 and st.n_rounds % a.reflect_every == 0) or (st.no_gain_rounds > 0 and st.no_gain_rounds % a.plateau == 0)
    if not resume and due and st.n_rounds > 0:
        r_agent = ragent if ragent not in benched else agents[0]
        print(json.dumps({"reflect": reflect(cfg, r_agent, st, a.timeout)}, ensure_ascii=False), flush=True)
    round_args = dict(margin=a.margin, plateau_n=a.plateau, timeout_s=a.timeout, eval_mode=a.eval_mode,
                      branch_every=a.branch_every)
    if not resume and a.eval_mode == "local+platform" and os.getenv("HARNESS_RESCOUT", "1") != "0":
        from .driver import load_challenger, next_port, structure_round_due
        if (structure_round_due(cfg, st) and not load_challenger(cfg) and next_port(cfg) is None
                and not (cfg.dir / "scratch" / "rescout.json").is_file()):
            # C：可复制的参考都移植过了：补找一次新参考（联网，花一次 scout 的 token；每题只做一次）
            from harness.loop import progress as _pg
            _pg.set_phase("参考都用完了：联网补找新的参考实现（每题一次）")
            _scout = next((x for x in agents if x not in benched), agents[0])
            _r = subprocess.run([__import__("sys").executable, "-m", "harness.refs", "more", "--problem", cfg.slug,
                                 "--agent", _scout], cwd=REPO, capture_output=True, text=True, timeout=1800)
            print(json.dumps({"rescout": (_r.stdout.strip() or _r.stderr.strip())[-300:]}, ensure_ascii=False), flush=True)
    if not resume and a.eval_mode == "local+platform" and os.getenv("HARNESS_AUTOTUNE", "1") != "0":
        tuned = autotune_round(cfg, st, **round_args)   # 零 token：冠军参数在边界时先自动外扩
        if tuned:
            print(json.dumps({k: tuned.get(k) for k in ("ts", "agent", "decision", "total_us", "backend",
                                                        "hypothesis")}, ensure_ascii=False), flush=True)
            if tuned.get("decision") == "infra":
                raise SystemExit(f"search paused (GPU unreachable): {str(tuned.get('reason'))[-200:]}")
    if resume:
        print(json.dumps({"resume": "candidate saved before SSH disconnection"}), flush=True)
        batch = [resume]
        resume = None
    elif a.family:
        from .beam import proposals
        batch = proposals(cfg, st, agents, a.family, a.beam_width, a.plateau, a.timeout)
    else:
        batch = [(agents[i % len(agents)], None)]
    if a.dispatch:
        from .dispatch import proposal as dispatch_proposal
        merged = dispatch_proposal(cfg, st)
        if merged:
            batch.append(("dispatch", merged))
    for agent, proposal in batch:
        if a.eval_mode != "local" and st.submissions_left == 0:
            break
        rec = one_round(cfg, agent, st, margin=a.margin, plateau_n=a.plateau,
                        timeout_s=a.timeout, eval_mode=a.eval_mode, branch_every=a.branch_every, proposal=proposal)
        print(json.dumps({k: rec.get(k) for k in ("ts", "agent", "decision", "total_us", "backend", "points",
                                                   "from_insight", "predicted_total_us", "hypothesis")},
                         ensure_ascii=False), flush=True)
        if rec.get("agent_rc") == 77:  # agent 额度用完或登录失效：换剩下的 agent 继续；都不行才退出 75 让调度器冷却
            if agent in agents and len(agents) > 1:
                agents.remove(agent)
                benched[agent] = quota_reset_at(agent)
                print(json.dumps({"agent_dropped": agent, "remaining": agents,
                                  "retry_at": time.strftime("%H:%M", time.localtime(benched[agent]))}), flush=True)
                continue
            # 所有 agent 都没额度：先把零 token 的自动调参做完，GPU 不闲着
            while a.eval_mode == "local+platform" and os.getenv("HARNESS_AUTOTUNE", "1") != "0":
                tuned = autotune_round(cfg, st, margin=a.margin, plateau_n=a.plateau, timeout_s=a.timeout,
                                       eval_mode=a.eval_mode, branch_every=a.branch_every)
                if not tuned or tuned.get("decision") == "infra":
                    break
                print(json.dumps({k: tuned.get(k) for k in ("ts", "agent", "decision", "total_us", "hypothesis")},
                                 ensure_ascii=False), flush=True)
            print(json.dumps({"pause": "agent quota/login", "agent": agent}), flush=True)
            raise SystemExit(75)
        if rec.get("decision") == "infra" and rec.get("agent_rc") == 78:
            if wait_for_network(float(os.getenv("HARNESS_NET_WAIT_S", "1800"))):
                print(json.dumps({"network": "back"}), flush=True)
                continue
            raise SystemExit("search paused: network down for 30 minutes")
        if rec.get("decision") == "infra":
            # 候选已归档；下次启动时 resume_disconnected_candidate 直接重测它，不再花 agent token。
            raise SystemExit(f"search paused (GPU unreachable, candidate kept for resume): {str(rec.get('reason'))[-300:]}")
        if rec.get("agent_rc") in (124, 126, 127) or rec.get("status") in ("CANCELLED", "HARNESS_ERROR", "DriverError", "BUDGET_EXHAUSTED"):
            raise SystemExit(f"search paused: {rec.get('reason')}")
    if a.teacher_agent:
        from harness.forge import state as forge_state
        why = forge_state.needs_teacher(cfg.slug, no_gain_rounds=st.no_gain_rounds, plateau=a.plateau, best_us=st.best_total_us)
        if why:
            from harness.forge.teacher import diagnose_and_patch
            out = diagnose_and_patch(cfg, a.teacher_agent, best_us=st.best_total_us, timeout_s=a.timeout, reason=why)
            print(json.dumps({"teacher": why, **{k: out.get(k) for k in ("ok", "patched", "changed", "invalidated", "m0_reopened")}},
                             ensure_ascii=False), flush=True)
