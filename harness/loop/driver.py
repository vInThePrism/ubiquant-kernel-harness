"""模型无关的自进化优化循环（驱动在 agent 外运行）。

token 只花在两类 agent 会话上：
  编码轮：按 insights.md 选一条假设 → 改解文件 → 写 round_report.md
  反思轮：读历史摘要 + ncu 摘要 + 代码 → 重写 insights.md（证据 → 机制 → 排序假设）
其余全部是脚本（零 token）：守卫、lint、本地编译/正确性/计时、ncu 采集与压缩、平台提交、
保留/回滚、历史摘要、预测偏差统计、候选源码归档。
"""
from __future__ import annotations

import hashlib
import statistics
import math
import os
import json
import shutil
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autosubmit.platform import eval_lock
from harness.schedule import lower, ScheduleError
from .feedback import collect_feedback, compact
from .evaluation import case_bar_us, decide, run_evaluation, submit_bar_us
from . import diagmem, leaderboard
from .search import choose_parent, measurement_scope, save_evidence
from .workspace import session
from .digest import case_champions, champions_text, digest as make_digest, load_rounds

REPO = Path(__file__).resolve().parents[2]
ROUNDS_LOG = REPO / "archive" / "rounds.jsonl"
MAX_WINS, MAX_TRAPS = 16, 16
REPORT_KEYS = {"target_inputs", "correctness_risk", "variants", "predicted_cases", "prescription", "predicted_metrics", "screen_case_index", "target_case", "falsifier", "mechanism", "hypothesis", "change_class", "from_insight", "predicted_total_us",
               "conclusion_if_win", "conclusion_if_loss", "milestone_decision"}


@dataclass
class ProblemCfg:
    slug: str
    contest: str
    lang: str          # cuda | cute
    solution: str      # 相对仓库路径
    base: float
    t_std_ms: float | None = None
    oracle: list | None = None        # ForgeKernel 参考 kernel 路径（seed 时由 agent 按题面挑选，可空）
    sanitizers: tuple[str, ...] = ()
    profile_memory: bool = False
    gpu_worker: Any = None
    evolve_agent: str | None = None   # draft a verifier rule from each novel failure (harness.evolve)
    require_schedule: bool = False    # @schedule 声明可选（只在写 warp 分工流水线时有用）
    evolve_accept: str = "none"       # none | warning | error：通过门禁的规则是否自动安装（无人值守）
    context_window: int = 200_000     # W in KOPE's B_k = max(0, W - S - G - R)
    warm_cap: int = 3_000             # Q_w: graph-ranked same-operator experience (tokens)
    cold_cap: int = 1_200             # Q_c: cross-operator transfer (tokens)

    @property
    def dir(self) -> Path:
        return REPO / "problems" / self.slug

    @staticmethod
    def load(slug: str) -> "ProblemCfg":
        d = tomllib.loads((REPO / "problems" / slug / "problem.toml").read_text())
        return ProblemCfg(slug=slug, **d)


@dataclass
class State:
    best_total_us: float | None = None
    best_points: float | None = None
    no_gain_rounds: int = 0
    n_rounds: int = 0
    best_local_us: float | None = None
    best_local_cases: list[dict] = field(default_factory=list)
    best_local_environment: dict | None = None
    calibration: dict | None = None
    port_repo: str | None = None
    challenger: dict | None = None   # 本轮是孵化轮时：挑战者分支的状态   # 本轮是移植轮时，要移植的参考仓库
    champion_samples: list = field(default_factory=list)   # 冠军在 A 轨的历次全套总时间（估计测量波动）
    submissions_left: int | None = None
    run_passed: set = field(default_factory=set)   # 已通过平台 Run（sample）的源码 sha，不重复 Run
    scope: str = ""
    recent: list[dict] = field(default_factory=list)


# ---------- 纯函数（有单测） ----------

def parse_report(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        if ":" in line and not line.startswith(" "):
            k, v = line.split(":", 1)
            k = k.strip().strip("`")
            if k in REPORT_KEYS:
                out[k] = v.strip()
    return out


def valid_prediction(value) -> bool:
    try:
        prediction = float(value)
        return math.isfinite(prediction) and prediction > 0
    except (TypeError, ValueError):
        return False


def guard_paths(changed: list[str], cfg: ProblemCfg, allowed: set[str] | None = None) -> list[str]:
    """返回越界改动的路径。"""
    pd = f"problems/{cfg.slug}/"
    if allowed is None:
        allowed = {cfg.solution, pd + "notes.md", pd + "round_report.md"}
        return [p for p in changed if p not in allowed and not p.startswith(pd + "scratch/")]
    return [p for p in changed if p not in allowed]


def _read(p: Path, default: str = "无") -> str:
    return p.read_text().strip() if p.exists() and p.read_text().strip() else default


def render_prompt(cfg: ProblemCfg, st: State, plateau_n: int, digest_text: str = "（尚无历史）",
                  profile_text: str = "无") -> str:
    tpl = (REPO / "harness/loop/round_prompt.md").read_text()
    best = ("尚无有效成绩" if st.best_total_us is None
            else f"{st.best_total_us:.1f} μs，{st.best_points} 分")
    directive = ""
    port = next_port(cfg) if st.no_gain_rounds >= plateau_n and getattr(cfg, "gpu_worker", None) else None
    st.port_repo = port["repo"] if port else None
    if port:
        directive = PORT_TEXT.format(n=st.no_gain_rounds, repo=port["repo"], license=port.get("license"),
                                     why=str(port.get("why", ""))[:300], lang=cfg.lang,
                                     files="\n".join(f"  - {f}" for f in port["files"][:12]))
    elif structure_round_due(cfg, st) and (ch := load_challenger(cfg)):
        st.challenger = ch
        directive = incubation_text(cfg, st, ch)
    elif structure_round_due(cfg, st):
        directive = structure_text(cfg, st)
        # 换写法轮只给瓶颈大类、多搬比例、DRAM 吞吐：结构没定时，细粒度调参指标只会把 agent 引向微调（CuTeGen）
        from harness.profile.memdiag import brief_text
        profile_text = brief_text(profile_text)
    elif st.no_gain_rounds >= plateau_n:
        directive = (f"## 停滞诊断\n已连续 {st.no_gain_rounds} 轮无提升。先从用例对照或 profile 提出可证伪的解释，再决定是否换算法家族"
                     "（例如换精度拆分方式、换 wgmma/TMA 路径、换 persistent 调度），说明什么结果会推翻假设。")
    if st.best_local_cases:
        official = next((row["cases"] for row in reversed(st.recent)
                         if row.get("decision") == "keep" and row.get("backend") == "platform"
                         and row.get("cases")), [])
        ranked = headroom_lines(cfg, st.best_local_cases, official)
        directive += prediction_bias_text(st.recent)
        directive += leaderboard.prompt_text(cfg.slug)
        directive += diagmem.memory_text(cfg.dir)
        if (why := near_limit(cfg, st)):
            directive += (f"\n## 整题已接近实测极限\n{why}。参数微调基本没有空间了：只有换算法结构（单遍归约、"
                          "改变一行到 warp/CTA/cluster 的映射、合并 kernel、移植参考实现）才可能再快。\n")
        if st.best_local_us:
            bar = submit_bar_us(st.best_local_us, st.champion_samples)
            values = [v for v in st.champion_samples if isinstance(v, (int, float))]
            spread = (max(values) - min(values)) if len(values) >= 2 else 0.0
            directive += SUBMIT_BAR_TEXT.format(
                bar=bar, ref=st.best_local_us, pct=100 * bar / st.best_local_us, spread=spread,
                twice=2 * bar, n=len(values))
        directive += ("\n## 下一轮优化目标（按「还能省多少 μs」排序）\n"
                      "下限优先用 H20 上实测的同流量显存拷贝时间：访存受限的 kernel 几乎不可能比它更快。"
                      "要跑满带宽，每个 SM 同时在路上的数据大约要 30 KB（带宽 × 访存延迟 ÷ SM 数）；"
                      "每 SM 分到的数据少、或 CTA 太少时，瓶颈是延迟和启动开销，不是带宽。\n" + "\n".join(ranked[:7])
                      + "\n从当前解找到目标 shape 的实际分派，结合编译或 NCU 证据，说明一个可能提速的机制。"
                        "仅当改动限定在一个分派且目标明确时，在报告写 screen_case_index（上面的零基编号）；"
                        "涉及多个分派或证据不足则留空，直接跑全套。没有计数器时把硬件瓶颈写成假设。\n")
    from harness.experience.lessons import lessons_text, route_text
    from harness.contract import prompt_block
    directive += prompt_block(contract_profile(cfg)) + route_text(cfg.slug)
    if st.no_gain_rounds >= plateau_n:
        # 停滞时才附练习赛迁移经验（≤1400 字符；没有同名/同家族题时为空）；反思轮每次都附
        directive += lessons_text(cfg.slug)
    directive += iteration_guide()
    if getattr(cfg, "gpu_worker", None):
        tpl = REMOTE_TOOLS.sub(lambda _: REMOTE_TOOLS_TEXT, tpl)
        tpl = _re.sub(r"\n局部代码还在生成时.*\Z", "\n", tpl, flags=_re.S)
    return lean_block(cfg) + tpl.format(solution=cfg.solution, problem_dir=f"problems/{cfg.slug}", contest=cfg.contest,
                      slug=cfg.slug, lang=cfg.lang, best_line=best, t_std_ms=cfg.t_std_ms or "未知",
                      digest=digest_text, profile=profile_text, directive=directive,
                      search_policy=("用 A 轨证据筛选一个最有希望加速的改动，预测逐用例与总耗时。"
                                     if getattr(cfg, "gpu_worker", None) else "优先选择预期总耗时降低至少 10% 的结构性改动。"),
                      champions=champions_text(case_champions(st.recent), Path(cfg.solution).suffix, cfg.slug))


def has_local_gpu() -> bool:
    return shutil.which("nvidia-smi") is not None and shutil.which("nvcc") is not None


_LIMITS_CACHE: dict = {}


def observed_limits() -> tuple[float, float]:
    """(平台上实测到的最高有效带宽 bytes/μs, 最小 kernel 耗时 μs)，所有题的官方成绩一起算。
    流量取自 A 轨的 min_bytes，耗时取官方逐用例时间。没有数据时用标称带宽 × HARNESS_BW_EFF（0.92）与 3 μs。"""
    from harness.sol.specs import H20
    if _LIMITS_CACHE.get("at", 0) > time.time() - 600:
        return _LIMITS_CACHE["value"]
    bw, launch = 0.0, None
    try:
        lines = ROUNDS_LOG.read_text().splitlines()
    except OSError:
        lines = []
    for line in lines:
        if '"min_bytes"' not in line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("backend") != "platform" or row.get("decision") not in ("keep", "tie", "lose"):
            continue
        sizes = {c.get("name"): c.get("min_bytes") for c in row.get("local_cases") or []}
        for case in row.get("cases") or []:
            nbytes, t = sizes.get(case.get("name")), case.get("runtime_us")
            if not isinstance(t, (int, float)) or t <= 0 or not nbytes:
                continue
            if nbytes >= 32e6:
                bw = max(bw, nbytes / t)
            launch = t if launch is None else min(launch, t)
    default = H20.dram_bw_tbs * 1e6 * float(os.getenv("HARNESS_BW_EFF", "0.92"))
    value = (bw or default, launch or 3.0)
    _LIMITS_CACHE.update(at=time.time(), value=value)
    return value


def champion_official_cases(st) -> list:
    return next((row["cases"] for row in reversed(st.recent)
                 if row.get("decision") == "keep" and row.get("backend") == "platform" and row.get("cases")), [])


def headroom_rows(cfg, local_cases, official_cases=()) -> list[dict]:
    """逐用例的下限、剩余空间与形状事实。

    下限优先用 H20 上实测的“同流量显存拷贝”耗时（copy_us，与 solution 同一计时方法，A 轨对 A 轨比较）；
    没有实测值时退回理论值：最少流量 ÷ H20 标称带宽（有 flops 时取与算力下限的较大者）。"""
    from harness.sol.specs import H20
    official = {case.get("name"): case.get("runtime_us") for case in official_cases or []}
    dtype = getattr(cfg, "compute_dtype", None) or "fp32"
    near = float(os.getenv("HARNESS_NEAR_LIMIT", "0.95"))
    rows = []
    for index, case in enumerate(local_cases or []):
        local, off = case.get("median_us"), official.get(case["name"])
        compute = (case["flops"] / (H20.peak_tflops.get(dtype, H20.peak_tflops["fp32"]) * 1e6)
                   if case.get("flops") else 0.0)
        # 2026-11-26 实测：torch 的显存拷贝比调好的 kernel 还慢（selu 8192² 拷贝 167 μs、kernel 152 μs），
        # 不能当下限。只有拷贝确实更快时才用它；否则用 标称带宽 × 可达比例（HARNESS_BW_EFF，默认 0.92）。
        # 再修正（同日）：0.92×标称（3.70 TB/s）比任何实测都高，大用例显得还剩十几 μs，换写法轮因此一直盯着
        # 已到顶的大用例。改用平台上实际测到过的最高有效带宽（目前约 3.6 TB/s）和最小 kernel 耗时（启动开销）。
        bw, launch = observed_limits()
        practical = max(case.get("min_bytes", 0) / bw, launch if case.get("min_bytes") else 0.0)
        # D2D 拷贝在各种尺寸上都比好 kernel 慢（67 MB 只有 2.6 TB/s），不再使用 copy_us。
        measured = off or local
        floor, kind = max(practical, compute), ("实测" if _LIMITS_CACHE.get("value", (0,))[0] else "理论")
        if not isinstance(measured, (int, float)) or measured <= 0:
            continue
        rows.append(dict(index=index, name=case["name"], measured=measured, official=off, local=local,
                         floor=floor, kind=kind, headroom=max(0.0, measured - floor) if floor else None,
                         efficiency=floor / measured if floor else None, near=bool(floor) and floor / measured >= near,
                         args=case.get("args") or [], mbytes=case.get("min_bytes", 0) / 1e6,
                         two_pass=((case.get("min_bytes", 0) + case["in_bytes"]) / bw) if case.get("in_bytes") else None))
    return rows


def headroom_lines(cfg, local_cases, official_cases=()):
    """逐用例：耗时、下限、还能省多少、形状事实。按还能省的 μs 排序。没有计数器时这是“下一刀砍哪”的主要依据。"""
    from harness.sol.specs import H20
    lines = []
    rows = headroom_rows(cfg, local_cases, official_cases)
    for row in sorted(rows, key=lambda r: -(r["headroom"] if r["headroom"] is not None else r["measured"])):
        where = "官方" if row["official"] else "A 轨"
        line = f"- #{row['index']} {row['name']}: {where} {row['measured']:.2f} μs"
        if row["official"] and isinstance(row.get("local"), (int, float)):
            line += f"（A 轨 {row['local']:.2f}）"
        if row["floor"]:
            bw, launch = observed_limits()
            label = (f"实测下限（平台见过的最高有效带宽 {bw / 1e6:.2f} TB/s，最小 kernel {launch:.2f} μs）"
                     if row["kind"] == "实测" else "可达下限（标称带宽的 92%）")
            line += (f" · {label} {row['floor']:.2f} μs · 还能省 {row['headroom']:.2f} μs"
                     f" · 达到下限的 {100 * row['efficiency']:.0f}%")
            if row["near"] and (leaderboard.gap(getattr(cfg, "slug", None)) or 0) <= 0.01:
                line += " · 优先级低：已接近实测极限，先做上面还有空间的用例"
            elif row.get("two_pass") and row["measured"] > 1.2 * row["floor"]:
                # D：统计量（最大值、平方和）没法和数据一起留在片上时，输入要读两遍，下限变成这个数
                line += (f" · 若输入要读两遍：下限 {row['two_pass']:.2f} μs"
                         + ("（已接近：要拿到更多必须改成只读一遍，调参数没用）" if row["measured"] <= 1.1 * row["two_pass"] else ""))
        if row["mbytes"]:
            per_sm = row["mbytes"] * 1e6 / H20.sms
            share = f"{per_sm / 1e6:.1f} MB" if per_sm >= 1e6 else f"{per_sm / 1e3:.0f} KB"
            line += (f"\n    形状：{'，'.join(row['args'][:4])} · 流量 {row['mbytes']:.1f} MB，"
                     f"平均每 SM {share}")
        lines.append(line)
    return lines


def near_limit(cfg, st) -> str | None:
    """整题已接近实测极限：剩余空间合计不到提交门槛的两倍。返回说明文字；否则 None。
    只用来调整方向（提示需要结构性改动），不停止搜索：没满分就一直优化。"""
    if (leaderboard.gap(getattr(cfg, "slug", None)) or 0) > 0.01:
        return None  # 榜首比我们快 1% 以上：“接近下限”只是相对我们自己见过的带宽
    rows = headroom_rows(cfg, st.best_local_cases)
    if not rows or any(r["kind"] != "实测" for r in rows) or not st.best_local_us:
        return None
    left = sum(r["headroom"] or 0 for r in rows)
    bar = submit_bar_us(st.best_local_us, st.champion_samples)
    if left < 2 * bar:
        return f"各用例合计只剩 {left:.2f} μs 可省（提交门槛 {bar:.2f} μs）"
    return None


SUBMIT_BAR_TEXT = """
## 什么时候送平台（驱动自动执行）
A 轨上候选只要比**同一次调用里重测的冠军**快，就去平台提交（不设门槛）。另外，逐用例比较时剔除变化在 ±1% 以内的用例后合计更快，也会提交：只改目标用例时，其他用例的测量抖动不会拖累你。
- **每轮都必须交出一个能编译的候选，不许以“没把握更快”为由退出。**
  拿不准哪种写法更快时，把 2–3 种写法都写进解文件，用 `constexpr int kVariant = 0; // @sweep 0,1,2` 选择，驱动一次全测。
- 换 cache hint、换 store 指令、改一个常量这类微调，放进 `@sweep` 一起扫，不要单独占一轮。
- predicted_total_us 照实预测。
"""

STRUCTURE_TEXT = """## 本轮是换写法轮（驱动安排：每 {every} 轮一次，或连续 2 轮无提升时）
目标用例：**#{index} {name}**（还能省约 {headroom:.1f} μs；形状 {args}）。报告里写 `screen_case_index: {index}`。
这一轮不做参数微调，**在解文件里同时放 3 种写法**，用变体开关选择：`constexpr int kVariant = 0; // @sweep 0,1,2`，
三种写法放在 `if constexpr (kVariant == 0) ... else if constexpr ...` 里。驱动在 H20 上一次编译、校验、计时，最快的写回，再和冠军比。
**尽量照搬已有的高性能实现，不要从零发明**（照搬既省 token 又更可靠）：
- **变体 0 = 当前冠军这条路径，原样不动**（作对照；写法库里的旧版本是在别的冠军阶段测的，耗时不可比，不要拿来当变体 0）。
- **变体 1 = 新移植**：从下面“参考实现目录”里挑一个**还没移植过**的仓库，照搬它处理这类形状的 kernel 结构。
  只用 `sed -n '起,止p' 文件` 读目录里标出的那几行，**不要读整个参考文件**（单个文件 50–115 KB，整读要几万 token）。
- **变体 2 = 组合**：变体 1 或写法库里某个写法（`problems/{slug}/variants/`）的主体，加上另一个参考里的一个具体手法（如 PyTorch 的 persistent warp、QuACK 的 cluster 拆行、vLLM 的 128 位打包）。
  参考都移植过之后，变体 1 改为你设计的新结构：改变一行交给谁（warp/CTA/cluster）、单遍还是两遍、搬运方式（向量读写/TMA 流水）或并行度。
- 三种写法的配置常量都标 `@sweep`；最优值在边上时驱动会自动外扩，不花 token。
- 解文件里如果还留着上一轮的落选写法（kVariant 已固定的分支），先删掉：它们已经存进写法库，不会丢。
按形状写，但不要打表：
- 分派条件用**形状特征**：归约轴是否连续、行长所在档位、行数相对 SM 数的多少、对齐与整除；特征相同的形状共用一条路径。
  **不要按某个测试用例的精确元素总数或完整形状分派**（例如 `count == 6144u * 4096u`），比赛可能有隐藏用例，打表式写法有被取消的风险。
- 必须保留一条对任意形状都正确的通用兜底路径。
- 报告里加一行 `variants:`，写清每个编号的写法和来源仓库，例如 `0=库 r123_v1 CTA 一行两遍; 1=quack cluster 拆行; 2=pytorch warp 一行 + vllm 128 位打包`。

### 写法库（各写法在用例上的实测，只记事实；只作变体 2 的素材）
{library}

### 参考实现目录（可复制的参考；按行号读）
{refs}
"""


INCUBATION_TEXT = """## 本轮是孵化轮：打磨挑战者写法（第 {n}/{limit} 轮）
工作区里的解文件是**挑战者分支**，不是冠军：用例 #{index} 走的是新写法「{desc}」，其他分派和冠军相同。
它在用例 #{index} 上目前最好 {best:.2f} μs，冠军 {ref:.2f} μs（差 {gap:+.2f} μs）。新写法第一版通常没调过，慢在配置而不是结构。
{diag}
- 只改用例 #{index} 走的这条路径，不要换成别的结构（换结构等下一次换写法轮）。
- 先按诊断判断慢在哪：grid 没铺满一波、每 SM 驻留 CTA 太少（寄存器或共享内存用太多）、同步太多；再改。
- 所有配置常量（线程数、每 CTA 行/列数、cluster 大小、流水级数、向量宽度）都标 `@sweep`，驱动在这个用例上扫完取最快。
- 报告里 screen_case_index 留空；比较对象是它自己之前的最好成绩，快过冠军就直接转正提交。
"""


def challenger_path(cfg) -> Path:
    return cfg.dir / "scratch" / "challenger.json"


def load_challenger(cfg) -> dict | None:
    try:
        data = json.loads(challenger_path(cfg).read_text())
    except (OSError, ValueError):
        return None
    return data if data.get("active") and (REPO / data.get("source", "")).is_file() else None


def save_challenger(cfg, data: dict) -> None:
    path = challenger_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False))


def launch_text(launches) -> str:
    """E：一行启动诊断（来自 H20 上的 kineto 追踪，不需要计数器权限）。"""
    if not launches:
        return ""
    parts = []
    for k in launches[:2]:
        grid = k.get("grid") or [0, 0, 0]
        ctas = grid[0] * grid[1] * grid[2] if len(grid) == 3 else 0
        block = k.get("block") or [0, 0, 0]
        threads = block[0] * block[1] * block[2] if len(block) == 3 else 0
        text = f"{str(k.get('name', '?'))[:40]}: {ctas} 个 CTA × {threads} 线程"
        if k.get("regs"):
            text += f"，{k['regs']} 寄存器/线程"
        if k.get("smem") is not None:
            text += f"，共享内存 {k['smem'] / 1024:.0f} KB/CTA"
        if k.get("resident"):
            text += f"，每 SM 驻留 {k['resident']} 个 CTA，波数 {ctas / (78 * k['resident']):.2f}"
        if k.get("us"):
            text += f"，{k['us']:.1f} μs"
        parts.append(text)
    return "；".join(parts)


def incubation_text(cfg, st, ch: dict) -> str:
    limit = int(os.getenv("HARNESS_INCUBATE_ROUNDS", "3"))
    diag = launch_text(ch.get("launches"))
    diag = f"诊断（最近一次测量）：{diag}" if diag else "诊断：暂无启动信息。"
    return INCUBATION_TEXT.format(n=ch.get("rounds", 0) + 1, limit=limit, index=ch["case_index"],
                                  desc=ch.get("desc", "新写法"), best=ch["best_us"], ref=ch["ref_us"],
                                  gap=ch["best_us"] - ch["ref_us"], diag=diag)


def update_challenger(cfg, st, rec) -> None:
    """孵化轮结束：和它自己之前的最好比；快过冠军已经正常转正；连续几轮差距不缩小就放弃。"""
    ch = st.challenger
    st.challenger = None
    if not ch:
        return
    limit = int(os.getenv("HARNESS_INCUBATE_ROUNDS", "3"))
    note = None
    if rec.get("decision") == "keep":
        ch["active"] = False
        note = f"转正：成为新冠军（{rec.get('total_us')} μs）"
    else:
        rows = [r for r in rec.get("case_deltas") or [] if r.get("index") == ch["case_index"]]
        swept = [r for r in rec.get("sweep") or [] if r.get("chosen") and r.get("us")]
        cand = rows[0]["cand"] if rows else (swept[0]["us"] if swept else None)
        ref = rows[0]["ref"] if rows else ch["ref_us"]
        candidate = REPO / "archive/candidates" / cfg.slug / (rec["ts"] + Path(cfg.solution).suffix)
        if cand is not None and cand < ch["best_us"] and candidate.is_file():
            ch.update(best_us=cand, source=str(candidate.relative_to(REPO)))
            launches = [r.get("launches") for r in swept if r.get("launches")]
            if launches:
                ch["launches"] = launches[0]
        ch["ref_us"] = ref
        ch["gaps"] = ch.get("gaps", []) + [ch["best_us"] - ref]
        ch["rounds"] = ch.get("rounds", 0) + 1
        start = ch["gaps"][0]
        if ch["rounds"] >= limit and min(ch["gaps"][1:] or [start]) >= start - 0.1 * abs(start):
            ch["active"] = False
            note = f"放弃：{ch['rounds']} 轮后差距没有缩小（{start:+.2f} → {ch['gaps'][-1]:+.2f} μs）"
        elif ch["rounds"] >= 2 * limit:
            ch["active"] = False
            note = f"放弃：孵化 {ch['rounds']} 轮仍未快过冠军（差 {ch['gaps'][-1]:+.2f} μs）"
    save_challenger(cfg, ch)
    if note:
        path = cfg.dir / "structures.md"
        old = path.read_text() if path.is_file() else "# 换写法轮的实测记录（驱动维护）\n"
        path.write_text(old.rstrip("\n") + f"\n- r{rec['ts'][-6:]} 用例 #{ch['case_index']} · {ch.get('desc')} · {note}\n")


def structure_round_due(cfg, st) -> bool:
    if not getattr(cfg, "gpu_worker", None) or os.getenv("HARNESS_STRUCTURE_EVERY", "2") == "0":
        return False
    every = int(os.getenv("HARNESS_STRUCTURE_EVERY", "2"))
    return bool(st.best_local_cases) and (st.n_rounds % every == 0 or st.no_gain_rounds >= 2)


def structure_text(cfg, st) -> str:
    # 目标按官方耗时减实测下限选（同一口径）；带上官方逐用例时间，否则会用 A 轨时间（偏大）去比
    rows = [r for r in headroom_rows(cfg, st.best_local_cases, champion_official_cases(st)) if r["headroom"] is not None]
    if not rows:
        return ""
    target = max(rows, key=lambda r: r["headroom"])
    from . import refindex
    try:
        tried = set(json.loads(port_state(cfg).read_text()).get("tried", []))
    except (OSError, ValueError):
        tried = set()
    try:
        refs_text = refindex.build(REPO, cfg.slug, tried) or "（没有可复制的参考）"
    except Exception as exc:  # noqa: BLE001 —— 目录只是辅助
        refs_text = f"（目录生成失败：{exc}）"
    return STRUCTURE_TEXT.format(every=os.getenv("HARNESS_STRUCTURE_EVERY", "2"), index=target["index"],
                                 name=target["name"], headroom=target["headroom"],
                                 args="，".join(target["args"][:3]) or "见下表", slug=cfg.slug,
                                 library=library_text(cfg, target["index"]), refs=refs_text)


def library_text(cfg, case_index: int, limit: int = 8) -> str:
    """structures.md 里与目标用例相关的写法，按耗时从快到慢；其他用例的只列条数。"""
    import re
    path = cfg.dir / "structures.md"
    if not path.is_file():
        return "（还没有。本轮三种写法测完后会自动入库。）"
    rows, others = [], 0
    for line in path.read_text().splitlines():
        m = re.search(r"用例 #(\d+|全套) · .* · ([\d.]+) μs", line)
        if not line.startswith("- "):
            continue
        if m and m[1] == str(case_index):
            rows.append((float(m[2]), line))
        elif m and m[1] == "全套":
            rows.append((float(m[2]) + 1e6, line))
        else:
            others += 1
    rows.sort()
    text = "\n".join(line for _, line in rows[:limit]) or "（这个用例还没有入库的写法）"
    return text + (f"\n（另有 {others} 条其他用例或失败的记录见 problems/{cfg.slug}/structures.md）" if others else "")


def record_structures(cfg, rec, report, rows, case_index, reference_us=None, may_create=True) -> None:
    """换写法轮的实测结果：每种写法在目标用例上多快。只记事实，供以后各轮参考（讲义第 15 页：留具体结果，不留总结）。"""
    import re
    names = dict(re.findall(r"(\d+)\s*[=:：]\s*([^;；]+)", report.get("variants") or ""))
    lines = []
    candidate = REPO / "archive/candidates" / cfg.slug / (rec["ts"] + Path(cfg.solution).suffix)
    text = candidate.read_text() if candidate.is_file() else ""
    library = cfg.dir / "variants"
    for row in rows or []:
        m = re.search(r"kVariant\w*=(\d+)", row.get("label", ""))
        if not m:
            continue
        what = names.get(m[1], f"变体 {m[1]}").strip()
        value = f"{row['us']:.2f} μs" if row.get("us") else f"失败（{row.get('status')}）"
        where = f"archive/candidates/{cfg.slug}/{rec['ts']}"
        if row.get("us") and text:
            # 写法库：把这个变体单独存一份（只把开关固定成它），以后直接拷来用，不用再移植
            library.mkdir(parents=True, exist_ok=True)
            single = re.sub(r"(\bkVariant\w*\s*=\s*)\d+", lambda mm: mm[1] + m[1], text, count=1)
            target = library / f"r{rec['ts'][-6:]}_v{m[1]}{candidate.suffix}"
            target.write_text(single)
            where = str(target.relative_to(REPO))
        lines.append(f"- r{rec['ts'][-6:]} 用例 #{case_index if case_index is not None else '全套'} · {what} · {value}"
                     + ("（本轮最快）" if row.get("chosen") else "") + f" · {where}")
    if may_create and reference_us and case_index is not None:
        # A：新写法第一版几乎总比调过几十轮的冠军慢。最快的新写法（变体 0 是冠军本身，不算）进孵化期，
        # 之后几轮专门打磨它，而不是测一次就扔。
        fresh = [r for r in rows or [] if r.get("us") and not re.search(r"kVariant\w*=0\b", r.get("label", ""))]
        if fresh and not load_challenger(cfg):
            best = min(fresh, key=lambda r: r["us"])
            vid = re.search(r"kVariant\w*=(\d+)", best["label"])[1]
            source = library / f"r{rec['ts'][-6:]}_v{vid}{candidate.suffix}"
            if best["us"] > reference_us and source.is_file():
                save_challenger(cfg, {"active": True, "source": str(source.relative_to(REPO)), "case_index": case_index,
                                      "desc": names.get(vid, f"变体 {vid}").strip(), "best_us": best["us"],
                                      "ref_us": reference_us, "gaps": [best["us"] - reference_us], "rounds": 0,
                                      "launches": best.get("launches")})
                lines.append(f"- r{rec['ts'][-6:]} 用例 #{case_index} · {names.get(vid, vid)} 进入孵化期"
                             f"（{best['us']:.2f} vs 冠军 {reference_us:.2f} μs）")
    # 报告里点到名字的参考仓库记为“已移植”，下次换下一个
    from harness import refs
    mentioned = (report.get("variants") or "").lower()
    for ref in refs.load(cfg.slug):
        if ref["repo"].split("/")[-1].lower() in mentioned:
            mark_ported(cfg, ref["repo"])
    if lines:
        path = cfg.dir / "structures.md"
        old = path.read_text() if path.is_file() else "# 换写法轮的实测记录（驱动维护）\n"
        path.write_text(old.rstrip("\n") + "\n" + "\n".join(lines) + "\n")


def sweep_hint() -> str:
    from .sweep import max_variants
    cap = max_variants()
    return (f"- **参数交给 H20 扫，不要靠猜。** 本轮写进代码的每个可调常量（tile 宽高、每线程元素数、每 block 行数/线程数、"
            f"流水级数、unroll、向量宽度、分派阈值）都在定义行尾加 `// @sweep v1,v2,...`（CuTe 用 `# @sweep ...`；"
            f"同一行最后一个字面量是当前值）。一个分派至少标 2 个参数，每个参数给 3–4 个值，组合数尽量接近 {cap}"
            f"（超过 {cap} 时驱动改为逐个参数扫再合并）。驱动在 H20 上一次编译并测完所有组合，在 screen_case_index 指定的用例上比较"
            "（没填就用全套），把最快的取值写回后再走正常筛选。扫描几乎不花 token，结构性改动和参数扫描放在同一轮。"
            "最优值落在范围边上时，驱动以后会自动往外扩，不用你再开一轮。\n")


SWEEP_HINT = None   # 兼容旧引用；用 sweep_hint()


def context_block(cfg: ProblemCfg, seed: Path) -> str:
    """把 agent 每轮都要读的小文件直接附在 prompt 里：省掉 2–3 次工具调用（每次调用都会重发整个上下文）。"""
    pd = cfg.dir
    parts = ["\n\n## 本题资料（已附全文或末尾，不要再用 cat / sed / rg 读这些文件；AGENTS.md 已由 CLI 自动加载）"]

    def add(title, path, limit, tail_lines=None):
        try:
            text = Path(path).read_text(errors="replace")
        except OSError:
            return
        if not text.strip():
            return
        if tail_lines:
            text = "\n".join(text.splitlines()[-tail_lines:])
        if len(text) > limit:
            text = ("…（前文省略）\n" + text[-limit:]) if tail_lines else (text[:limit] + "\n…（截断，需要时再读文件）")
        parts.append(f"\n### {title}\n~~~\n{text}\n~~~")

    add(f"problems/{cfg.slug}/insights.md（反思轮结论）", pd / "insights.md", 4000)
    add(f"problems/{cfg.slug}/wins_traps.md", pd / "wins_traps.md", 3000)
    add(f"problems/{cfg.slug}/structures.md（换写法轮的实测记录）", pd / "structures.md", 3000, tail_lines=30)
    add(f"problems/{cfg.slug}/fingerprints.md（各写法在目标用例上的 ncu 硬件指纹）", pd / "fingerprints.md", 2000, tail_lines=15)
    add(f"problems/{cfg.slug}/notes.md（最后 60 行）", pd / "notes.md", 4000, tail_lines=60)
    add(f"problems/{cfg.slug}/spec/problem_latex.md（题面）", pd / "spec" / "problem_latex.md", 5000)
    add(f"vendor/refs/tensara__problems/problems/{cfg.slug}/def.py（评测参考实现，语义与容差以它为准）",
        REPO / "vendor/refs/tensara__problems/problems" / cfg.slug / "def.py", 4000)
    add(f"{cfg.solution}（当前要改的解文件，全文）", seed, int(os.getenv("HARNESS_INLINE_SOLUTION_CHARS", "40000")))
    return "\n".join(parts) + "\n"


import re as _re
# Mac 上没有 nvcc：编译、修片段、seal 这些说明在远程模式下只会让 agent 白调一次工具，换成一句话。
REMOTE_TOOLS = _re.compile(r"## 生成与检查\n.*?(?=\n## 静态检查)", _re.S)
REMOTE_TOOLS_TEXT = ("## 生成与检查\n这台 Mac 没有 nvcc：编译、正确性、计时都由驱动在 H20 上做，本机只跑 "
                     "`python -m harness.lint` 和 `python -m harness.preflight --check-only`。"
                     "写 warp 分工流水线（`@schedule` v2）时才读 `docs/SCHEDULE_V2.md`。\n")


def lean_block(cfg: ProblemCfg) -> str:
    """没有本地 GPU 时（平台轨）收窄工具面：日志显示 agent 每轮把十几个只在 GPU 机上有用的命令都试一遍，
    还会加载 ~/.codex 里的 superpowers 等技能，白烧几万 token。"""
    if has_local_gpu() or os.environ.get("HARNESS_FULL_TOOLS"):
        return ""
    heading = ("## Mac 编码，驱动在远程 H20 评测" if getattr(cfg, "gpu_worker", None) else "## 本机没有 GPU（只靠平台评测）")
    from harness.sol.problems import REGISTRY
    tools = "`python -m harness.lint`、`python -m harness.preflight --check-only`（schedule/常量检查）"
    if cfg.slug in REGISTRY:
        tools += "、`python -m harness.sol`"
    return (heading + "——省 token 规则，优先于下文与 AGENTS.md\n"
            f"- 只用这些工具：{tools}。逐用例理论下限已附在下文，不必自己算。不要运行 harness.local / profile / probe / seal / forge / experience / evolve / refs，"
            "它们在这台机器上不可用或与本轮无关（失败语料与经验已附在本 prompt 里）。\n"
            "- 不要加载或阅读任何 skills / plugins（如 superpowers 的 brainstorming、code-review 等）。\n"
            "- 不要浏览 `harness/` 源码和 `docs/`；只有写 schedule v2 流水线时才读 `docs/SCHEDULE_V2.md`。\n"
            f"- 解文件、notes 末尾、insights、wins_traps、题面、def.py 已附在 prompt 末尾，不要再读；往 notes.md 只追加本轮 ≤15 行。\n"
            "- 尽量少调用工具：每次调用都会把整个上下文重发一遍。读完附件直接改代码，lint 一次，写报告，退出。\n"
            "- AGENTS.md 里“遇到歧义就退出”不适用于编码轮：没有把握时也要交候选（用变体开关把几种写法一起交给 H20 测）。\n"
            + (sweep_hint() if getattr(cfg, "gpu_worker", None) else "") +
            "- 当前解文件就是平台上最快的已验证版本，在它上面改；除非要合并逐形状冠军，不要翻 archive/ 里的旧候选。\n\n")


def iteration_guide() -> str:
    """ForgeKernel 竞赛 harness 发给 teacher 与 student 的同一份迭代审查指南（docs/knowledge/iquest/ITERATION_REVIEW.md）。
    约 1.2k token；HARNESS_ITERATION_GUIDE=0 关闭。末段指向交接包的链接在本仓库不可用，去掉。"""
    if os.getenv("HARNESS_ITERATION_GUIDE", "1") == "0":
        return ""
    try:
        text = (REPO / "docs/knowledge/iquest/ITERATION_REVIEW.md").read_text(encoding="utf-8")
    except OSError:
        return ""
    text = _re.sub(r"\n11 月 27 日的三组实验.*\Z", "\n", text, flags=_re.S)
    return "\n## 迭代审查指南（选实验、审查测量、决定是否提交）\n" + text.split("\n", 1)[1].strip() + "\n"


def render_reflect_prompt(cfg: ProblemCfg, n_rounds: int, digest_text: str, profile_text: str, rounds=()) -> str:
    tpl = (REPO / "harness/loop/reflect_prompt.md").read_text()
    champs = champions_text(case_champions(rounds), Path(cfg.solution).suffix, cfg.slug)
    from harness.experience.lessons import lessons_text, route_text
    from harness.contract import prompt_block
    return (lean_block(cfg) + tpl.format(problem_dir=f"problems/{cfg.slug}", slug=cfg.slug, solution=cfg.solution,
                      digest=digest_text, profile=profile_text, n_rounds=n_rounds, champions=champs)
            + prompt_block(contract_profile(cfg)) + route_text(cfg.slug) + lessons_text(cfg.slug) + iteration_guide())


def update_wins_traps(path: Path, decision: str, report: dict, total_us: float | None) -> None:
    text = path.read_text() if path.exists() else ""
    if "## traps" not in text:  # 种子 agent 可能写了空文件或别的格式（2026-11-25 每轮都在这里崩）
        text = "## wins\n" + "\n".join(l for l in text.splitlines() if l.startswith("- ")) + "\n\n## traps\n"
    wins_part, traps_part = text.split("## traps", 1)
    wins = [l for l in wins_part.splitlines() if l.startswith("- ")]
    traps = [l for l in traps_part.splitlines() if l.startswith("- ")]
    if decision == "keep" and report.get("conclusion_if_win"):
        wins.insert(0, f"- ({total_us:.1f} μs) 待复验：{report['conclusion_if_win']}")
    elif decision == "lose" and report.get("conclusion_if_loss"):
        traps.insert(0, f"- [{decision}] 待复验：{report['conclusion_if_loss']}")
    path.write_text("# wins & traps（驱动维护，agent 只读）\n\n## wins\n" + "\n".join(wins[:MAX_WINS])
                    + "\n\n## traps\n" + "\n".join(traps[:MAX_TRAPS]) + "\n")


PORT_TEXT = """## 本轮是移植轮（已连续 {n} 轮无提升，驱动自动触发）
不要在当前写法上继续微调。把开源强参考 **{repo}**（{license}）的实现**原样移植**进解文件，作为新的分派路径：
{files}
参考说明：{why}
- 保留它已验证的核心决策：一行交给 warp / CTA / cluster 的映射、每线程向量宽度与元素数、单遍还是两遍归约、grid 大小与持久化方式。
  参考是 CuTe DSL / PyTorch 框架代码而本题用 {lang} 时，移植的是这些结构和配置，去掉框架调用、内联需要的辅助函数。
- 它的每个配置常量（tile、每线程元素数、线程数、级数）都标上 `@sweep`，当前值用参考的默认值，再给 2–3 个相邻值。
- 参考覆盖不了的形状（例如尾部、跨步轴）继续走当前解里的原路径。
- 在解文件头保留原许可声明；license 为 NONE 的不能复制。
- screen_case_index 留空：驱动会跑全套，并逐用例对比移植版和当前冠军。
"""


def port_state(cfg) -> Path:
    return cfg.dir / "scratch" / "port.json"


def next_port(cfg) -> dict | None:
    """还没移植过、可以复制代码的 seed/oracle 参考；里程碑模式（oracle 只给 teacher）下不做。"""
    if os.getenv("HARNESS_PORT", "1") == "0":
        return None
    fs = forge_state()
    try:
        if fs and fs.context(cfg.slug):
            return None
    except Exception:  # noqa: BLE001
        return None
    from harness import refs
    try:
        tried = set(json.loads(port_state(cfg).read_text()).get("tried", []))
    except (OSError, ValueError):
        tried = set()
    for row in refs.load(cfg.slug):
        if (row.get("role") in ("seed", "oracle") and str(row.get("status", "")).startswith("ok")
                and str(row.get("license", "NONE")).upper() != "NONE" and row["repo"] not in tried):
            folder = str(refs.local_dir(row["repo"]).relative_to(REPO))
            files = [f for f in refs.files(cfg.slug, (row["role"],)) if f.startswith(folder)]
            if files:
                return {**row, "files": files}
    return None


def mark_ported(cfg, repo: str) -> None:
    path = port_state(cfg)
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        data = {}
    data["tried"] = sorted(set(data.get("tried", [])) | {repo})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False))


def add_trap(path: Path, line: str) -> None:
    """往 wins_traps.md 的 traps 段最前面插一条驱动自己得出的结论。"""
    update_wins_traps(path, "noop", {}, None)          # 规范化格式
    text = path.read_text()
    head, traps = text.split("## traps", 1)
    items = [l for l in traps.splitlines() if l.startswith("- ")]
    path.write_text(head + "## traps\n" + "\n".join([line, *items][:MAX_TRAPS]) + "\n")


def case_deltas(observations, sha: str, predicted: str | None = None) -> list[dict]:
    """候选与同一次调用里重测的冠军，逐用例比较（A 轨）。"""
    import re
    guess = {int(i): float(v) for i, v in re.findall(r"#(\d+)\s*[:：]\s*([-+]?\d+(?:\.\d+)?)", predicted or "")}
    best: list[dict] = []
    for item in observations or []:
        result = item.get("result") or {}
        if item.get("source_sha") != sha or item.get("role") != "candidate" or not result.get("reference_cases"):
            continue
        reference = {c["name"]: c["median_us"] for c in result["reference_cases"]}
        rows = []
        for case in result.get("cases") or []:
            if case.get("name") not in reference:
                continue
            ref = reference[case["name"]]
            delta = case["median_us"] - ref
            bar = max(0.003 * ref, 0.2)   # 只用于标“快/慢/不变”，不是提交门槛
            index = result.get("screen_case_index")
            index = index if index is not None else len(rows)
            rows.append(dict(index=index, name=case["name"], ref=ref, cand=case["median_us"], delta=delta,
                             verdict="快" if delta < -bar else "慢" if delta > bar else "不变",
                             predicted=guess.get(index)))
        if len(rows) > len(best):   # 有全套就用全套，否则用单用例预筛
            best = rows
    return best


def deltas_text(rows: list[dict]) -> str:
    if not rows:
        return ""
    parts = []
    for r in rows:
        text = f"#{r['index']} {r['ref']:.2f}→{r['cand']:.2f} μs（{r['delta']:+.2f}，{r['verdict']}）"
        if r["predicted"] is not None:
            text += f"[预测 {r['predicted']:+.1f}]"
        parts.append(text)
    verdict = ""
    if all(r["verdict"] == "不变" for r in rows):
        verdict = "\n  → 所有用例都没有超出噪声的变化：这次改动的资源不在关键路径上，别在同一方向继续猜。"
    elif any(r["verdict"] == "快" for r in rows) and any(r["verdict"] == "慢" for r in rows):
        verdict = "\n  → 有的用例快、有的用例慢：改动只对部分形状有利，可以只在受益的分派里保留它。"
    return "逐用例（候选 vs 同次重测的冠军，A 轨）：" + "；".join(parts) + verdict


def prediction_bias_text(rounds) -> str:
    rows = [r for r in rounds if isinstance(r.get("predicted_gain_us"), (int, float))
            and isinstance(r.get("actual_gain_us"), (int, float))][-8:]
    if len(rows) < 2:
        return ""
    predicted = sum(r["predicted_gain_us"] for r in rows) / len(rows)
    actual = sum(r["actual_gain_us"] for r in rows) / len(rows)
    return (f"\n## 预测偏差\n最近 {len(rows)} 轮：平均预测能省 {predicted:.1f} μs，A 轨实测平均 {actual:+.1f} μs（正=变快）。"
            "按这个偏差修正本轮预测；不确定时宁可少报。\n")


# ---------- 副作用部分 ----------

def _git(*args: str) -> str:
    # 一键模式下多道题的驱动并行运行，git index 必须串行使用。
    with eval_lock(REPO / ".git" / "harness-git.lock", timeout_s=600):
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout


def reference_block(cfg: ProblemCfg, inputs: list, *, milestone: bool) -> str:
    """开源强参考（harness.refs）：只读放进工作副本，prompt 里列出路径与许可。
    有里程碑时遵守 ForgeKernel L0 边界：oracle 文件只给 teacher，学生只看 spec/related。"""
    from harness import refs
    rows = [r for r in refs.load(cfg.slug) if str(r.get("status", "")).startswith("ok")]
    if not rows:
        return ""
    roles = ("spec", "related") if milestone else ("seed", "oracle", "related", "spec")
    paths = refs.files(cfg.slug, roles)
    inputs.extend(Path(x) for x in paths)
    lines = [f"- {r['repo']}@{str(r.get('commit', ''))[:10]} [{r['role']}, {r.get('license')}]：{r.get('why', '')[:160]}"
             for r in rows if r.get("role") in roles]
    return ("\n\n## 开源强参考（只读，在工作副本 vendor/refs/ 下；见 problems/{s}/refs.toml）\n".format(s=cfg.slug)
            + "\n".join(lines) + "\n" + "\n".join(f"  - {x}" for x in paths[:20])
            + "\n优先借鉴它们已验证的结构（tile、流水线、访存布局）；复制代码须在解文件头保留原许可声明；"
              "license 为 NONE 的只能读、不能复制。spec 是平台同源的题目定义（签名、shape、容差）。\n")


def agent_template(agent: str, tier: str = "hard") -> list[str]:
    """难任务用 [agent]，简单任务优先用 ["agent@easy"]（没配就退回 [agent]）。"""
    table = tomllib.loads((REPO / "harness/loop/agents.toml").read_text())
    return table.get(f"{agent}@{tier}", table[agent])["cmd"]


def run_agent(agent: str, prompt: str, timeout_s: int, log: Path, cfg: ProblemCfg, outputs: set[str], *, rounds=(), seed=None, candidate=None, destinations=None, tier: str = "hard") -> int:
    tpl = agent_template(agent, tier)
    from .zoo import retrieve
    hits = retrieve(REPO, cfg, seed or REPO / cfg.solution)
    if hits:
        prompt += "\nCross-problem measured kernels (transfer hypotheses only): " + str(hits)
    log.parent.mkdir(parents=True, exist_ok=True)
    pd = cfg.dir.relative_to(REPO)
    inputs = ["AGENTS.md", "CLAUDE.md", cfg.solution, pd / "notes.md", pd / "insights.md",
              pd / "wins_traps.md", pd / "scalar.ref", pd / "epilogue.ref", pd / "problem.toml", pd / "local.py", pd / "scratch" / "profile_best.txt"]
    if cfg.slug != "gemm-relu":
        inputs.append(Path("problems/gemm-relu/solution/solution").with_suffix(Path(cfg.solution).suffix))
    inputs.extend(path for path, _ in hits)
    from harness.evolve.corpus import related
    from .zoo import mechanisms
    try:
        _, sch = lower((seed or REPO / cfg.solution).read_text(), cfg.lang)
    except (OSError, ValueError):
        sch = None
    tags = mechanisms(sch) if sch else set()
    fs = forge_state()
    milestone_block = fs.context(cfg.slug) if fs else None
    if milestone_block:
        prompt += "\n\n" + milestone_block
        inputs.append(Path("problems") / cfg.slug / "milestone.md")
    prompt += reference_block(cfg, inputs, milestone=bool(milestone_block))
    inputs_out = []
    try:  # 附加上下文只是锦上添花：坏一条记录不能让整轮（乃至整道题）崩掉（2026-11-25 promote 的 None 格式化）
        # 之前这些附加段落在命令生成之后才拼上去，从未真正发给 agent；现在发送，但限制长度。
        prompt += cross_run_context(cfg, seed or REPO / cfg.solution, tags, inputs_out, hot=prompt,
                                    query_extra=milestone_block or "")[:int(os.getenv("HARNESS_CROSS_RUN_CHARS", "2500"))]
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"warn": "cross_run_context", "error": repr(exc)[:300]}), flush=True)
    inputs.extend(inputs_out)
    fails = related(REPO, cfg.slug, tags)
    if fails:
        prompt += ("\n失败语料（保留的具体 kernel、父代和 diff；读源码与 diff，不要只看原因）：\n" + "\n".join(
            f"- {f['path']}/ [{f['kind']}] {str(f['reason'])[:140]}" for f in fails))
        for f in fails:
            inputs.extend(p.relative_to(REPO) for p in (REPO / f["path"]).iterdir() if p.is_file())
    for directory in (REPO / "harness", cfg.dir / "spec"):
        inputs.extend(p.relative_to(REPO) for p in directory.rglob("*")
                      if p.is_file() and "__pycache__" not in p.parts)
    inputs.extend(p.relative_to(REPO) for p in (REPO / "docs/knowledge").glob("*.md"))
    # 写 TMA / mbarrier 流水线必须按 schedule v2 规范（手写会被 lint 拒绝），规范和示例必须在工作副本里。
    # 2026-11-26：缺这两个文件，selu 的 codex 两轮以“同步规范缺失”为由放弃 TMA 方向。
    for extra in ("docs/SCHEDULE_V2.md", "problems/gemm-relu/seeds/tma_pipeline.cu"):
        if (REPO / extra).is_file():
            inputs.append(Path(extra))
    if (cfg.dir / "variants").is_dir():   # 写法库：换写法轮的变体 0 从这里拷
        inputs.extend(p.relative_to(REPO) for p in sorted((cfg.dir / "variants").iterdir()) if p.is_file())
    if (cfg.dir / "structures.md").is_file():
        inputs.append(pd / "structures.md")
    archive = REPO / "archive" / "candidates" / cfg.slug
    incumbent_row = next((r for r in reversed(rounds) if r.get("decision") == "keep"), None)
    if incumbent_row and incumbent_row.get("ts"):
        inputs.append((archive / (incumbent_row["ts"] + Path(cfg.solution).suffix)).relative_to(REPO))
    for row in rounds[-8:]:
        if row.get("evidence"):
            inputs.append(row["evidence"])
        if row.get("ts"):
            inputs.append((archive / (row["ts"] + Path(cfg.solution).suffix)).relative_to(REPO))
    suffix = Path(cfg.solution).suffix  # 逐形状冠军的源码也要能读到，才能做形状分派合并
    for c in case_champions(rounds):
        f = archive / f"{c['ts']}{suffix}"
        if f.is_file():
            inputs.append(f.relative_to(REPO))
    cmd = [c.replace("{prompt}", prompt) for c in tpl]
    return session(REPO, inputs, outputs, cmd, timeout_s, log,
                   overrides={cfg.solution: seed} if seed else {},
                   destinations=({cfg.solution: candidate, **(destinations or {})} if candidate else {}))


def cross_run_context(cfg: ProblemCfg, parent: Path, tags: set, files: list, hot: str = "",
                      target_case: str | None = None, query_extra: str = "") -> str:
    """Reference generation (ForgeKernel-style) + experience-graph retrieval (KOPE-style), with the
    concrete sources they cite added to the agent's workspace."""
    import re
    from harness import promote
    from harness.experience import build as build_graph, retrieve
    text = ""
    ref = promote.context(REPO, cfg.slug)
    if ref:
        text += "\n\n" + ref
        gens = promote.chain(REPO, cfg.slug)
        files.append(Path(gens[-1]["kernel"]))
    if cfg.warm_cap > 0 or cfg.cold_cap > 0:
        from harness.experience import Budget, tokens
        budget = Budget(window=cfg.context_window, warm_cap=cfg.warm_cap, cold_cap=cfg.cold_cap,
                        system=Budget.system + sum(tokens(p.read_text()) for p in [REPO / "AGENTS.md"] if p.is_file()))
        try:
            rep = retrieve(build_graph(REPO, ROUNDS_LOG), operator=cfg.slug, lang=cfg.lang,
                           incumbent_sha=hashlib.sha256(parent.read_bytes()).hexdigest(), tags=tags,
                           hot_tokens=tokens(hot + text), budget=budget, target_case=target_case)
        except (OSError, ValueError) as exc:
            rep = {"text": f"(experience retrieval unavailable: {exc})", "cited": []}
        if rep.get("feasible") is False:
            text += f"\n\n(经验检索未注入：hot 负载 {rep['H']} tokens 超过知识预算 B_k={rep['B_k']})"
        elif rep.get("text"):
            text += "\n\n" + rep["text"]
        for rel in rep.get("cited", []):
            p = REPO / rel
            files.extend(q.relative_to(REPO) for q in (p.iterdir() if p.is_dir() else [p]) if q.is_file())
        # cold tier, remaining capacity: ForgeKernel's mechanism KB (pointers, H100-certified)
        try:
            from harness.forge import kb as forge_kb
        except ImportError:
            forge_kb = None
        room = cfg.cold_cap - rep.get("cold_tokens", 0)
        if forge_kb and room > 80 and rep.get("feasible", True):
            inc = None
            try:
                inc = build_graph(REPO, ROUNDS_LOG).incumbent(cfg.slug, hashlib.sha256(parent.read_bytes()).hexdigest())
            except (OSError, ValueError):
                pass
            terms = forge_kb.query_terms(" ".join(tags), " ".join(inc.diagnosis) if inc else "", query_extra)
            kb_text, kb_files = forge_kb.retrieve(terms, room)
            if kb_text:
                text += "\n\n" + kb_text
                files.extend(Path(p) for p in kb_files)
    facts = REPO / "docs/knowledge/facts.json"
    if facts.is_file():
        files.append(facts.relative_to(REPO))
    return text


def forge_state():
    """harness.forge.state, or None when vendor/forgekernel is absent (milestone mode then stays off)."""
    try:
        from harness.forge import state
        return state
    except ImportError:
        return None


def m0_frozen_reason(cfg: ProblemCfg, schedule) -> str | None:
    fs = forge_state()
    try:
        return fs.check_frozen(cfg.slug, schedule) if fs else None
    except (OSError, ValueError, KeyError):
        return None


def record_case(cfg: ProblemCfg, row: dict) -> None:
    """KOPE memory update U(M, s, a, y): one Case + Journal entry per attempt, failures included."""
    from harness.experience import record_round
    try:
        record_round(REPO, dict(row, slug=cfg.slug, lang=cfg.lang), ROUNDS_LOG)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"[experience] case not recorded: {exc}", file=sys.stderr)


def rule_findings(cfg: ProblemCfg, candidate: Path, schedule) -> list[dict]:
    """Active verifier rules (harness/rules/active) on the lowered candidate."""
    from harness import rules
    try:
        return rules.run(candidate.read_text(), cfg.lang, (schedule or {}).get("plan"))
    except Exception as exc:  # noqa: BLE001 - a broken rule must not stop the search
        return [dict(rule="harness", severity="warning", line=0, message=f"rule engine failed: {exc}")]


def record_failure(cfg: ProblemCfg, rec: dict, candidate: Path, parent: Path | None, schedule):
    """Keep the concrete failing kernel (+ parent and diff) in archive/failures."""
    from harness.evolve.corpus import record
    try:
        return record(REPO, cfg, rec, candidate, parent, schedule=schedule)
    except OSError:
        return None


def _json_tail(stdout: str) -> dict | None:
    for line in reversed(stdout.splitlines()):
        try:
            result = json.loads(line)
        except ValueError:
            continue
        if isinstance(result, dict):
            return result
    return None


def contract_profile(cfg, repo: Path | None = None) -> dict | None:
    """当前题目合同（harness.contract，ForgeKernel 风格）。HARNESS_CONTRACT=0、没有 problem.toml 或出错时
    返回 None（退回旧行为）。"""
    if cfg is None or os.getenv("HARNESS_CONTRACT", "1") == "0":
        return None
    repo = REPO if repo is None else repo
    if not (repo / "problems" / cfg.slug / "problem.toml").is_file():
        return None
    try:
        from harness.contract import sync
        return sync(cfg.slug, repo)
    except Exception as exc:  # 合同是附加约束：坏了不能让搜索停下
        print(json.dumps({"contract": "unavailable", "reason": str(exc)[:200]}), file=sys.stderr, flush=True)
        return None


def contract_tag(cfg) -> dict:
    profile = contract_profile(cfg)
    return {"contract_version": profile["contract_version"], "scoring_key": profile["scoring_key"]} if profile else {}


def platform_eval(cfg: ProblemCfg, file: Path, mode: str = "submit", repeat: int = 0) -> dict:
    # 提交只经稳定层：名额上限、记账、出错熔断都在 autosubmit 里强制执行。
    def call(n):
        cmd = [sys.executable, "-m", "autosubmit", mode, "--contest", cfg.contest, "--problem", cfg.slug,
               "--lang", cfg.lang, "--file", str(file), *(("--repeat", str(n)) if n and mode == "submit" else ())]
        p = subprocess.run(cmd, cwd=REPO, stdout=subprocess.PIPE, text=True)
        out = _json_tail(p.stdout) or {"status": "DriverError", "reason": f"platform CLI exit {p.returncode}"}
        if out.get("error"):
            out["reason"] = out["error"][:600]
        return out

    result = call(repeat)
    profile = contract_profile(cfg) if mode == "submit" and result.get("cached") else None
    if profile is not None:
        from harness.contract import row_comparable
        from autosubmit.budget import determined_results
        if not row_comparable(cfg.slug, result, profile, REPO):
            # 同源码的旧成绩属于旧计分口径（例如 T_std 变了）：按 ForgeKernel 在新口径下重新测一次
            sha = hashlib.sha256(file.read_bytes()).hexdigest()[:16]
            again = call(len(determined_results(cfg.contest, cfg.slug, sha)) + 1)
            again["rebaselined_from"] = result.get("submission_id")
            result = again
    return result


def local_eval(cfg: ProblemCfg, file: Path, case_index=None, reference=None) -> dict:
    if cfg.gpu_worker:
        return cfg.gpu_worker.evaluate(cfg, file, case_index=case_index, reference=reference)
    try:
        p = subprocess.run([sys.executable, "-m", "harness.local", "all", "--problem", cfg.slug,
                            "--file", str(file), "--lang", cfg.lang,
                            *(("--case-index", str(case_index)) if case_index is not None else ()),
                            *(arg for tool in cfg.sanitizers for arg in ("--sanitize", tool))],
                           cwd=REPO, capture_output=True, text=True, timeout=600 + 180 * len(cfg.sanitizers))
    except subprocess.TimeoutExpired:
        return {"status": "Timeout", "reason": "local evaluator timed out"}
    res = _json_tail(p.stdout) or {"status": "DriverError", "reason": p.stderr[-600:]}
    if p.returncode and str(res.get("status")).upper() == "ACCEPTED":
        return {"status": "DriverError", "reason": f"evaluator exited {p.returncode}"}
    if res.get("msg"):
        res["reason"] = res["msg"][-600:]
    if res.get("status") == "Wrong Answer":
        bad = [c for c in res.get("check", {}).get("cases", []) if not c["ok"]][:3]
        res["reason"] = "; ".join(f"{c['case']}: {c['msg']}" for c in bad)
    return res


_NCU_DISABLED: str | None = None   # 本机 ncu 第一次报“无权限/没装”后本会话不再尝试


def local_profile(cfg, file, index, case):
    global _NCU_DISABLED
    if os.getenv("HARNESS_NCU") == "0":
        return {"status": "skipped", "detail": "HARNESS_NCU=0"}
    if _NCU_DISABLED and not cfg.gpu_worker:
        return {"status": "unavailable", "detail": _NCU_DISABLED}
    if cfg.gpu_worker:
        return cfg.gpu_worker.evaluate(cfg, file, action="profile", case_index=index)
    cmd = [sys.executable, "-m", "harness.profile", "--json", "--nvtx-range", "harness_solution", "--",
           sys.executable, "-m", "harness.local", "once", "--problem", cfg.slug,
           "--file", str(file), "--lang", cfg.lang, "--case-index", str(index)]
    try:
        with eval_lock(Path.home() / ".kernel-harness-gpu.lock"):
            p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True,
                               timeout=int(os.getenv("HARNESS_NCU_TIMEOUT_S", "1500")))
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": "unavailable", "detail": str(exc)}
    data = _json_tail(p.stdout)
    if p.returncode or not data or data.get("status") != "collected":
        detail = (p.stderr or p.stdout or "no NCU output")[-500:]
        if any(m in detail for m in ("ERR_NVGPUCTRPERM", "ncu 无 GPU", "No such file or directory: 'ncu'")):
            _NCU_DISABLED = detail
        return {"status": "unavailable", "detail": detail}
    return data


def prescription_of(report: dict, candidate: Path) -> str | None:
    """本轮实际生效的处方 id。多个处方写成 kVariant 变体时，按扫描后定下的 kVariant 取对应那个。"""
    import re
    ids = re.findall(r"P-[a-z0-9]+", report.get("prescription") or "")
    by_variant = dict(re.findall(r"(\d+)\s*=\s*(P-[a-z0-9]+)", report.get("variants") or ""))
    if by_variant:
        try:
            m = re.search(r"\bkVariant\s*=\s*(\d+)", candidate.read_text(errors="replace"))
        except OSError:
            m = None
        if m and m[1] in by_variant:
            return by_variant[m[1]]
    return ids[0] if ids else None


def fingerprint_library(cfg, st, limit: int | None = None) -> list[str]:
    """⑦ 给冠军和写法库里最新的几个版本在目标用例上各测一份 ncu 指纹，写进 fingerprints.md。
    每个源码只测一次（scratch/fingerprinted.json 记 sha）。ncu 不可用时直接返回。"""
    if os.getenv("HARNESS_NCU") == "0" or not st.best_local_cases:
        return []
    rows = [r for r in headroom_rows(cfg, st.best_local_cases, champion_official_cases(st)) if r["headroom"] is not None]
    index = max(rows, key=lambda r: r["headroom"])["index"] if rows else max(
        range(len(st.best_local_cases)), key=lambda i: st.best_local_cases[i].get("median_us", 0))
    case = st.best_local_cases[index]
    done_path = cfg.dir / "scratch" / "fingerprinted.json"
    try:
        done = set(json.loads(done_path.read_text()))
    except (OSError, ValueError):
        done = set()
    limit = int(os.getenv("HARNESS_FP_LIBRARY", "4")) if limit is None else limit
    files = [("冠军", REPO / cfg.solution)]
    library = sorted((cfg.dir / "variants").glob("*"), key=lambda f: f.stat().st_mtime, reverse=True) \
        if (cfg.dir / "variants").is_dir() else []
    files += [(f"写法库 {f.name}", f) for f in library[:limit]]
    from harness.profile.memdiag import fingerprint
    written = []
    for label, path in files:
        if not path.is_file():
            continue
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha in done:
            continue
        data = cached_profile(cfg, path, index, case)
        if data.get("status") != "collected":
            if any(m in str(data.get("detail")) for m in ("ERR_NVGPUCTRPERM", "ncu 无 GPU", "'ncu'")):
                break   # 没有计数器权限：整个跳过
            continue
        fp = fingerprint(data, case)
        diagmem.append_fingerprint(cfg.dir, fp, label)
        done.add(sha)
        written.append(label)
    if written:
        done_path.parent.mkdir(exist_ok=True)
        done_path.write_text(json.dumps(sorted(done)))
    return written


_PROFILE_CACHE: dict = {}


def cached_profile(cfg, file, index, case):
    """同一源码、同一用例的 profile 只采一次（冠军每轮都要当对照，ncu 三次采样要几十秒到几分钟）。"""
    key = (cfg.slug, hashlib.sha256(Path(file).read_bytes()).hexdigest(), index)
    if key in _PROFILE_CACHE:
        return json.loads(json.dumps(_PROFILE_CACHE[key]))
    data = local_profile(cfg, file, index, case)
    if data.get("status") == "collected":
        if len(_PROFILE_CACHE) > 32:
            _PROFILE_CACHE.clear()
        _PROFILE_CACHE[key] = json.loads(json.dumps(data))
    return data


def reflect_round(cfg, rec, report, prediction, sink, deltas, candidate) -> str:
    """⑥ 自动复盘：agent 预测的指标（predicted_metrics）有没有按方向变 × 该用例有没有变快。
    结果写进 diag_memory.json / diagnosis_log.md；“指标变了但没变快”的处方在这个用例上不再推荐。"""
    from harness.profile.memdiag import reflect, render_reflection
    child, parent = sink.get("fingerprint"), sink.get("parent_fingerprint")
    if child:
        diagmem.append_fingerprint(cfg.dir, child, f"r{rec['ts'][-6:]} {(rec.get('hypothesis') or '')[:40]}")
    if not prediction or not child or not parent:
        return ""
    row = next((d for d in deltas or [] if d.get("name") == child.get("case")), None)
    if row is not None:
        faster = row.get("verdict") == "快"
    else:
        faster = child.get("time_us", 0) < 0.99 * (parent.get("time_us") or 0)
    pid = prescription_of(report, candidate)
    result = reflect(prediction, parent, child, faster, pid)
    if not result:
        return ""
    rec["reflection"] = {k: result[k] for k in ("verdict", "prescription", "case")}
    diagmem.record(cfg.dir, result, str(candidate.relative_to(REPO)) if candidate.is_relative_to(REPO) else None)
    return render_reflection(result)


def archive_feedback(cfg, file, ts, scope, schedule, observations, mode, previous_cases=(), parent_source=None,
                     parent_evidence=None, profile_candidate=True, prefer_index=None, sink=None):
    profile_fn = cached_profile if profile_candidate else lambda *args: {
        "status": "skipped", "detail": "candidate did not pass dual-track evaluation"}
    feedback = collect_feedback(cfg, file, schedule, observations, mode, profile_fn, previous_cases, parent_source,
                                prefer_index=prefer_index)
    if sink is not None:
        sink.update({k: feedback.get(k) for k in ("fingerprint", "parent_fingerprint", "diagnosis")})
    if profile_candidate and cfg.profile_memory and "case_index" in feedback["profile"]:
        cmd = [sys.executable, "-m", "harness.local.memory", "--problem", cfg.slug, "--file", str(file),
               "--case-index", str(feedback["profile"]["case_index"])]
        try:
            with eval_lock(Path.home() / ".kernel-harness-gpu.lock"):
                proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=620)
            feedback["memory_trace"] = _json_tail(proc.stdout) or {"status": "unavailable", "detail": proc.stderr[-500:]}
        except subprocess.TimeoutExpired:
            feedback["memory_trace"] = {"status": "unavailable", "detail": "memory trace timeout"}
    if parent_evidence and (REPO / parent_evidence).is_file():
        previous = json.loads((REPO / parent_evidence).read_text()).get("feedback", {})
        if parent_source and previous.get("source_sha") == hashlib.sha256(parent_source.read_bytes()).hexdigest():
            from harness.profile.paired import resource_deltas
            feedback["build_deltas"] = resource_deltas(previous["compiler"], feedback["compiler"])
    evidence = Path("archive/evidence") / cfg.slug / (ts + ".json")
    save_evidence(REPO / evidence, {"scope": scope, "observations": observations, "feedback": feedback})
    return str(evidence), compact(feedback)



def evaluate(cfg: ProblemCfg, file: Path, mode: str, st: State, margin: float, observations=None,
             *, before_platform=None, screen_case_index=None, cached_local=None) -> dict:
    expected_sha = hashlib.sha256(file.read_bytes()).hexdigest() if cfg and mode == "local+platform" else None
    from . import progress

    def same_candidate():
        return expected_sha is None or hashlib.sha256(file.read_bytes()).hexdigest() == expected_sha

    incumbent = REPO / cfg.solution if cfg else None
    # 远程 A 轨：冠军在同一次 SSH 调用里重测，候选只和这次的冠军比。
    rematch = bool(cfg and getattr(cfg, "gpu_worker", None) and mode == "local+platform" and incumbent.is_file()
                   and hashlib.sha256(incumbent.read_bytes()).digest() != hashlib.sha256(file.read_bytes()).digest())

    def measure(backend, source, role):
        if role == "candidate" and not same_candidate():
            return {"status": "DriverError", "reason": "candidate changed after evaluation began"}
        if (backend == "platform" and role == "candidate" and cfg is not None and st.best_total_us is not None
                and os.getenv("HARNESS_CONTRACT", "1") != "0"):
            # ForgeKernel next：提交接口字段未核实/有矛盾时不提交（resolve_contract）；候选须含已核实签名
            from harness.contract import missing_for_submission, signature_check
            profile = contract_profile(cfg)
            if profile is not None:
                if (missing := missing_for_submission(profile)):
                    return {"status": "Contract Unresolved",
                            "reason": "核实这些合同字段后再提交（python -m harness.contract update）：" + ", ".join(missing)}
                if (why := signature_check(profile, source.read_text(errors="replace"), cfg.lang)):
                    return {"status": "Contract Error", "reason": why}
        if backend == "platform" and st.submissions_left is not None:
            if st.submissions_left == 0:
                return {"status": "BudgetExhausted", "reason": "platform submission budget exhausted"}
            st.submissions_left -= 1
        worker = local_eval if backend == "local" else platform_eval
        if backend == "platform":
            progress.set_phase("平台 Submit（占 1 次提交）")
        elif role != "candidate" or not rematch:
            progress.set_phase("A 轨测量（H20）", quiet=True)
        if backend == "platform" and role == "repeat":
            progress.set_phase("官网结果在噪声内 → 同源码复测（占 1 次提交）")
            result = platform_eval(cfg, source, repeat=2)
        elif backend == "local" and cached_local is not None:
            result = cached_local.copy()
        elif backend == "local" and role == "candidate" and rematch:
            progress.set_phase("A 轨全套：候选 + 冠军同次重测（H20）")
            result = local_eval(cfg, source, reference=incumbent)
        else:
            result = worker(cfg, source)
        if (backend == "local" and st.best_local_environment is not None and "reference_total_us" not in result
                and decide(result, None, 0) == "keep"
                and result.get("environment") != st.best_local_environment):
            result = {"status": "DriverError", "reason": "GPU benchmark environment changed; restart search"}
        if observations is not None:
            observations.append({"role": role, "worker": backend,
                                 "source_sha": hashlib.sha256(source.read_bytes()).hexdigest(),
                                 "result": result.copy()})
        return result

    def screen():
        baseline_case = st.best_local_cases[screen_case_index]
        progress.set_phase(f"A 轨预筛：用例 #{screen_case_index}，与冠军同次比较（H20）")
        result = local_eval(cfg, file, screen_case_index, reference=incumbent if rematch else None)
        if decide(result, None, 0) == "keep":
            case, = result["cases"]
            reference_us = (result.get("reference_cases") or [{}])[0].get("median_us") or baseline_case["median_us"]
            if case["name"] != baseline_case["name"]:
                result = {"status": "DriverError", "reason": "targeted benchmark does not match the GPU baseline"}
            else:
                bar = case_bar_us(reference_us)
                result["screen_decision"] = decide(result, reference_us, bar / reference_us)
                result["screen_reference_us"] = reference_us
                result["submit_bar_us"] = bar
        result["backend"] = "local"
        result["screen_case_index"] = screen_case_index
        if observations is not None:
            observations.append({"role": "candidate", "worker": "local-target",
                                 "source_sha": hashlib.sha256(file.read_bytes()).hexdigest(), "result": result.copy()})
        return result

    def check_platform():
        if not same_candidate():
            return {"status": "DriverError", "reason": "candidate changed before platform Run"}
        progress.set_phase("A 轨更快 → 平台 Run 验证编译（不占提交）")
        return before_platform() if before_platform is not None else None

    promote = None
    if cfg is not None and incumbent is not None and os.getenv("HARNESS_PROMOTION", "forgekernel") == "forgekernel":
        def promote(result, repeat):
            return forgekernel_promotion(cfg, st, incumbent, file, result, repeat)
    review = None
    if (conditions := os.getenv("HARNESS_REVIEW_CONDITIONS", "").split()) and mode == "local+platform" \
            and incumbent is not None and incumbent.is_file():
        def review():
            progress.set_phase(f"送官网前成对复测：{' '.join(conditions)}，基线/候选轮流先跑（H20）")
            return review_confirm(cfg, incumbent, file, conditions)
    return run_evaluation(file, incumbent, mode, st, margin, measure,
                          eval_lock(Path.home() / ".kernel-harness-gpu.lock"), before_platform=check_platform,
                          targeted=screen if screen_case_index is not None else None, review=review,
                          promote=promote)


def forgekernel_promotion(cfg, st, incumbent: Path, candidate: Path, result: dict, repeat) -> dict:
    """ForgeKernel promote：只有 BETTER 才保留；UNCERTAIN 先同源码复测一次（HARNESS_UNCERTAIN_REPEAT=0 关），
    复测后仍不确定就 hold（记为 tie，保留旧冠军）；口径不可比也 hold。比较用两版各自同口径全部样本的中位数。"""
    from harness.contract import compare, official_samples
    if decide(result, None, 0) == "invalid" or st.best_total_us is None:
        return result
    profile = contract_profile(cfg)
    parent_sha = hashlib.sha256(incumbent.read_bytes()).hexdigest() if incumbent.is_file() else ""
    same = parent_sha == hashlib.sha256(candidate.read_bytes()).hexdigest()
    parent = official_samples(cfg.slug, cfg.contest, parent_sha, profile, REPO) if parent_sha else []
    if not parent:
        parent = [{"total_us": st.best_total_us, "points": st.best_points}]
    mine = [{"total_us": result["total_us"], "points": result.get("points"),
             "submission_id": result.get("submission_id")}]
    detail = compare(parent, mine, profile, same)
    if (detail["outcome"] == "UNCERTAIN" and os.getenv("HARNESS_UNCERTAIN_REPEAT", "1") != "0"
            and (st.submissions_left is None or st.submissions_left > 0)):
        again = repeat()
        if (decide(again, None, 0) != "invalid" and again.get("submission_id")
                and again.get("submission_id") != result.get("submission_id") and not again.get("cached")):
            mine.append({"total_us": again["total_us"], "points": again.get("points"),
                         "submission_id": again["submission_id"]})
            result["submission_ids"] = [s["submission_id"] for s in mine]
            result["samples_us"] = [s["total_us"] for s in mine]
            result["total_us"] = statistics.median(result["samples_us"])
            points = [s["points"] for s in mine if isinstance(s.get("points"), (int, float))]
            if len(points) == len(mine):
                result["points"] = statistics.median(points)
            detail = compare(parent, mine, profile, same)
            detail["repeated"] = True
        else:
            detail["repeat_failed"] = again.get("reason") or again.get("repeat_refused") or again.get("status")
    result["official_comparison"] = detail
    outcome = detail["outcome"]
    result["promotion_decision"] = ("keep" if outcome == "BETTER"
                                    else "lose" if outcome == "NO_CONFIRMED_GAIN" and detail.get("improvement", 0) < 0
                                    else "tie")
    return result


def review_eval(cfg: ProblemCfg, file: Path, cache: str) -> dict:
    """在指定 HARNESS_CACHE 下跑一次完整入口（远程 H20 通过请求 env 传过去，本机通过进程环境）。"""
    worker = getattr(cfg, "gpu_worker", None)
    if worker is not None:
        old = worker.env.get("HARNESS_CACHE")
        worker.env["HARNESS_CACHE"] = cache
        try:
            return local_eval(cfg, file)
        finally:
            if old is None:
                worker.env.pop("HARNESS_CACHE", None)
            else:
                worker.env["HARNESS_CACHE"] = old
    old = os.environ.get("HARNESS_CACHE")
    os.environ["HARNESS_CACHE"] = cache
    try:
        return local_eval(cfg, file)
    finally:
        if old is None:
            os.environ.pop("HARNESS_CACHE", None)
        else:
            os.environ["HARNESS_CACHE"] = old


def review_confirm(cfg: ProblemCfg, baseline: Path, candidate: Path, conditions: list[str]) -> dict:
    """ForgeKernel 风格的送测前复测：每个条件、每批各自独立运行，奇偶批交换先后，再按胜轮/MAD/最大回退项给建议。"""
    from harness.review import paired
    from harness.review.measure import measure as paired_measure
    groups = int(os.getenv("HARNESS_REVIEW_GROUPS", "3"))
    out = REPO / "archive/evidence/review" / f"{cfg.slug}-{time.strftime('%Y%m%d-%H%M%S')}"
    # 冻结源码：测量期间工作副本可能被改，复测的是这两份字节
    out.mkdir(parents=True, exist_ok=True)
    frozen_base, frozen_cand = out / ("baseline" + baseline.suffix), out / ("candidate" + candidate.suffix)
    shutil.copyfile(baseline, frozen_base)
    shutil.copyfile(candidate, frozen_cand)
    try:
        info = paired_measure(cfg.slug, frozen_base, frozen_cand, conditions=conditions, groups=groups, iters=0,
                              out_dir=out, runner=lambda _p, f, cache, _i: review_eval(cfg, f, cache))
        if not info["all_passed"] or not info["cases"]:
            # 任一条件下编译/正确性失败：和 ForgeKernel 一样直接放弃，不送官网
            return {"decision": "discard", "reason": "a paired run failed; see checks.log", "evidence": str(out)}
        log = Path(info["log"]).read_text()
        report = paired.confirm(Path(info["timings"]).read_bytes(), log, cases=info["cases"], groups=groups,
                                conditions=conditions)
        report["source"] = paired.verify_source_hashes(log, paired.sha256_file(frozen_base),
                                                       paired.sha256_file(frozen_cand))
        report["notes"] = paired.condition_split(report)
    except (paired.ReviewError, SystemExit) as exc:
        return {"decision": "retest", "reason": f"paired review incomplete: {exc}", "evidence": str(out)}
    report["evidence"] = str(out)
    return report


def lint_file(cfg: ProblemCfg, file=None) -> dict:
    p = subprocess.run([sys.executable, "-m", "harness.lint", "--lang", cfg.lang, str(file or cfg.solution)],
                       cwd=REPO, capture_output=True, text=True)
    return json.loads(p.stdout) if p.stdout.strip() else {"ok": False, "error": p.stderr}


def load_state(cfg: ProblemCfg, mode: str = "platform") -> State:
    history = [r for r in load_rounds(ROUNDS_LOG, cfg.slug)
               if r.get("lang", "cuda") == cfg.lang and r.get("mode") == mode
               and r.get("contest") == cfg.contest]
    return State(recent=history)


def compact_cases(cases):
    return [{k: v for k, v in case.items() if k != "samples_us"} for case in cases or []]


def reuse_platform_baseline(cfg: ProblemCfg, st: State, sha: str, schedule) -> bool:
    """平台就是最终评测：同一源码在同一比赛已有成绩时不再花提交名额重测。"""
    from harness.contract import row_comparable
    profile = contract_profile(cfg)
    prior = [r for r in st.recent if r.get("candidate_sha") == sha and r.get("slug") == cfg.slug
             and r.get("contest") == cfg.contest and r.get("mode") == "platform"
             and str(r.get("status")).upper() == "ACCEPTED" and r.get("total_us")
             and row_comparable(cfg.slug, r, profile, REPO)]
    if not prior:
        return False
    row = min(prior, key=lambda r: r["total_us"])
    st.scope = measurement_scope(cfg, "platform", REPO, None)
    st.n_rounds = sum(r.get("change_class") != "baseline" and not is_infra(r) for r in st.recent)
    st.no_gain_rounds = 0
    st.best_total_us, st.best_points, st.best_local_us = row["total_us"], row.get("points"), None
    print(json.dumps({"baseline": "reused", "total_us": row["total_us"], "points": row.get("points")}), flush=True)
    return True


def adopt_best_platform(cfg: ProblemCfg, st: State, sol: Path) -> bool:
    """父代 = 平台上已验证最快的候选。

    修复 2026-11-25 的事故：复测被去重 → 判 Unconfirmed，最快的候选没被采纳，解文件一直停在慢的种子上，
    每轮 agent 都要自己去 archive 里翻出快版本再移植。这里在启动时把它们找回来（只认首测 ACCEPTED 的）。"""
    def accepted(r):
        st_ = str(r.get("status")).upper()
        return st_ == "ACCEPTED" or (st_ == "UNCONFIRMED" and r.get("reason") == "missing distinct submission IDs")
    rows = [r for r in st.recent if r.get("slug") == cfg.slug and r.get("contest") == cfg.contest
            and r.get("mode") == "platform" and accepted(r) and isinstance(r.get("total_us"), (int, float))
            and r["total_us"] > 0 and r.get("candidate_sha") and r.get("ts")]
    from harness.contract import row_comparable
    profile = contract_profile(cfg)
    rows = [r for r in rows if row_comparable(cfg.slug, r, profile, REPO)]
    if not rows:
        return False
    best = min(rows, key=lambda r: r["total_us"])
    cur_sha = hashlib.sha256(sol.read_bytes()).hexdigest()
    if best["candidate_sha"] == cur_sha:
        return False  # 已经是它：交给 reuse_platform_baseline
    src = REPO / "archive/candidates" / cfg.slug / (best["ts"] + sol.suffix)
    if not src.is_file() or hashlib.sha256(src.read_bytes()).hexdigest() != best["candidate_sha"]:
        return False
    if not lint_file(cfg, src)["ok"]:
        return False
    shutil.copyfile(src, sol)
    st.scope = measurement_scope(cfg, "platform", REPO, None)
    st.n_rounds = sum(r.get("change_class") != "baseline" and not is_infra(r) for r in st.recent)
    st.no_gain_rounds = 0
    st.best_total_us, st.best_points, st.best_local_us = best["total_us"], best.get("points"), None
    row = {"ts": str(time.time_ns()), "scope": st.scope, **contract_tag(cfg), "slug": cfg.slug, "contest": cfg.contest, "mode": "platform",
           "lang": cfg.lang, "candidate_sha": best["candidate_sha"], "change_class": "baseline",
           "hypothesis": f"adopt fastest platform-accepted candidate {best['ts']}", "decision": "keep",
           "status": "ACCEPTED", "backend": "platform", "total_us": best["total_us"], "points": best.get("points"),
           "cases": best.get("cases"), "parent_ts": best["ts"]}
    st.recent.append(row)
    ROUNDS_LOG.parent.mkdir(exist_ok=True, parents=True)
    with ROUNDS_LOG.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    soft(row, "git_add", _git, "add", "--", cfg.solution)
    soft(row, "git_commit", _git, "commit", "-q", "-m", f"[{cfg.slug}] adopt {best['total_us']} us platform best", "--", cfg.solution)
    print(json.dumps({"baseline": "adopted", "from": best["ts"], "total_us": best["total_us"],
                      "points": best.get("points")}), flush=True)
    return True


def calibrate(local_cases, official_cases, rel=0.10, abs_us=2.0):
    """冠军在 A 轨与官方的逐用例对照。默认只告警：A 轨只用于“比冠军快”的相对比较。"""
    official = {case.get("name"): case.get("runtime_us") for case in official_cases or []}
    rows, bad = [], []
    for case in local_cases or []:
        ref = official.get(case["name"])
        if not isinstance(ref, (int, float)) or ref <= 0:
            continue
        ratio = case["median_us"] / ref
        rows.append({"name": case["name"], "official_us": ref, "a_us": round(case["median_us"], 2),
                     "ratio": round(ratio, 3)})
        if abs(case["median_us"] - ref) > max(rel * ref, abs_us):
            bad.append(f"{case['name']} 官方 {ref} / A 轨 {case['median_us']:.1f}")
    total_official = sum(r["official_us"] for r in rows)
    total_local = sum(r["a_us"] for r in rows)
    summary = (f"总计 官方 {total_official:.1f} μs / A 轨 {total_local:.1f} μs" if rows else "无官方逐用例数据")
    if bad:
        summary += "；偏差大：" + "；".join(bad[:4])
    return {"ok": bool(rows) and not bad, "summary": summary, "cases": rows}


def cached_remote_baseline(cfg, mode, rows, sha):
    if not cfg.gpu_worker:
        return None
    for row in reversed(rows):
        if row.get("candidate_sha") != sha or not row.get("evidence"):
            continue
        try:
            evidence = json.loads((REPO / row["evidence"]).read_text())
        except (OSError, ValueError):
            continue
        for item in evidence.get("observations", []):
            if item.get("worker") != "local" or item.get("source_sha") != sha:
                continue
            result = item["result"]
            env = result.get("environment", {})
            if (env.get("remote_runtime") == cfg.gpu_worker.runtime
                    and env.get("remote_bundle") == cfg.gpu_worker.bundle_id
                    and evidence.get("scope") == measurement_scope(cfg, mode, REPO, env)
                    and decide(result, None, 0) == "keep"):
                return result
    return None


def baseline(cfg: ProblemCfg, mode: str, st: State) -> None:
    """Measure the actual checked-out parent when starting a search (also after switching GPUs)."""
    from . import progress
    progress.set_phase("基线：冠军在 A 轨测量并与官方校准")
    sol = REPO / cfg.solution
    official = None
    official_source = sol
    if mode == "local+platform":
        from .champion import official_champion
        champion = official_champion(REPO, cfg, sol)
        if champion:
            official, official_source = champion
    original = official_source.read_text()
    try:
        lowered, schedule = lower(original, cfg.lang)
    except ScheduleError as exc:
        raise SystemExit(f"baseline schedule: {exc}")
    if (cfg.dir / "scalar.ref").is_file():
        from harness.map_ir import verify
        lowered = verify(lowered, (cfg.dir / "scalar.ref").read_text().strip())
    if "// @fp32 " in lowered:
        from harness.fpcheck import check as check_fp
        lowered = check_fp(lowered, (cfg.dir / "epilogue.ref").read_text().strip())
    if original != lowered:
        raise SystemExit(f"baseline parameters stale: python -m harness.preflight --check-only --file {sol} --emit {sol}")
    if not lint_file(cfg, official_source)["ok"]:
        raise SystemExit("baseline failed lint")
    if official_source != sol:
        shutil.copyfile(official_source, sol)
    observations = []
    if mode == "platform" and adopt_best_platform(cfg, st, sol):
        return
    sha = hashlib.sha256(sol.read_bytes()).hexdigest()
    if mode == "platform" and reuse_platform_baseline(cfg, st, sha, schedule):
        return
    initial = State(submissions_left=st.submissions_left)
    def check_platform_baseline():
        if official:
            st.run_passed.add(sha)
            observations.append({"role": "candidate", "worker": "platform", "source_sha": sha,
                                 "result": official.copy()})
            return official.copy()
        run = platform_eval(cfg, sol, "run")
        status = normalize_run_status(run.get("status"))
        if status in RUN_INFRA:
            raise SystemExit(f"baseline platform Run unavailable: {run_reason(run)}")
        if status in RUN_OK:
            st.run_passed.add(sha)
            return None
        return {"status": status, "reason": f"platform Run: {run_reason(run)}"}

    res = evaluate(cfg, sol, mode, initial, 0, observations,
                   before_platform=check_platform_baseline if mode != "local" else None,
                   cached_local=cached_remote_baseline(cfg, mode, st.recent, sha))
    st.submissions_left = initial.submissions_left
    env = next((o["result"].get("environment") for o in observations if o["worker"] == "local"), None)
    st.scope = measurement_scope(cfg, mode, REPO, env)
    st.recent = [r for r in st.recent if r.get("scope") == st.scope]
    st.n_rounds = sum(r.get("change_class") != "baseline" and not is_infra(r) for r in st.recent)
    st.no_gain_rounds = 0
    if decide(res, None, 0) == "invalid":
        if res.get("status") == "InfraError":
            raise SystemExit(f"search paused: remote GPU unreachable during baseline: {str(res.get('reason'))[-300:]}")
        if official:
            raise SystemExit(f"official champion cannot be benchmarked on the remote GPU: {res.get('reason') or res['status']}")
        if str(res.get("status")).upper().replace(" ", "_") not in {"WRONG_ANSWER", "COMPILE_ERROR", "SYNCHRONIZATION_ERROR", "RUNTIME_ERROR"}:
            raise SystemExit(f"baseline unavailable: {res}")
        st.best_total_us = st.best_local_us = st.best_points = None
    else:
        st.best_total_us = res["total_us"]
        st.best_points = res.get("points")
        st.best_local_us = res.get("local_total_us")
        st.best_local_cases = compact_cases(res.get("local_cases"))
        st.best_local_environment = env
        st.champion_samples = [res["local_total_us"]] if res.get("local_total_us") else []
        if cfg.gpu_worker and res.get("backend") == "platform":
            st.calibration = calibrate(st.best_local_cases, res.get("cases"))
            print(json.dumps({"calibration": st.calibration}, ensure_ascii=False), flush=True)
            if not st.calibration["ok"] and os.getenv("HARNESS_CALIBRATION", "warn") == "strict":
                raise SystemExit("A 轨与官方逐用例时间不一致（HARNESS_CALIBRATION=strict）：" + st.calibration["summary"])
    sha = hashlib.sha256(sol.read_bytes()).hexdigest()
    ts = str(time.time_ns())
    archive = REPO / "archive/candidates" / cfg.slug
    archive.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(sol, archive / (ts + sol.suffix))
    evidence, feedback = archive_feedback(cfg, sol, ts, st.scope, schedule, observations, mode)
    row = {"ts": ts, "scope": st.scope, **contract_tag(cfg), "evidence": str(evidence), "slug": cfg.slug, "contest": cfg.contest, "mode": mode, "lang": cfg.lang, "candidate_sha": sha,
           "hypothesis": "measured starting source", "change_class": "baseline",
           "decision": "keep" if st.best_total_us else "invalid",
           **{k: res.get(k) for k in ("status", "backend", "total_us", "local_total_us", "cases", "reason",
                                      "tests_passed", "tests_total", "points", "url", "submission_id")
              if k in res}}
    row["feedback"] = feedback
    row["local_cases"] = compact_cases(res.get("local_cases", res.get("cases") if mode == "local" else []))
    row["cases"] = compact_cases(row.get("cases"))
    if row["decision"] == "keep":
        from harness.promote import chain, promote
        if not any(g.get("scope") == st.scope for g in chain(REPO, cfg.slug)):
            row["reference"] = promote(REPO, cfg, row, archive / (ts + sol.suffix), schedule)
    st.recent.append(row)
    ROUNDS_LOG.parent.mkdir(exist_ok=True, parents=True)
    with ROUNDS_LOG.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    record_case(cfg, row)
    profile = cfg.dir / "scratch/profile_best.txt"
    profile.parent.mkdir(exist_ok=True)
    profile.write_text(feedback)


def reflect(cfg: ProblemCfg, agent: str, st: State, timeout_s: int) -> dict:
    ins = f"problems/{cfg.slug}/insights.md"
    from . import progress
    progress.set_phase(f"{agent} 反思：总结规律写 insights")
    prompt = render_reflect_prompt(cfg, st.n_rounds, make_digest(st.recent),
                                   _read(cfg.dir / "scratch" / "profile_best.txt"), st.recent)
    before = _read(REPO / ins, "")
    log = REPO / "logs" / f"{cfg.slug}-{time.time_ns()}-{agent}-reflect.log"
    rc = run_agent(agent, prompt, timeout_s, log, cfg, {ins}, rounds=st.recent)
    return {"agent": agent, "rc": rc, "insights_updated": rc == 0 and before != _read(REPO / ins, "")}


def current_session(rounds):
    for i in range(len(rounds) - 1, -1, -1):
        if rounds[i].get("change_class") == "baseline":
            return rounds[i:]
    return rounds


def lower_candidate(cfg: ProblemCfg, candidate: Path):
    """校验 @schedule、重建 @parameters，并做可选的标量/浮点等价检查；原地写回。"""
    original = candidate.read_text()
    lowered, schedule = lower(original, cfg.lang, required=cfg.require_schedule)
    ref = cfg.dir / "scalar.ref"
    if ref.is_file():
        from harness.map_ir import verify
        lowered = verify(lowered, ref.read_text().strip())
    if "// @fp32 " in lowered:
        from harness.fpcheck import check as check_fp
        lowered = check_fp(lowered, (cfg.dir / "epilogue.ref").read_text().strip())
    if lowered != original:
        candidate.write_text(lowered)
    return schedule


# ---------- 平台 Run 关卡：Run 只跑 sample、不占提交名额，先用它验证编译与正确性 ----------

RUN_OK = {"PASSED", "ACCEPTED"}
RUN_INFRA = {"HARNESS_ERROR", "DRIVERERROR", "CANCELLED", "NONE"}
COMPILE_RETRIES = int(__import__("os").environ.get("HARNESS_RUN_RETRIES", "3"))
REPAIR_PROMPT = """上一版候选 `{solution}` 在平台 Run（只跑 sample，不占提交名额）上没通过。平台返回：

```
{why}
```

只修这个问题：编译错误就按报错改；sample 结果不对就找出算错的地方。保持本轮原来的优化假设和 `@schedule` 声明不变（必须改时同步更新声明）。
改完运行 `python -m harness.lint --lang {lang} {solution}`（error 清零）；能用就运行 `python -m harness.preflight --file {solution} --problem {slug}`（本机没有 nvcc 时会报 unavailable，可忽略）。然后退出。不要提交 git，不要调用平台。"""


def run_reason(res: dict) -> str:
    parts = [str(res.get("status"))]
    sections = res.get("sections") or {}
    for key in ("Standard error", "Diff", "Your output", "Expected output", "Standard output"):
        if sections.get(key):
            parts.append(f"[{key}]\n{sections[key][-1500:]}")
    if res.get("reason"):
        parts.append(str(res["reason"]))
    return "\n".join(parts)[-4000:]


def normalize_run_status(status) -> str:
    s = str(status).upper().replace(" ", "_")
    return "WRONG_ANSWER" if s == "FAILED" else s


def platform_run_gate(cfg: ProblemCfg, agent: str, candidate: Path, timeout_s: int, st: State, rec: dict,
                      retries: int = COMPILE_RETRIES) -> dict:
    """提交前先 Run；失败就把平台报错交回 agent 修，最多 retries 次。返回 {"fail": bool, ...}。"""
    checks, schedule = [], None
    status, why = "NONE", ""
    for attempt in range(retries + 1):
        sha = hashlib.sha256(candidate.read_bytes()).hexdigest()
        if sha in st.run_passed:
            res = {"status": "PASSED"}
        else:
            res = platform_eval(cfg, candidate, "run")
        status = normalize_run_status(res.get("status"))
        checks.append({"attempt": attempt, "status": status})
        if status in RUN_OK:
            st.run_passed.add(sha)
            rec.update(run_checks=checks, candidate_sha=sha)
            return {"fail": False, "schedule": schedule}
        why = run_reason(res)
        checks[-1]["reason"] = why[:600]
        if status in RUN_INFRA or attempt == retries:
            break
        prompt = REPAIR_PROMPT.format(solution=cfg.solution, why=why, lang=cfg.lang, slug=cfg.slug)
        log = REPO / "logs" / f"{cfg.slug}-{rec['ts']}-{agent}-repair{attempt}.log"
        rc = run_agent(agent, prompt, timeout_s, log, cfg, {cfg.solution, f"problems/{cfg.slug}/notes.md"},
                       rounds=st.recent, seed=candidate, candidate=candidate, tier="easy")
        if rc:
            checks.append({"attempt": attempt, "status": f"repair agent rc={rc}"})
            break
        try:
            schedule = lower_candidate(cfg, candidate)
        except (OSError, ValueError, SyntaxError, RecursionError, UnicodeError) as exc:
            status, why = "Schedule Error", str(exc)
            break
        lr = lint_file(cfg, candidate)
        if not lr.get("ok"):
            status, why = "LINT_ERROR", json.dumps(lr.get("violations"), ensure_ascii=False)[:2000]
            break
    rec.update(run_checks=checks, candidate_sha=hashlib.sha256(candidate.read_bytes()).hexdigest())
    if status in RUN_INFRA:
        status = "HARNESS_ERROR"  # 网页自动化问题：让循环暂停，由调度器重启，不消耗名额
    return {"fail": True, "status": status, "reason": f"platform Run: {why}"[:4000]}


WRONG = {"WRONG_ANSWER", "COMPILE_ERROR", "RUNTIME_ERROR", "TIME_LIMIT_EXCEEDED", "MEMORY_LIMIT_EXCEEDED", "ERROR"}


def fix_mode_block(cfg: ProblemCfg, st: State) -> str:
    """还没有任何正确的成绩、或最近一次正式评测算错：这一轮只修正确性，不做性能。"""
    last = next((r for r in reversed(st.recent) if r.get("status")), None)
    if st.best_total_us is not None and not (last and str(last.get("status")) in WRONG and last.get("decision") != "keep"):
        return ""
    why = (last or {}).get("reason") or (last or {}).get("status") or "尚无正确的正式成绩"
    return (f"## 本轮任务：修正正确性（优先于一切性能改动）\n"
            f"{'当前解' if st.best_total_us is None else '最近一个候选'}在平台正式测试上没通过（sample 能过不代表全部测试能过）。平台反馈：\n"
            f"```\n{str(why)[-2500:]}\n```\n"
            f"逐行对照 vendor/refs/tensara__problems/problems/{cfg.slug}/def.py 的 reference_solution 和 generate_test_cases"
            f"里的每一组参数，找出语义差异（边界、padding、dilation、步长、索引顺序、数据类型、容差），修好后再考虑速度。"
            f"round_report 的 change_class 写 other，hypothesis 写清修了什么。\n\n")


def soft(rec: dict, name: str, fn, *args, **kwargs):
    """非关键记账：失败写进 rec["bookkeeping_errors"] 并打印，不中断本轮。"""
    try:
        return fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 —— 正是要兜住任何记账异常
        rec.setdefault("bookkeeping_errors", []).append(f"{name}: {type(exc).__name__}: {exc}"[:300])
        print(f"[bookkeeping] {name} failed: {exc}", file=sys.stderr)
        return None


def _evolve_failure(cfg: ProblemCfg, rec: dict, failure, timeout_s: int) -> None:
    if not failure[1]:
        return
    from harness.evolve.propose import run as propose_rule
    failure_id = f"{cfg.slug}/{rec['ts']}"
    tpl = tomllib.loads((REPO / "harness/loop/agents.toml").read_text())[cfg.evolve_agent]["cmd"]
    state = propose_rule(REPO, failure_id, tpl, timeout_s, REPO / "logs" / f"evolve-{cfg.slug}-{rec['ts']}.log")
    rec["tool_proposal"] = {k: state.get(k) for k in ("state", "rule_id", "gate_error", "detail")}
    if state.get("state") == "gated" and cfg.evolve_accept in ("warning", "error"):
        from harness.evolve.propose import accept as accept_rule
        done = accept_rule(REPO, failure_id, severity=cfg.evolve_accept)
        rec["tool_proposal"]["auto_accept"] = {k: done.get(k) for k in ("state", "rule_id", "installed", "detail")}


def apply_sweep(cfg, candidate, case_index, incumbent, baseline_cases=()):
    """候选里有 @sweep 标记时，在远程 H20 上一次扫完所有组合，最快的写回候选文件。"""
    import re
    from . import sweep as sw
    text = candidate.read_text()
    try:
        knobs = sw.parse(text)
    except ValueError as exc:
        return {"status": "invalid", "reason": f"@sweep: {exc}"}
    if not knobs:
        return None
    grid, full = sw.plan(knobs)
    rows = []
    from . import progress
    progress.set_phase(f"参数扫描：{len(grid)} 组 {'/'.join(k['name'] for k in knobs)} → H20"
                       + (f" 用例 #{case_index}" if case_index is not None else " 全套"))

    def measure(assignments):
        sources = [sw.render(text, knobs, a).encode() for a in assignments]
        out = cfg.gpu_worker.sweep(cfg, sources, case_index, reference=incumbent if incumbent.is_file() else None)
        if out["status"] != "ok":
            return out
        for assignment, result in zip(assignments, out["results"]):
            ok = decide(result, None, 0) == "keep"
            rows.append({"label": sw.label(assignment), "assignment": assignment,
                         "us": result["total_us"] if ok else None, "status": result.get("status"),
                         "reason": None if ok else (result.get("reason") or result.get("msg") or "")[-300:],
                         "launches": ((result.get("cases") or [{}])[0].get("launches") if ok else None)})
        reference = out.get("reference") or {}
        if decide(reference, None, 0) == "keep":
            rows_reference.append(reference["total_us"])
        return out

    rows_reference = []
    out = measure(grid)
    if out["status"] != "ok":
        if out["status"] == "InfraError":
            return {"status": "InfraError", "reason": out["reason"]}
        candidate.write_text(sw.render(text, knobs, {}, finalize=True))
        return {"status": "ok", "rows": [], "summary": f"参数扫描失败，按原值评测：{out['reason'][-300:]}"}
    if not full:
        # 逐参数扫描之后，把各参数单独最优的取值合起来补测一次。
        current = grid[0]
        combined = {}
        for knob in knobs:
            mine = [r for r in rows if r["us"] and all(r["assignment"][k] == current[k]
                                                       for k in current if k != knob["name"])]
            if mine:
                combined[knob["name"]] = min(mine, key=lambda r: r["us"])["assignment"][knob["name"]]
        combined = {**current, **combined}
        if combined not in [r["assignment"] for r in rows]:
            if measure([combined])["status"] == "InfraError":
                return {"status": "InfraError", "reason": "remote GPU lost during sweep"}
    finished = [r for r in rows if r["us"]]
    winner = min(finished, key=lambda r: r["us"])["assignment"] if finished else {}
    for row in rows:
        row["chosen"] = bool(finished) and row["assignment"] == winner
    unchanged = not finished or winner == grid[0]
    candidate.write_text(sw.render(text, knobs, winner, finalize=True))
    if case_index is not None and 0 <= case_index < len(baseline_cases):
        where = f"用例 #{case_index} {baseline_cases[case_index]['name']}"
    else:
        where = "全套用例" if case_index is None else f"用例 #{case_index}"
    summary = sw.summarize(rows, where)
    seen = set()
    for row in sorted((r for r in rows if r.get("us") and r.get("launches")), key=lambda r: r["us"]):
        key = re.search(r"kVariant\w*=\d+", row["label"])
        key = key[0] if key else row["label"]
        if key in seen or len(seen) >= 3:
            continue
        seen.add(key)
        summary += f"\n  启动诊断 {key}（{row['us']:.2f} μs）：{launch_text(row['launches'])}"
    if rows_reference:
        summary += f"\n  同一次调用里冠军：{min(rows_reference):.2f} μs"
    return {"status": "ok", "rows": [{k: v for k, v in r.items() if k != "assignment"} for r in rows],
            "summary": summary, "unchanged": unchanged,
            "reference_us": min(rows_reference) if rows_reference else None}


def autotune_round(cfg, st, **round_args):
    """零 token 调参一轮：冠军里 swept 参数的最优值在扫描范围边上时，自动向外扩一步再扫。没有可做的返回 None。"""
    from . import autotune
    sol = REPO / cfg.solution
    if not getattr(cfg, "gpu_worker", None):
        return None
    got = autotune.plan(cfg, sol)
    if not got:
        return None
    marked, new_values = got
    autotune.remember(cfg, sol, new_values)   # 先记下：失败也不重复扫同一组值
    ts = str(time.time_ns())
    archive = REPO / "archive/candidates" / cfg.slug
    archive.mkdir(parents=True, exist_ok=True)
    candidate = archive / (ts + sol.suffix)
    candidate.write_text(marked)
    desc = "；".join(f"{name} 再试 {','.join(values)}" for name, values in new_values.items())
    report = {"hypothesis": f"零 token 自动调参：最优值在已扫范围的边上，向外扩一步（{desc}）",
              "from_insight": "autotune", "change_class": "tiling", "target_case": "全套",
              "predicted_total_us": str(st.best_total_us or 1)}
    return one_round(cfg, "autotune", st, proposal=(ts, candidate, sol, 0, report), **round_args)


def is_infra(row):
    """SSH/GPU 不可达造成的轮次（含 2026-11-26 之前记成 DriverError 的旧行）。"""
    from .remote import is_connection_error
    if row.get("decision") == "infra" or row.get("status") == "InfraError":
        return True
    return (row.get("status") == "DriverError" and row.get("backend") == "local"
            and is_connection_error(row.get("reason")))


def resume_disconnected_candidate(cfg, mode):
    if not cfg.gpu_worker:
        return None
    rows = load_rounds(ROUNDS_LOG, cfg.slug)
    last = next((row for row in reversed(rows)
                 if row.get("change_class") != "baseline" and row.get("mode") == mode
                 and row.get("contest") == cfg.contest and row.get("lang") == cfg.lang), {})
    if last.get("agent_rc") != 0 or not is_infra(last):
        return None
    solution = REPO / cfg.solution
    incumbent = hashlib.sha256(solution.read_bytes()).hexdigest()
    if last.get("parent_sha") != incumbent or last.get("incumbent_sha") != incumbent:
        return None
    archive = REPO / "archive/candidates" / cfg.slug
    source = archive / (str(last["ts"]) + solution.suffix)
    if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != last.get("candidate_sha"):
        return None
    ts = str(time.time_ns())
    candidate = archive / (ts + solution.suffix)
    shutil.copyfile(source, candidate)
    report = {key: str(last[key]) for key in REPORT_KEYS if last.get(key) is not None}
    return last["agent"], (ts, candidate, solution, 0, report)


def one_round(cfg: ProblemCfg, agent: str, st: State, *, margin: float, plateau_n: int,
              timeout_s: int, eval_mode: str = "platform", branch_every: int = 3, proposal=None) -> dict:
    sol = REPO / cfg.solution
    incumbent = hashlib.sha256(sol.read_bytes()).hexdigest()
    from . import progress
    progress.set_phase(f"{agent} 写代码" if proposal is None else
                       "零 token 自动调参（H20 扫描，不调用 agent）" if agent == "autotune" else
                       f"重测上次断线时的候选（{agent}）",
                       round=st.n_rounds + 1, agent=agent)
    report_path = cfg.dir / "round_report.md"
    report_path.unlink(missing_ok=True)
    ts = str(time.time_ns())
    prompt = render_prompt(cfg, st, plateau_n, make_digest(st.recent),
                           _read(cfg.dir / "scratch" / "profile_best.txt"))
    prompt = fix_mode_block(cfg, st) + prompt
    if proposal is not None:   # 自动调参/断线重测不是孵化轮
        st.challenger = None
    archive = REPO / "archive/candidates" / cfg.slug
    archive.mkdir(parents=True, exist_ok=True)
    candidate = archive / (ts + sol.suffix)
    if proposal is None:
        branch = choose_parent(st.recent, incumbent, archive, sol.suffix, branch_every)
        seed = branch[1] if branch else sol
        fs = forge_state()
        mbranch = fs.load(cfg.slug).get("branch") if fs else None
        if mbranch and (REPO / mbranch).is_file():   # ForgeKernel: the student keeps building on its milestone tree
            branch, seed = None, REPO / mbranch
            prompt += f"\n本轮从里程碑分支 {mbranch} 继续（正确但尚未快过当前最优），工作区解已载入该版本。\n"
        if st.challenger and (REPO / st.challenger["source"]).is_file():   # 孵化轮：在挑战者分支上改
            branch, seed = None, REPO / st.challenger["source"]
        parent_sha = hashlib.sha256(seed.read_bytes()).hexdigest()
        if branch:
            row = branch[0]
            prompt += (f"\n本轮从逐用例赢家 {row['ts']} 分支，工作区解已载入该版本。"
                       f"该父代总耗时 {row['total_us']} μs。上面的 profile 属于当前总冠军。\n父代反馈：{row.get('feedback', '无')}\n")
        prompt += context_block(cfg, seed)
        rc = run_agent(agent, prompt, timeout_s, REPO / "logs" / f"{cfg.slug}-{ts}-{agent}.log", cfg,
                       {cfg.solution, str(report_path.relative_to(REPO)), f"problems/{cfg.slug}/notes.md"},
                       rounds=st.recent, seed=seed, candidate=candidate)
        report = parse_report(report_path.read_text()) if report_path.exists() else {}
        if st.port_repo:   # 移植轮只做一次：无论结果如何都记下，下次换下一个参考
            mark_ported(cfg, st.port_repo)
            report = {**report, "port": st.port_repo}
            st.port_repo = None
    else:
        ts, candidate, seed, rc, report = proposal
        parent_sha = hashlib.sha256(seed.read_bytes()).hexdigest()
    rec: dict[str, Any] = {"ts": ts, "slug": cfg.slug, "agent": agent, "agent_rc": rc, **report, **contract_tag(cfg)}
    progress.set_phase("检查候选（lint / 规则）", quiet=True)
    if report.get("milestone_decision"):
        rec["decision_id"] = report["milestone_decision"]

    schedule = None
    schedule_error = None
    if not rc and candidate.exists():
        try:
            schedule = lower_candidate(cfg, candidate)
        except (OSError, ValueError, SyntaxError, RecursionError, UnicodeError) as exc:
            schedule_error = str(exc)
    gate: dict = {}
    rec.update(mode=eval_mode, lang=cfg.lang, contest=cfg.contest, parent_sha=parent_sha,
               scope=st.scope, incumbent_sha=incumbent,
               candidate_sha=hashlib.sha256(candidate.read_bytes()).hexdigest() if candidate.exists() else parent_sha)
    from .workspace import NETWORK_RC
    if rc == NETWORK_RC:
        rec.update(decision="infra", status="InfraError", reason=f"{agent} 连不上模型服务（网络断开或 Mac 休眠）")
    elif rc or report.get("change_class") == "baseline" or not report.get("hypothesis") or not report.get("from_insight"):
        rec.update(decision="invalid", reason=f"agent rc={rc} or incomplete report")
    elif schedule_error:
        rec.update(decision="invalid", status="Schedule Error", reason=schedule_error)
        if any(row.get("status") == "Schedule Error" and row.get("reason") == schedule_error for row in st.recent):
            from .reducer import archive as save_regression
            rec["regression"] = save_regression(REPO, cfg, candidate, schedule_error)
    elif (frozen := m0_frozen_reason(cfg, schedule)):
        rec.update(decision="invalid", status="M0 Frozen", reason=frozen)
    elif not valid_prediction(report.get("predicted_total_us")):
        rec.update(decision="invalid", reason="missing finite positive prediction")
    elif not candidate.exists() or rec["candidate_sha"] == incumbent:
        rec.update(decision="invalid", reason="unchanged candidate")
    elif any(r.get("candidate_sha") == rec["candidate_sha"] and
             str(r.get("status")).upper() == "ACCEPTED" for r in current_session(st.recent)):
        rec.update(decision="duplicate", reason="source already measured in this evaluation scope")
    else:
        lr = lint_file(cfg, candidate)
        findings = rule_findings(cfg, candidate, schedule) if lr.get("ok") else []
        if findings:
            rec["rule_findings"] = findings
        errors = [f for f in findings if f["severity"] == "error"]
        if not lr.get("ok"):
            rec.update(decision="invalid", reason="lint", lint=lr.get("violations"))
        elif errors:
            rec.update(decision="invalid", status="Rule Error",
                       reason=f"{errors[0]['rule']}: line {errors[0]['line']}: {errors[0]['message']}")
        elif eval_mode == "platform" and (gate := platform_run_gate(cfg, agent, candidate, timeout_s, st, rec))["fail"]:
            rec.update(decision="invalid", status=gate["status"], reason=gate["reason"])
        else:
            schedule = gate.get("schedule") or schedule
            observations = []
            def check_platform_candidate():
                # A repair would change the source already verified and timed locally.
                check = platform_run_gate(cfg, agent, candidate, timeout_s, st, rec, retries=0)
                if check["fail"]:
                    return {"status": check["status"], "reason": check["reason"]}
                return None

            gate_options = {"before_platform": check_platform_candidate} if eval_mode == "local+platform" else {}
            proposed_case = report.get("screen_case_index", "")
            if (eval_mode == "local+platform" and cfg.gpu_worker and parent_sha == incumbent
                    and not cfg.sanitizers and proposed_case.isascii() and proposed_case.isdecimal()
                    and len(proposed_case) <= 8 and int(proposed_case) < len(st.best_local_cases)):
                gate_options["screen_case_index"] = int(proposed_case)
            sweep_text = ""
            sweep_case = gate_options.get("screen_case_index",
                                          st.challenger.get("case_index") if st.challenger else None)
            swept = (apply_sweep(cfg, candidate, sweep_case, REPO / cfg.solution,
                                 st.best_local_cases) if getattr(cfg, "gpu_worker", None) else None)
            if swept:
                rec["sweep"] = swept.get("rows")
                soft(rec, "structures", record_structures, cfg, rec, report, swept.get("rows"),
                     sweep_case, swept.get("reference_us"), not st.challenger)
                sweep_text = swept.get("summary", "")
                rec["candidate_sha"] = hashlib.sha256(candidate.read_bytes()).hexdigest()
            if swept and swept["status"] in ("InfraError", "invalid"):
                res = {"status": swept["status"] if swept["status"] == "InfraError" else "Sweep Error",
                       "reason": swept["reason"], "backend": "local"}
            elif swept and swept.get("unchanged") and agent == "autotune":
                # 扩展后最优仍是当前值：不用再跑全套
                res = {"status": "NoChange", "reason": "扩展范围后最优仍是当前取值", "backend": "local",
                       "screen_decision": "tie"}
            else:
                res = evaluate(cfg, candidate, eval_mode, st, margin, observations, **gate_options)
            if "screen_case_index" in res:
                rec["screen_case_index"] = res["screen_case_index"]
                rec["target_total_us"] = res.pop("total_us", None)
            parent = next((r for r in reversed(st.recent) if r.get("candidate_sha") == parent_sha), {})
            from harness.profile.memdiag import parse_predicted_metrics
            prediction = parse_predicted_metrics(report.get("predicted_metrics"))
            prefer = prediction.get("case_index", gate_options.get("screen_case_index",
                                                                   st.challenger.get("case_index") if st.challenger else None))
            sink: dict = {}
            # ncu 一直 profile 通过正确性的候选（不只是要提交的）：没变快的候选最需要“为什么”
            profile_ok = (eval_mode != "local+platform" or decide(res, None, 0) != "invalid"
                          or str(res.get("status")).upper() == "ACCEPTED")
            rec["evidence"], rec["feedback"] = archive_feedback(
                cfg, candidate, ts, st.scope, schedule, observations, eval_mode, parent.get("local_cases", []),
                seed, parent.get("evidence"), profile_ok, prefer_index=prefer, sink=sink)
            if sweep_text:
                rec["feedback"] = sweep_text + "\n" + (rec.get("feedback") or "")
            deltas = case_deltas(observations, rec["candidate_sha"], report.get("predicted_cases"))
            if deltas:
                rec["case_deltas"] = deltas
                rec["actual_gain_us"] = -sum(r["delta"] for r in deltas) if len(deltas) > 1 else -deltas[0]["delta"]
                rec["feedback"] = deltas_text(deltas) + "\n" + (rec.get("feedback") or "")
                rec["no_effect"] = all(r["verdict"] == "不变" for r in deltas)
            reflection_text = soft(rec, "reflection", reflect_round, cfg, rec, report, prediction, sink, deltas, candidate)
            if reflection_text:
                rec["feedback"] = reflection_text + "\n" + (rec.get("feedback") or "")
            if valid_prediction(report.get("predicted_total_us")) and st.best_total_us:
                rec["predicted_gain_us"] = st.best_total_us - float(report["predicted_total_us"])
            rec["local_cases"] = compact_cases(res.get("local_cases", res.get("cases") if res.get("backend") == "local" else []))
            rec.update({k: res.get(k) for k in ("status", "total_us", "points", "cases", "url", "backend",
                                                "local_total_us", "submission_id", "submission_ids", "samples_us",
                                                "screen_decision", "paired_reference_us", "reason",
                                                "tests_passed", "tests_total", "official_comparison",
                                                "review_confirm", "promotion_decision") if k in res})
            rec["cases"] = compact_cases(rec.get("cases"))
            rec["decision"] = res.get("screen_decision") or res.get("promotion_decision") or decide(
                res, res.get("paired_reference_us", st.best_total_us), 0 if eval_mode == "local+platform" else margin)
            if res.get("status") == "InfraError":
                rec["decision"] = "infra"   # SSH/GPU 不可达：与候选无关，不计入 agent 的失败
            for key in ("reference_total_us", "screen_reference_us", "reference_error", "submit_bar_us"):
                if key in res:
                    rec[key] = res[key]
            if rec["decision"] == "invalid" and not rec.get("reason"):
                rec["reason"] = res.get("status")
            if findings:
                rec["feedback"] += "\nrule warnings (static, unproven): " + "; ".join(
                    f"{f['rule']} line {f['line']}: {f['message'][:160]}" for f in findings[:4])

    fs = forge_state()
    try:
        if fs and (progress := fs.record(cfg.slug, rec, candidate, schedule)):
            rec["milestone"] = progress
    except (OSError, ValueError, KeyError) as exc:
        rec["milestone"] = {"error": str(exc)}
    failure = soft(rec, "record_failure", record_failure, cfg, rec, candidate, seed, schedule)
    if failure:
        rec["failure"], rec["failure_novel"] = failure
    if failure and cfg.evolve_agent:
        soft(rec, "evolve", _evolve_failure, cfg, rec, failure, timeout_s)


    # 关键状态（解文件、最好成绩、轮次日志）先落盘；其余记账都是“软”的：出错只记进 rec，不让整轮作废。
    # （2026-11-25：wins_traps 解析异常让每一轮在 agent 干完活后崩溃，token 全白花。）
    if rec["decision"] == "keep":
        shutil.copyfile(candidate, sol)
        st.best_total_us, st.best_points, st.no_gain_rounds = rec["total_us"], rec.get("points"), 0
        st.best_local_us = rec.get("local_total_us")
        st.best_local_cases = rec.get("local_cases") or []
        st.champion_samples = [rec["local_total_us"]] if rec.get("local_total_us") else []
        (cfg.dir / "scratch").mkdir(exist_ok=True)
        (cfg.dir / "scratch/profile_best.txt").write_text(rec.get("feedback") or "")
        from harness.promote import promote
        rec["reference"] = soft(rec, "promote", promote, REPO, cfg, rec, candidate, schedule)
        soft(rec, "wins_traps", update_wins_traps, cfg.dir / "wins_traps.md", rec["decision"], report, rec.get("total_us"))
        paths = [cfg.solution, str(cfg.dir / "notes.md"), str(cfg.dir / "wins_traps.md")]
        paths = [path for path in paths if (REPO / path).exists()]
        soft(rec, "git_add", _git, "add", "--", *paths)
        soft(rec, "git_commit", _git, "commit", "-q", "-m", f"[{cfg.slug}] {rec.get('total_us')} us: {rec.get('hypothesis', '')[:60]}", "--", *paths)
    elif rec["decision"] != "infra" and agent != "autotune":   # 零 token 调参不算 agent 停滞
        st.no_gain_rounds += 1
        if rec.get("no_effect") and rec.get("hypothesis"):
            soft(rec, "no_effect_trap", add_trap, cfg.dir / "wins_traps.md",
                 f"- [无效] {str(rec['hypothesis'])[:110]} → 所有用例都没变：这个资源不是瓶颈")
        soft(rec, "wins_traps", update_wins_traps, cfg.dir / "wins_traps.md", rec["decision"], report, rec.get("total_us"))
    if st.challenger:
        soft(rec, "challenger", update_challenger, cfg, st, rec)
        rec["challenger"] = True
    st.recent.append(rec)
    st.n_rounds += 1
    from . import progress
    t = rec.get("total_us") or rec.get("target_total_us")
    progress.update(last_decision=f"{agent} {rec.get('decision')}" + (f" {t:.1f} μs" if isinstance(t, (int, float)) else ""))
    progress.set_phase(f"本轮结束：{rec.get('decision')}", quiet=True)
    ROUNDS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with ROUNDS_LOG.open("a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    soft(rec, "record_case", record_case, cfg, rec)
    return rec
