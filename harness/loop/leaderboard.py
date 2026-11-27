"""排行榜：把网页上复制的比赛榜单文本解析成每题榜首分数，并换算成“榜首大约多少 μs”。

平台分数和总耗时成反比（2026-11-26 核对：selu 390.41 μs→981.69 分、390.06→982.56，
rms-norm 81.39→1024.09、83.22→1001.64，分数×耗时是常数），所以 榜首耗时 ≈ 我们的耗时 × 我们的分 ÷ 榜首分。

用法：python -m harness.loop.leaderboard 榜单.txt  [--map A=selu,B=softmax,C=rms-norm]
不带 --map 时，用我们自己那一行（带 “(you)”）的分数对照平台提交记录自动认列。
"""
import json
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
STORE = REPO / "archive" / "leaderboard" / "latest.json"
RESULTS = REPO / "archive" / "platform_results.jsonl"
SCORE = re.compile(r"^\d{1,5}\.\d{4}$")
RANK = re.compile(r"^(\d+)\t@(\S+?)(\(you\))?\t(\d{1,5}\.\d{4})\s*$")


def parse(text: str):
    lines = [l.rstrip() for l in text.splitlines()]
    contest = next((l.strip() for l in lines if re.fullmatch(r"[a-z]+-\d{4}-\d{2}-\d{2}", l.strip())), None)
    letters = [l.strip() for l in lines if re.fullmatch(r"[A-Z]", l.strip())]
    rows, i = [], 0
    while i < len(lines):
        m = RANK.match(lines[i].strip())
        if not m:
            i += 1
            continue
        values, j = [float(m.group(4))], i + 1
        while j < len(lines) and not RANK.match(lines[j].strip()):
            head = lines[j].strip().split("\t")[0]
            if SCORE.match(head):
                values.append(float(head))
            j += 1
        rows.append({"rank": int(m.group(1)), "user": m.group(2), "you": bool(m.group(3)),
                     "scores": values[:-1], "total": values[-1]})
        i = j
    return contest, letters, rows


def platform_points(contest):
    """每题：我们提交过的最高分，以及 分数×耗时 常数。"""
    best, product = {}, {}
    if not RESULTS.is_file():
        return best, product
    for line in RESULTS.open():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if contest and d.get("contest") != contest:
            continue
        slug, pts, us = d.get("problem"), d.get("points"), d.get("total_us")
        if not slug or not isinstance(pts, (int, float)) or pts <= 0:
            continue
        best[slug] = max(best.get(slug, 0), pts)
        if isinstance(us, (int, float)) and us > 0:
            product[slug] = pts * us
    return best, product


def build(text: str, mapping: dict | None = None) -> dict:
    contest, letters, rows = parse(text)
    if not rows:
        raise SystemExit("没有解析出任何排名行")
    ncol = len(rows[0]["scores"])
    letters = (letters + [chr(65 + k) for k in range(ncol)])[:ncol]
    best, product = platform_points(contest)
    me = next((r for r in rows if r["you"]), None)
    if mapping is None:
        mapping, free = {}, set(best)
        if me:
            for k, score in enumerate(me["scores"]):
                hit = [s for s in free if abs(best[s] - score) < 0.002]
                if len(hit) == 1:
                    mapping[letters[k]] = hit[0]
                    free.discard(hit[0])
            left = [l for l in letters if l not in mapping]
            if len(left) == 1 and len(free) == 1:
                mapping[left[0]] = free.pop()
    out = {"contest": contest, "updated": time.time(), "teams": len(rows), "problems": {}}
    for k, letter in enumerate(letters):
        slug = mapping.get(letter)
        if not slug:
            continue
        col = sorted((r["scores"][k] for r in rows if len(r["scores"]) > k), reverse=True)
        ours = me["scores"][k] if me else best.get(slug)
        entry = {"column": letter, "top": col[0], "tenth": col[min(9, len(col) - 1)],
                 "median": col[len(col) // 2], "ours": ours,
                 "our_rank": 1 + sum(1 for v in col if ours is not None and v > ours)}
        if slug in product:
            K = product[slug]
            entry.update(top_us=K / col[0], tenth_us=K / entry["tenth"], ours_us=(K / ours) if ours else None)
        out["problems"][slug] = entry
    return out


def load() -> dict:
    """读榜单；archive/leaderboard/ 里有比 latest.json 新的 .txt（直接从网页复制粘贴保存的）就先重新解析。"""
    texts = sorted(STORE.parent.glob("*.txt"), key=lambda f: f.stat().st_mtime) if STORE.parent.is_dir() else []
    if texts and (not STORE.is_file() or texts[-1].stat().st_mtime > STORE.stat().st_mtime):
        try:
            STORE.write_text(json.dumps(build(texts[-1].read_text()), ensure_ascii=False, indent=1))
        except (SystemExit, OSError, ValueError, IndexError):
            pass
    try:
        return json.loads(STORE.read_text())
    except (OSError, ValueError):
        return {}


def gap(slug: str):
    """榜首比我们快多少（比例，0.05 = 5%）。没有榜单数据返回 None。"""
    if not slug:
        return None
    e = load().get("problems", {}).get(slug)
    if not e or not e.get("ours") or not e.get("top"):
        return None
    return max(0.0, 1 - e["ours"] / e["top"])


def prompt_text(slug: str) -> str:
    data = load()
    e = data.get("problems", {}).get(slug)
    if not e or not e.get("top_us") or not e.get("ours_us"):
        return ""
    g = 1 - e["top_us"] / e["ours_us"]
    when = time.strftime("%m-%d %H:%M", time.localtime(data.get("updated", 0)))
    text = (f"\n## 和榜首的差距（排行榜 {when}，共 {data.get('teams')} 队）\n"
            f"本题我们 {e['ours']:.1f} 分 ≈ 官方总耗时 {e['ours_us']:.1f} μs，本题排第 {e['our_rank']}。"
            f"榜首 {e['top']:.1f} 分 ≈ {e['top_us']:.1f} μs，第 10 名 ≈ {e['tenth_us']:.1f} μs。"
            f"追平榜首要再快 **{100 * g:.1f}%（约 {e['ours_us'] - e['top_us']:.1f} μs）**。\n")
    if g > 0.01:
        text += ("下面“实测下限”只是**我们自己**在平台上见过的最高有效带宽，不是硬件上限；别人已经比我们快这么多，"
                 "所以不要因为“接近下限”就只做零点几 μs 的微调。差距在几个百分点以上，通常要换数据流或算法结构"
                 "（单遍读、改变一行交给 warp/CTA/cluster 的方式、合并 kernel），或者找到平台计时的特点（例如输入能放进 L2 的用例）。\n")
    return text


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    mapping = None
    if "--map" in argv:
        k = argv.index("--map")
        mapping = dict(p.split("=", 1) for p in argv[k + 1].split(","))
        argv = argv[:k] + argv[k + 2:]
    data = build(Path(argv[0]).read_text(), mapping)
    STORE.parent.mkdir(parents=True, exist_ok=True)
    STORE.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    for slug, e in data["problems"].items():
        tail = f"  ≈ 榜首 {e['top_us']:.1f} μs vs 我们 {e['ours_us']:.1f} μs" if e.get("top_us") else ""
        print(f"{slug} [{e['column']}]: 榜首 {e['top']:.2f} · 第10 {e['tenth']:.2f} · 我们 {e['ours']:.2f}（第 {e['our_rank']}）{tail}")
    if not data["problems"]:
        print("没认出列：用 --map A=题,B=题 指定")


if __name__ == "__main__":
    main(sys.argv[1:])
