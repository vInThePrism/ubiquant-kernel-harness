"""官方平台执行器：用 Playwright 驱动网页完成 Run / Submit 并读取结果。

由用户在自己机器上运行。使用持久化 Chromium 用户目录：第一次运行时手动用 GitHub 登录，
之后复用会话。本程序不处理任何凭据。

平台同一账号同时只能有 1 个评测，所以所有调用都经过全局文件锁。
"""
from __future__ import annotations

import datetime as _dt
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from . import parsers

BASE_URL = os.environ.get("IQUEST_BASE_URL", "https://competition.iquestlab.com")
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG = REPO_ROOT / "archive" / "platform_results.jsonl"
DEFAULT_PROFILE = Path(os.environ.get("IQUEST_PROFILE_DIR", Path.home() / ".iquest-playwright-profile"))
DEFAULT_LOCK = Path(os.environ.get("IQUEST_LOCK_FILE", Path.home() / ".iquest-eval.lock"))
# 一键模式登录后用无头浏览器，避免评测时不停弹窗；设 IQUEST_HEADLESS=0 可看到浏览器。
DEFAULT_HEADLESS = os.environ.get("IQUEST_HEADLESS", "0") == "1"
_PROBLEM_LINK_JS = """(contest) => [...new Set([...document.querySelectorAll('a[href]')]
    .map(a => a.getAttribute('href'))
    .map(h => { const m = h && h.match(new RegExp('/contests/' + contest + '/problems/([A-Za-z0-9_.-]+)')); return m && m[1]; })
    .filter(Boolean))]"""
_SESSION_JS = """() => { const el = document.getElementById('__NEXT_DATA__');
    if (!el) return null;
    try { const p = JSON.parse(el.textContent).props.pageProps; return p.session && p.session.user ? p.session.user.username || p.session.user.name || 'user' : null; }
    catch (e) { return null; } }"""

LANG_LABEL = {"cuda": "CUDA C++", "triton": "Triton", "cute": "CuTe DSL"}


class PlatformError(RuntimeError):
    pass


@contextmanager
def eval_lock(path: Path = DEFAULT_LOCK, timeout_s: float = 3600):
    """全局文件锁：保证本机同一时刻只有一个评测在平台上。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "w")
    start = time.time()
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.time() - start > timeout_s:
                f.close()
                raise PlatformError(f"等待评测锁超时：{path}")
            time.sleep(2)
    try:
        f.write(str(os.getpid()))
        f.flush()
        yield
    finally:
        fcntl.flock(f, fcntl.LOCK_UN)
        f.close()


def append_log(record: dict[str, Any], log_path: Path = DEFAULT_LOG) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def beijing_now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone(_dt.timedelta(hours=8))).replace(tzinfo=None)


def same_source(shown: str, code: str) -> bool:
    """详情页源码与候选是否一致：忽略空白；页面若带行号，退化为首尾片段比对。"""
    a, b = "".join(shown.split()), "".join(code.split())
    if not a or not b:
        return False
    if a == b or b in a:
        return True
    k = min(300, len(b) // 3)
    return b[:k] in a and b[-k:] in a


BROWSER_STATE = Path(os.environ.get("IQUEST_BROWSER_STATE", Path.home() / ".iquest-browser.json"))


def _beijing_tz(page) -> None:
    try:
        page.context.new_cdp_session(page).send("Emulation.setTimezoneOverride", {"timezoneId": "Asia/Shanghai"})
    except Exception:
        pass


def _app_bundle(executable: str) -> str | None:
    parts = Path(executable).parts
    for i, part in enumerate(parts):
        if part.endswith(".app"):
            return str(Path(*parts[: i + 1]))
    return None


def _version(port: int) -> dict | None:
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=2) as r:
            return json.loads(r.read().decode()) if r.status == 200 else None
    except Exception:
        return None


def _alive(port: int, ws: str | None = None) -> bool:
    """端口上有 CDP，而且（给了 ws 时）就是我们启动的那个浏览器进程。
    2026-11-25：后台浏览器被关掉后端口被别的程序占用，连上去报 “Browser context management is not supported”。"""
    v = _version(port)
    return bool(v) and (ws is None or v.get("webSocketDebuggerUrl") == ws)


def ensure_background_browser(pw, profile_dir: Path, force: bool = False) -> int:
    """后台常驻一个 Chromium（同一个登录 profile），窗口在屏幕外，macOS 上用 open -g 启动，不抢前台。
    之后所有 Run/Submit 都通过 CDP 连接它开新标签页。浏览器被关掉了就重新启动。"""
    import socket
    with open(str(BROWSER_STATE) + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            state = json.loads(BROWSER_STATE.read_text())
        except (OSError, ValueError):
            state = {}
        port = state.get("port")
        if not force and port and state.get("ws") and _alive(port, state["ws"]):
            return port
        # 同一 profile 的旧浏览器（状态文件丢了、卡死了）会占着 profile 锁，新进程会直接退出：先结束它。
        # 只匹配我们专用 profile 的命令行，不会碰到你自己的 Chrome。
        if subprocess.run(["pkill", "-f", f"user-data-dir={profile_dir}"], capture_output=True).returncode == 0:
            time.sleep(1.5)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        flags = [f"--remote-debugging-port={port}", f"--user-data-dir={profile_dir}", "--no-first-run",
                 "--no-default-browser-check", "--window-position=-3000,-3000", "--window-size=1440,900",
                 "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
                 "--disable-backgrounding-occluded-windows", "--hide-crash-restore-bubble",
                 # 与 Playwright 启动这个 profile 时一致：否则 cookie 解密密钥不同，登录状态会丢
                 *(["--use-mock-keychain"] if sys.platform == "darwin" else ["--password-store=basic"]),
                 *os.environ.get("IQUEST_BROWSER_FLAGS", "").split(), "about:blank"]
        exe = pw.chromium.executable_path
        app = _app_bundle(exe)
        if sys.platform == "darwin" and app:
            subprocess.Popen(["open", "-g", "-n", "-a", app, "--args", *flags],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            subprocess.Popen([exe, *flags], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             start_new_session=True)
        for _ in range(60):
            if (v := _version(port)):
                BROWSER_STATE.write_text(json.dumps({"port": port, "ws": v.get("webSocketDebuggerUrl")}))
                return port
            time.sleep(0.5)
        raise PlatformError("后台浏览器没能启动（检查 playwright install chromium 是否完成）")


class PlatformExecutor:
    def __init__(self, profile_dir: Path = DEFAULT_PROFILE, headless: bool | None = None, slow_mo: int = 0):
        if headless is None:
            headless = DEFAULT_HEADLESS
        self.profile_dir = Path(profile_dir)
        self.headless = headless
        self.slow_mo = slow_mo
        self._pw = None
        self._browser = None
        self._ctx = None
        self.page = None

    # ---------- 生命周期 ----------
    def __enter__(self):
        from playwright.sync_api import sync_playwright  # 延迟导入：解析器测试不需要 playwright

        self._pw = sync_playwright().start()
        port = ensure_background_browser(self._pw, self.profile_dir)
        try:
            self._browser = self._pw.chromium.connect_over_cdp(f"http://127.0.0.1:{port}")
        except Exception:
            # 端口上不是我们的浏览器（或它卡死了）：重新启动一个再连
            port = ensure_background_browser(self._pw, self.profile_dir, force=True)
            self._browser = self._pw.chromium.connect_over_cdp(f"http://127.0.0.1:{port}")
        self._ctx = self._browser.contexts[0] if self._browser.contexts else self._browser.new_context()
        self._ctx.on("page", _beijing_tz)  # 新标签页也按北京时间渲染
        self.page = self._ctx.new_page()
        _beijing_tz(self.page)
        return self

    def __exit__(self, *exc):
        # 只关自己开的标签页、断开连接；浏览器进程留在后台给下一次调用复用（不会再抢前台）。
        try:
            if self.page and not self.page.is_closed():
                self.page.close()
        except Exception:
            pass
        if self._pw:
            self._pw.stop()

    def show(self) -> None:
        """需要人操作（登录）时才把窗口移到屏幕上并切到前台。"""
        try:
            cdp = self._ctx.new_cdp_session(self.page)
            win = cdp.send("Browser.getWindowForTarget")["windowId"]
            cdp.send("Browser.setWindowBounds", {"windowId": win, "bounds": {"left": 80, "top": 60, "windowState": "normal"}})
            self.page.bring_to_front()
        except Exception:
            pass
        app = _app_bundle(self._pw.chromium.executable_path)
        if sys.platform == "darwin" and app:
            subprocess.run(["open", "-a", app], capture_output=True)

    def hide(self) -> None:
        try:
            cdp = self._ctx.new_cdp_session(self.page)
            win = cdp.send("Browser.getWindowForTarget")["windowId"]
            cdp.send("Browser.setWindowBounds", {"windowId": win, "bounds": {"left": -3000, "top": -3000}})
        except Exception:
            pass

    # ---------- 页面操作 ----------
    def problem_url(self, contest: str, problem: str) -> str:
        return f"{BASE_URL}/contests/{contest}/problems/{problem}"

    def open_problem(self, contest: str, problem: str) -> None:
        self.page.goto(self.problem_url(contest, problem), wait_until="domcontentloaded")
        self.page.wait_for_function(
            "() => window.monaco && window.monaco.editor.getModels().length > 0", timeout=60_000
        )
        if "/login" in self.page.url or "signin" in self.page.url:
            raise PlatformError("未登录：请先运行 `python -m autosubmit login`（或双击 开始比赛.command）登录")

    def logged_in_user(self) -> str | None:
        """从 Next.js 的 __NEXT_DATA__ 读当前会话用户名；未登录返回 None。"""
        try:
            return self.page.evaluate(_SESSION_JS)
        except Exception:
            return None

    def list_problems(self, contest: str, hint: str | None = None) -> list[str]:
        """比赛内全部题目 slug：先看比赛页，再看题目页侧栏（页面里互相有链接）。"""
        found: list[str] = []
        urls = [f"{BASE_URL}/contests/{contest}"]
        if hint:
            urls.append(self.problem_url(contest, hint))
        for url in urls:
            self.page.goto(url, wait_until="domcontentloaded")
            for _ in range(20):
                slugs = self.page.evaluate(_PROBLEM_LINK_JS, contest)
                if slugs:
                    break
                self.page.wait_for_timeout(1000)
            found += [s for s in slugs if s not in found]
        if hint and hint not in found:
            found.append(hint)
        return found

    def wait_login(self, contest: str, timeout_s: float = 900, say=print) -> str:
        """已登录直接返回用户名；否则在当前窗口等用户登录（不打断 GitHub 授权页）。"""
        self.page.goto(f"{BASE_URL}/contests/{contest}", wait_until="domcontentloaded")
        self.page.wait_for_timeout(1500)
        user = self.logged_in_user()
        if user:
            return user
        self.show()
        say("请在弹出的浏览器窗口里点 Sign in，用 GitHub 登录。登录成功后会自动继续。")
        start = time.time()
        while time.time() - start < timeout_s:
            time.sleep(3)
            url = self.page.url
            if BASE_URL.split("//")[1] in url and "login" not in url and "signin" not in url:
                user = self.logged_in_user()
                if not user:  # 回到站点后页面可能未刷新会话
                    try:
                        self.page.reload(wait_until="domcontentloaded")
                        self.page.wait_for_timeout(1500)
                        user = self.logged_in_user()
                    except Exception:
                        pass
                if user:
                    self.hide()
                    return user
        raise PlatformError("等待登录超时")

    def select_language(self, lang: str) -> None:
        target = LANG_LABEL[lang]
        labels = "|".join(re.escape(v) for v in LANG_LABEL.values())
        btn = self.page.get_by_role("button", name=re.compile(rf"^({labels})$"))
        if btn.count() == 0:
            raise PlatformError("找不到语言选择按钮")
        if btn.first.inner_text().strip() == target:
            return
        btn.first.click()
        option = self.page.get_by_role("menuitem", name=target)
        if option.count() == 0:
            option = self.page.get_by_role("option", name=target)
        if option.count() == 0:
            option = self.page.get_by_text(target, exact=True)
        option.last.click()
        self.page.wait_for_timeout(1000)
        if btn.first.inner_text().strip() != target:
            raise PlatformError(f"切换语言失败：期望 {target}")

    def set_code(self, code: str) -> None:
        self.page.evaluate("(c) => window.monaco.editor.getModels()[0].setValue(c)", code)
        got = self.page.evaluate("() => window.monaco.editor.getModels()[0].getValue()")
        if got != code:
            raise PlatformError("写入编辑器失败（内容不一致）")

    def _panel_text(self, tab_name: str) -> str:
        tab = self.page.get_by_role("tab", name=tab_name)
        if tab.count():
            try:
                tab.first.click(timeout=2000)
            except Exception:
                pass
        panel = self.page.get_by_role("tabpanel", name=tab_name)
        if panel.count():
            return panel.first.inner_text()
        return self.page.inner_text("main")

    def _wait_terminal(self, tab_name: str, timeout_s: float, poll_s: float = 3.0) -> str:
        start = time.time()
        last = ""
        while time.time() - start < timeout_s:
            last = self._panel_text(tab_name)
            status = parsers.detect_status(last)
            if status == "EVALUATION_IN_PROGRESS":
                raise PlatformError("EVALUATION_IN_PROGRESS：账号已有评测在跑")
            if status in parsers.TERMINAL:
                return last
            time.sleep(poll_s)
        raise PlatformError(f"等待结果超时（{timeout_s}s）；最后文本：{last[:300]}")

    # ---------- 对外操作 ----------
    def run(self, contest: str, problem: str, lang: str, code: str, timeout_s: float = 420) -> dict[str, Any]:
        self.open_problem(contest, problem)
        self.select_language(lang)
        self.set_code(code)
        self.page.get_by_role("button", name="Run", exact=True).click()
        self.page.wait_for_timeout(1500)
        text = self._wait_terminal("Sample run", timeout_s)
        res = parsers.parse_run_panel(text)
        res.update({"kind": "run", "contest": contest, "problem": problem, "lang": lang, "url": self.page.url})
        return res

    def latest_submission(self) -> tuple[str | None, dict[str, Any]]:
        """打开 My submissions，取最新一条的链接与列表摘要。"""
        btn = self.page.get_by_role("button", name="My submissions")
        if btn.count():
            btn.first.click()
            self.page.wait_for_timeout(2000)
        link = self.page.locator("a[href*='/submissions/']").first
        link.wait_for(timeout=30_000)
        href = link.get_attribute("href")
        summary = parsers.parse_submission_list_item(link.inner_text())
        return href, summary

    def _fresh_latest(self, contest: str, problem: str) -> tuple[str | None, dict[str, Any]]:
        """在新标签页重新打开题目页读最新提交，避免读到缓存的列表。"""
        main = self.page
        self.page = self._ctx.new_page()
        try:
            self.open_problem(contest, problem)
            try:
                return self.latest_submission()
            except Exception:
                return None, {}
        finally:
            self.page.close()
            self.page = main

    def submit(self, contest: str, problem: str, lang: str, code: str, timeout_s: float = 900) -> dict[str, Any]:
        prev_href = self._fresh_latest(contest, problem)[0]
        self.open_problem(contest, problem)
        self.select_language(lang)
        self.set_code(code)
        t0 = beijing_now()
        self.page.get_by_role("button", name="Submit", exact=True).click()
        self.page.wait_for_timeout(2000)
        try:
            self._wait_terminal("Submission", timeout_s)
        except PlatformError as e:
            if "EVALUATION_IN_PROGRESS" in str(e):
                raise
            # 面板识别失败时仍尝试从提交列表读取
        # 提交列表可能滞后：轮询直到出现一条不同于提交前最新一条、且不早于本次提交的记录。
        href = summary = None
        start = time.time()
        while time.time() - start < 180:
            href, summary = self._fresh_latest(contest, problem)
            ts = (summary or {}).get("submitted_at_beijing")
            fresh_time = not ts or _dt.datetime.strptime(ts, "%Y-%m-%d %H:%M:%S") >= t0 - _dt.timedelta(seconds=120)
            if href and href != prev_href and fresh_time:
                break
            time.sleep(5)
        else:
            raise PlatformError(f"提交后 180s 内提交列表没有出现新记录（最新 {href}，提交前 {prev_href}）")
        sub_id = parsers.parse_submission_id(href or "")
        if not sub_id:
            raise PlatformError("找不到提交记录链接")
        detail_url = f"{BASE_URL}/submissions/{sub_id}"
        self.page.goto(detail_url, wait_until="domcontentloaded")
        # 详情页可能仍在评测中，轮询直到出现终态
        start = time.time()
        while True:
            text = self.page.inner_text("main")
            res = parsers.parse_submission_detail(text)
            if res.get("status") in parsers.TERMINAL or time.time() - start > timeout_s:
                break
            time.sleep(5)
            self.page.reload(wait_until="domcontentloaded")
        # The newest row may still belong to a previous job; only credit the displayed source.
        # 这条记录已确认是本次点击后新出现的（评测锁保证期间没有别的提交），成绩照常计入。
        # 源码比对只作为附加证据：详情页代码框是虚拟滚动，innerText 只有可见的几行（2026-11-25 实测）。
        res["source_check"] = self._source_check(text, code)
        if res.get("status") != "ACCEPTED" and not res.get("reason"):
            # 错答/编译错时把详情页上的说明（哪个用例、差多少）交给 agent，而不只是状态名
            res["reason"] = text.partition("Submitted code")[0].strip()[-1500:]
        res.update({"kind": "submit", "contest": contest, "problem": problem, "lang": lang,
                    "submission_id": sub_id, "url": detail_url})
        return res

    def _source_check(self, text: str, code: str) -> str:
        try:
            models = self.page.evaluate(
                "() => window.monaco ? window.monaco.editor.getModels().map(m => m.getValue()) : []")
        except Exception:
            models = []
        if any(same_source(m, code) for m in models or []):
            return "match"
        shown = text.partition("Submitted code")[2].strip().removeprefix("Copy code").strip()
        if same_source(shown, code):
            return "match"
        a, b = "".join(shown.split()), "".join(code.split())
        return "partial" if a and b and a[:200] in b else "unverified"

    def fetch_problem(self, contest: str, problem: str, lang: str) -> dict[str, Any]:
        """读取题目页：题面文本、所选语言的起始代码和整页 HTML。不提交任何东西。"""
        self.open_problem(contest, problem)
        self.select_language(lang)
        self.page.wait_for_timeout(1000)
        starter = self.page.evaluate("() => window.monaco.editor.getModels()[0].getValue()")
        return {"contest": contest, "problem": problem, "lang": lang, "url": self.page.url,
                "statement": self.page.inner_text("main"), "starter": starter, "html": self.page.content()}

    def list_submissions(self, contest: str, problem: str, limit: int = 60) -> list[dict[str, Any]]:
        """本账号在这道题上的提交列表（My submissions），每项含 submission_id、状态、总时间、语言文本。"""
        self.open_problem(contest, problem)
        btn = self.page.get_by_role("button", name="My submissions")
        if btn.count():
            btn.first.click()
            self.page.wait_for_timeout(2000)
        links = self.page.locator("a[href*='/submissions/']")
        try:
            links.first.wait_for(timeout=20_000)
        except Exception:
            return []
        rows = []
        for i in range(min(links.count(), limit)):
            link = links.nth(i)
            sub_id = parsers.parse_submission_id(link.get_attribute("href") or "")
            if not sub_id:
                continue
            text = link.inner_text()
            rows.append({"submission_id": sub_id, "lang": parsers.parse_list_language(text),
                         **parsers.parse_submission_list_item(text)})
        return rows

    def read_submission_source(self, sub_id: str) -> dict[str, Any]:
        """提交详情加完整源码。详情页代码框是虚拟滚动，innerText 只有可见几行，所以从 Monaco 模型读。"""
        res = self.read_submission(sub_id)
        code = ""
        for _ in range(10):
            try:
                models = self.page.evaluate(
                    "() => window.monaco ? window.monaco.editor.getModels().map(m => m.getValue()) : []")
            except Exception:
                models = []
            code = max(models or [""], key=len)
            if code.strip():
                break
            self.page.wait_for_timeout(1000)
        if not code.strip():
            try:  # 退路：点 Copy code，从剪贴板读
                self._ctx.grant_permissions(["clipboard-read", "clipboard-write"], origin=BASE_URL)
                self.page.get_by_role("button", name="Copy code").first.click()
                self.page.wait_for_timeout(500)
                code = self.page.evaluate("() => navigator.clipboard.readText()") or ""
            except Exception:
                code = ""
        res["source"] = code
        return res

    def read_submission(self, sub_id: str) -> dict[str, Any]:
        url = f"{BASE_URL}/submissions/{sub_id}"
        self.page.goto(url, wait_until="domcontentloaded")
        self.page.wait_for_timeout(2000)
        res = parsers.parse_submission_detail(self.page.inner_text("main"))
        res.update({"submission_id": sub_id, "url": url})
        return res
