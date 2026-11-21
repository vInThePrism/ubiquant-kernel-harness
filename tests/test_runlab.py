import ast
import re
import unittest
from pathlib import Path

from harness.runlab import lab_table, parse_lab_stdout

ROOT = Path(__file__).resolve().parents[1]
TENSARA_UTILS = Path("/home/claude/refs/tensara_tensara/engine/utils.py")

SAMPLE = """LAB_ENV name=NVIDIA H20 cc=9.0 sms=78 smclk_khz=1980000 memclk_khz=2619000 bus_bits=6144 l2=62914560 rt=13000 drv=13000
LAB_ATTR variant=naive regs=32 local_bytes=0 smem_static=0 occ_blocks_per_sm=8 threads=256
LAB variant=naive shape=B512_N6144_M1024 median_us=5123.400 min_us=5100.100 reps=30 max_abs_err=0.000e+00
LAB variant=tiled32 shape=B512_N6144_M1024 median_us=1800.250 min_us=1790.000 reps=30 max_abs_err=1.907e-05
LAB variant=tiled32 shape=B512_N8192_M1024 median_us=2400.000 min_us=2390.000 reps=30 max_abs_err=2.000e-05
LAB_ERROR variant=x shape=y msg='RuntimeError:bad thing'
LAB_SKIP variant=tiled32 shape=B1024_N4096_M4096 reason=budget
some unrelated line
LAB_DONE elapsed_s=12.5
"""


class TestLabParse(unittest.TestCase):
    def test_parse(self):
        recs = parse_lab_stdout(SAMPLE)
        kinds = [r["kind"] for r in recs]
        self.assertEqual(kinds, ["env", "attr", "lab", "lab", "lab", "error", "skip", "done"])
        self.assertEqual(recs[0]["name"], "NVIDIA H20")
        self.assertEqual(recs[0]["sms"], 78)
        self.assertEqual(recs[1]["regs"], 32)
        self.assertAlmostEqual(recs[3]["median_us"], 1800.25)
        self.assertAlmostEqual(recs[3]["max_abs_err"], 1.907e-05)
        self.assertEqual(recs[5]["msg"], "RuntimeError:bad thing")
        t = lab_table(recs)
        self.assertAlmostEqual(t["tiled32"]["__total__"], 4200.25)


def _load_tensara_scanner():
    """从 Tensara 源码中抽出平台的 Python 系静态检查函数（不导入其依赖）。"""
    src = TENSARA_UTILS.read_text()
    tree = ast.parse(src)
    wanted = {"_scan_triton_python_forbidden"}
    ns: dict = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            exec(compile(ast.Module([node], []), "tensara_utils", "exec"), ns)
    return ns["_scan_triton_python_forbidden"]


class TestTritonLabCompliance(unittest.TestCase):
    """triton_lab.py 必须能通过平台对 Python 系提交的静态检查。"""

    def setUp(self):
        self.src = (ROOT / "harness/runlab/triton_lab.py").read_text()

    def test_frontend_rules(self):
        # 平台前端检查不去注释：源码任何位置都不能出现这两种写法
        self.assertNotIn("torch" + ".", self.src)
        self.assertNotIn("import " + "torch", self.src)
        self.assertIsNone(re.search(r"exec\s*\(\s*[^)]*\)", self.src))

    @unittest.skipUnless(TENSARA_UTILS.exists(), "需要 tensara 源码")
    def test_tensara_ast_scanner(self):
        scan = _load_tensara_scanner()
        self.assertIsNone(scan(self.src, "triton"))

    def test_python_syntax(self):
        ast.parse(self.src)


if __name__ == "__main__":
    unittest.main()
