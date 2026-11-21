import json
import tempfile
import unittest
from pathlib import Path

from harness.sol import H20, REGISTRY, analyze
from harness.sol.__main__ import main as sol_main


class TestSol(unittest.TestCase):
    def test_h20_bw(self):
        self.assertAlmostEqual(H20.dram_bw_tbs, 4.0228, places=3)
        self.assertIn("peak_tflops", H20.provisional)

    def test_gelu_bound_and_ceiling(self):
        # 练习赛实测：GELU 5 个用例，T_std = 383.264 us
        rt = {"4096x4096": 48.96, "6144x4096": 67.89, "4096x7168": 76.24,
              "4096x8192": 85.73, "8192x8192": 158.99}
        r = analyze(REGISTRY["gelu"], H20, rt, t_std_us=383.264)
        self.assertTrue(all(c["bound"] == "memory" for c in r["cases"]))
        # 总搬运约 1.376 GB → 约 342 us
        self.assertAlmostEqual(r["sol_total_us"], 342.0, delta=2.0)
        self.assertAlmostEqual(r["runtime_total_us"], 437.81, places=2)
        # 平台当前分数应与页面显示的 875.4157 一致
        # 显示值经过四舍五入，允许 0.01 误差
        self.assertAlmostEqual(r["score_now_total"], 875.4157, delta=0.01)
        self.assertGreater(r["score_ceiling_total"], 1000)
        self.assertLess(r["score_ceiling_total"], 1150)

    def test_gemm_compute_bound(self):
        r = analyze(REGISTRY["gemm-relu"], H20)
        self.assertEqual(len(r["cases"]), 6)
        self.assertTrue(all(c["bound"] == "compute" for c in r["cases"]))
        r32 = analyze(REGISTRY["gemm-relu"], H20, compute_dtype="tf32")
        self.assertLess(r32["sol_total_us"], r["sol_total_us"])

    def test_case_name_matching(self):
        r = analyze(REGISTRY["gemm-relu"], H20, {"B=512,N=6144,M=1024": 1000.0, "bogus": 1.0})
        self.assertIn("runtime_us", r["cases"][0])
        self.assertEqual(r["unmatched_cases"], ["bogus"])

    def test_cli_from_json(self):
        rec = {"status": "ACCEPTED", "cases": [{"name": "4096x4096", "runtime_us": 48.96}]}
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r.jsonl"
            p.write_text(json.dumps({"x": 1}) + "\n" + json.dumps(rec) + "\n")
            self.assertEqual(sol_main(["--problem", "gelu", "--from-json", str(p), "--t-std-ms", "0.383264"]), 0)
            self.assertEqual(sol_main(["--elementwise", "1024x1024", "--json"]), 0)


if __name__ == "__main__":
    unittest.main()
