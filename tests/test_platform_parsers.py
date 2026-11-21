import unittest

from harness.platform_exec import (detect_status, parse_run_panel, parse_submission_detail,
                                   parse_submission_id, parse_submission_list_item)
from harness.platform_exec.__main__ import needs_confirm

# 2026-11-21 在官方平台抓到的真实文本（截取）
DETAIL = """My submissions
GELU
CUDA C++
H20

Submitted by

@KimLyu1997

· 2026-11-22 04:29:47.326 (Beijing time)

Accepted

Every test case passed, and your GPU times are scored by the task's rule shown on its page.

Test cases passed

5/5

Total GPU time

437.81 μs

Contest points

875.4157

Evaluation time

0:16 of 5:00

Benchmark results

TEST CASE RUNTIME
4096x4096 48.96 μs
6144x4096 67.89 μs
4096x7168 76.24 μs
4096x8192 85.73 μs
8192x8192 158.99 μs
Submitted code
Copy code
"""

RUN = """Sample run
Passed
Submission
Passed

Evaluated in 0:03 of 5:00

Your output matches the expected output on the sample input; Submit runs every test case and the benchmark.

Input
[[-5 -4.84127]]
Your output
[[0 0]]
Expected output
[[0 0]]
Diff
[[0 0]]
Standard output

[probe-host] name=NVIDIA H20 cc=9.0 sms=78
[probe-device] block0 cycles=1146 smid=64
"""


class TestParsers(unittest.TestCase):
    def test_detail(self):
        r = parse_submission_detail(DETAIL)
        self.assertEqual(r["status"], "ACCEPTED")
        self.assertEqual((r["tests_passed"], r["tests_total"]), (5, 5))
        self.assertAlmostEqual(r["total_us"], 437.81)
        self.assertAlmostEqual(r["points"], 875.4157)
        self.assertEqual(r["eval_seconds"], 16)
        self.assertEqual(len(r["cases"]), 5)
        self.assertEqual(r["cases"][0], {"name": "4096x4096", "runtime_us": 48.96})
        self.assertAlmostEqual(sum(c["runtime_us"] for c in r["cases"]), 437.81, places=2)
        self.assertEqual(r["user"], "KimLyu1997")

    def test_detail_ms_and_gemm_names(self):
        t = DETAIL.replace("437.81 μs", "2.47 ms").replace("4096x4096 48.96 μs", "B=512, N=6144, M=1024 1.20 ms")
        r = parse_submission_detail(t)
        self.assertAlmostEqual(r["total_us"], 2470.0)
        self.assertEqual(r["cases"][0]["name"], "B=512, N=6144, M=1024")
        self.assertAlmostEqual(r["cases"][0]["runtime_us"], 1200.0)

    def test_wrong_answer(self):
        t = DETAIL.replace("Accepted", "Wrong Answer").replace("5/5", "3/5")
        r = parse_submission_detail(t)
        self.assertEqual(r["status"], "WRONG_ANSWER")
        self.assertEqual(r["tests_passed"], 3)

    def test_run_panel(self):
        r = parse_run_panel(RUN)
        self.assertEqual(r["status"], "PASSED")
        self.assertEqual(r["eval_seconds"], 3)
        self.assertIn("[probe-host] name=NVIDIA H20", r["stdout"])
        self.assertIn("smid=64", r["stdout"])
        self.assertEqual(r["sections"]["Your output"], "[[0 0]]")

    def test_in_progress(self):
        self.assertEqual(detect_status("foo EVALUATION_IN_PROGRESS bar"), "EVALUATION_IN_PROGRESS")
        self.assertIsNone(detect_status("Press Run to test your code on the sample input."))

    def test_list_item(self):
        r = parse_submission_list_item(
            "Accepted CUDA C++ • H20 • 2026-11-22 04:29:47 Total GPU time 437.81 μs Contest points 875.4157")
        self.assertEqual(r, {"status": "ACCEPTED", "submitted_at_beijing": "2026-11-22 04:29:47",
                             "total_us": 437.81, "points": 875.4157})
        r = parse_submission_list_item("Compile Error CUDA C++ • H20 • 2026-11-22 05:05:46")
        self.assertEqual(r["status"], "COMPILE_ERROR")

    def test_submission_id(self):
        self.assertEqual(parse_submission_id("/submissions/cmwqv3anwwvku92rsvjqw9hj6"), "cmwqv3anwwvku92rsvjqw9hj6")
        self.assertIsNone(parse_submission_id("/contests/x"))

    def test_confirm_policy(self):
        self.assertFalse(needs_confirm("practice-2026-11-21", True))
        self.assertTrue(needs_confirm("preliminary", True))
        self.assertFalse(needs_confirm("preliminary", False))


if __name__ == "__main__":
    unittest.main()
