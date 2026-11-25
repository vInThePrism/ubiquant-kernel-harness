import hashlib
from unittest.mock import patch

from harness.loop import driver
from harness.loop.search import choose_parent, measurement_scope


def test_branch_uses_absolute_time_and_valid_source(tmp_path):
    rows = [{"decision": "keep", "status": "ACCEPTED", "backend": "platform",
             "cases": [{"name": "small", "runtime_us": 10}, {"name": "big", "runtime_us": 1000}]}]
    for ts, times in [("1", (5, 2000)), ("2", (100, 950))]:
        path = tmp_path / (ts + ".cu")
        path.write_text(ts)
        rows.append({"decision": "lose", "status": "ACCEPTED", "backend": "platform", "ts": ts,
                     "candidate_sha": hashlib.sha256(path.read_bytes()).hexdigest(),
                     "cases": [{"name": name, "runtime_us": t} for name, t in zip(("small", "big"), times)]})
    assert choose_parent(rows, "seed", tmp_path, ".cu", 1)[0]["ts"] == "2"
    assert choose_parent(rows, "seed", tmp_path, ".cu", 0) is None
    (tmp_path / "2.cu").write_text("changed")
    assert choose_parent(rows, "seed", tmp_path, ".cu", 1)[0]["ts"] == "1"


def test_last_submission_cannot_promote_unconfirmed(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_PLATFORM_CONFIRM", "1")  # 复测已改为可选
    st = driver.State(best_total_us=100, submissions_left=1)
    with patch.object(driver, "platform_eval", return_value={"status": "ACCEPTED", "total_us": 70,
                                                             "submission_id": "s1"}) as worker:
        res = driver.evaluate(None, tmp_path, "platform", st, .03)
    assert worker.call_count == 1 and st.submissions_left == 0
    assert driver.decide(res, 100, .03) == "invalid"
    assert "budget" in res["reason"]


def test_scope_changes_with_device_or_oracle(tmp_path):
    cfg = driver.ProblemCfg("test", "practice", "cuda", "solution.cu", 100)
    with patch.object(driver, "REPO", tmp_path):
        cfg.dir.mkdir(parents=True)
        spec = cfg.dir / "local.py"
        spec.write_text("A")
        first = measurement_scope(cfg, "local", tmp_path, {"uuid": "one"})
        assert first != measurement_scope(cfg, "local", tmp_path, {"uuid": "two"})
        spec.write_text("B")
        assert first != measurement_scope(cfg, "local", tmp_path, {"uuid": "one"})


def test_incomplete_acceptance_invalid():
    assert driver.decide({"status": "ACCEPTED", "tests_passed": 5, "tests_total": 6,
                          "total_us": 1}, None, 0) == "invalid"


def test_same_buffers_new_inputs_detect_stale_output_and_late_mutation(monkeypatch):
    import importlib
    import sys
    from types import SimpleNamespace

    class Tensor:
        def __init__(self, value):
            self.value = value

        def clone(self):
            return Tensor(self.value)

        def copy_(self, other):
            self.value = other.value

        def is_floating_point(self):
            return True

        def fill_(self, value):
            self.value = value

    class Generator:
        def __init__(self, device):
            pass

        def manual_seed(self, seed):
            self.value = seed
            return self

    def args(case, generator):
        generator.value += 1
        return [Tensor(generator.value), Tensor(0)], [1]

    fake = SimpleNamespace(Tensor=Tensor, Generator=Generator, equal=lambda a, b: a.value == b.value,
                           cuda=SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setitem(sys.modules, "torch", fake)
    # Load independently of GPU tests which may already have imported real torch.
    spec = importlib.util.find_spec("harness.local.run")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    task = SimpleNamespace(CASES=[{}], make_args=args, reference=lambda a, c: [a[0]],
                           verify=lambda a, e: (a.value == e.value, "mismatch"), case_name=lambda c: "unit")
    for behavior in ("correct", "cache", "mutate"):
        def prepare(values):
            cached = values[0].value
            def launch(x, out):
                out.value = cached if behavior == "cache" else x.value
                if behavior == "mutate" and x.value != cached:
                    x.value = 0
            return launch, values
        result = worker.check(prepare, task, seeds=[1])
        assert result["ok"] == (behavior == "correct")
        if not result["ok"]:
            assert "call 2" in result["cases"][0]["msg"]
