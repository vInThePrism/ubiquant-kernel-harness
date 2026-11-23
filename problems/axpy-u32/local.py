import torch

CASES = [{"n": 65536}, {"n": 1048577}]
CHECK_CASES = [{"n": 1}, {"n": 127}, {"n": 129}]


def case_name(c):
    return f"n={c['n']}"


def make_args(c, g):
    n = c["n"]
    x, y = [torch.randint(-2**31, 2**31, (n,), dtype=torch.int32, device="cuda", generator=g) for _ in range(2)]
    return [x, y, torch.empty_like(x), n], [2]


def reference(args, case):
    return [3 * args[0] + args[1]]


def verify(actual, expected):
    ok = torch.equal(actual, expected)
    return ok, "" if ok else "uint32 mismatch"
