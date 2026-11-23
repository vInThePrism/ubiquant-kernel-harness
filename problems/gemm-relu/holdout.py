"""Judge-only distributions. Seeds and dimensions are recorded for replay."""
import random


def cases(seed):
    rng = random.Random(seed)
    return [dict(B=rng.randrange(9, 90), N=rng.randrange(31, 260), M=rng.randrange(11, 99), distribution=d)
            for d in ("sparse", "cancellation")]


def transform(args, case):
    a, w, bias = args[:3]
    if case["distribution"] == "sparse":
        a[:, ::2].zero_()
        w[:, 1::3].zero_()
    else:
        a[:, 1::2].copy_(a[:, :2*(a.shape[1]//2):2])
        w[:, 1::2].copy_(-w[:, :2*(w.shape[1]//2):2])
        bias.fill_(0.0001)
