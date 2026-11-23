"""Compare corresponding launches only when their identity is unambiguous."""
from collections import defaultdict


def compare(parent, child):
    def index(profile):
        groups = defaultdict(list)
        for row in profile.get("launches", []):
            groups[(row["kernel"], str(row.get("grid")), str(row.get("block")))].append(row)
        return groups
    before, after = index(parent), index(child)
    pairs = []
    for key in sorted(before.keys() & after.keys()):
        if len(before[key]) != 1 or len(after[key]) != 1:
            continue
        a, b = before[key][0], after[key][0]
        metrics = {name: b["metrics"][name] - a["metrics"][name]
                   for name in a["metrics"].keys() & b["metrics"].keys()}
        pairs.append(dict(kernel=key[0], parent_id=a["launch_id"], candidate_id=b["launch_id"], delta=metrics))
    return pairs


def resource_deltas(parent, child):
    before, after = parent.get("functions", {}), child.get("functions", {})
    return {name: {key: after[name][key] - before[name][key] for key in after[name].keys() & before[name].keys()}
            for name in after.keys() & before.keys()}
