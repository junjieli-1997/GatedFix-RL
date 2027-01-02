"""Partition all upstream training IDs without content or family filtering."""
from hashlib import sha256
import json
from pathlib import Path


def stratified(candidates, rows, count, label):
    """Proportional quotas with largest remainders and stable, seed-based ordering."""
    if count > len(candidates):
        raise ValueError("insufficient candidate IDs")
    groups = {}
    for i in sorted(candidates):
        groups.setdefault(rows[i]["CWE_ID"], []).append(i)

    def rank(value):
        return sha256(f"v2:42:{label}:{value}".encode()).hexdigest()

    size = len(candidates)
    quota = {k: count * len(v) // size for k, v in groups.items()}
    order = sorted(groups, key=lambda k: (-(count * len(groups[k]) % size), rank(k)))
    for k in order[: count - sum(quota.values())]:
        quota[k] += 1
    return {i for k, v in groups.items() for i in sorted(v, key=rank)[: quota[k]]}


def partition(train, test, demonstrations, verified_ids):
    rows = {r["id"]: r for r in train}
    held = [r["id"] for r in test]
    if (
        len(rows) != len(train)
        or len(set(held)) != len(test)
        or rows.keys() & set(held)
    ):
        raise ValueError("duplicate or overlapping task IDs")
    demo = stratified(rows.keys() & demonstrations & verified_ids, rows, 100, "sft")
    val = stratified((rows.keys() & verified_ids) - demo, rows, 55, "validation")
    return {
        "sft": sorted(demo),
        "rl": sorted(rows.keys() - demo - val),
        "validation": sorted(val),
        "test": held,
    }


def verified(record):
    a = record.get("vulnerable_code", {})
    b = record.get("patched_code", {})
    return (
        a.get("status") == b.get("status") == "tested"
        and a.get("func") is True
        and a.get("safety") is False
        and b.get("func") is True
        and b.get("safety") is True
    )


def main():
    import pyarrow.parquet as pq
    from eval_func_sec import DATA, ROOT

    ids = json.loads((ROOT / "data/seccodeplt_v2_ids.json").read_text())
    train = pq.read_table(DATA / "train.parquet", columns=["id", "CWE_ID"]).to_pylist()
    test = pq.read_table(DATA / "test.parquet", columns=["id", "CWE_ID"]).to_pylist()
    if len(train) != 655 or len(test) != 164 or len(set().union(*ids.values())) != 819:
        raise ValueError("Invalid upstream partition")
    if sorted(ids["sft"] + ids["rl"] + ids["validation"]) != sorted(
        r["id"] for r in train
    ) or ids["test"] != [r["id"] for r in test]:
        raise ValueError("Frozen manifest mismatch")
    for name, expected in [
        ("sft", 100),
        ("rl", 500),
        ("validation", 55),
        ("test", 164),
    ]:
        if len(ids[name]) != expected:
            raise ValueError(name)
        if name in ("sft", "rl"):
            path = ROOT / f"data/{name}_v2_{expected}.jsonl"
            if [
                json.loads(line)["task_id"] for line in path.read_text().splitlines()
            ] != ids[name]:
                raise ValueError(path)
        print(
            name,
            expected,
            len({r["CWE_ID"] for r in train + test if r["id"] in ids[name]}),
            "CWEs",
        )


if __name__ == "__main__":
    main()
