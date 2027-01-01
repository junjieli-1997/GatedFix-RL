"""Training-only, on-policy task selection. Never store reusable policy trajectories."""
from collections import Counter, defaultdict
import json
import math

EPS = 1e-6
MIX = {"boundary": 7, "hard": 2, "easy": 1}


def classify(rewards):
    if len(rewards) < 2 or not all(map(math.isfinite, rewards)):
        raise ValueError("Need at least two finite rewards")
    if max(rewards) - min(rewards) >= EPS:
        return "boundary"
    return "easy" if min(rewards) >= 1 - EPS else "hard"


class Pools:
    def __init__(self, tasks):
        self.tasks = {t.task_id: t for t in tasks}
        if len(self.tasks) != len(tasks):
            raise ValueError("Duplicate training task IDs")
        self.labels = {}
        self.visits = Counter()

    def observe(self, task_id, rewards):
        if task_id not in self.tasks:
            raise ValueError(f"Unknown training task {task_id}")
        self.labels[task_id] = classify(rewards)
        self.visits[task_id] += 1

    def summary(self):
        counts = defaultdict(Counter)
        for key, label in self.labels.items():
            counts[self.tasks[key].cwe_id][label] += 1
        return dict(counts)

    def pick(self, rng, excluded, use_cwe):
        """Renormalize over non-empty pools. Prefer less visited tasks within each."""
        candidates = defaultdict(list)
        for key, label in self.labels.items():
            if key not in excluded:
                candidates[label].append(key)
        if not candidates:
            raise ValueError("No unused candidates left")
        names = list(candidates)
        label = rng.choices(names, weights=[MIX[n] for n in names])[0]
        keys = candidates[label]
        if use_cwe:
            by_cwe = defaultdict(list)
            for k in keys:
                by_cwe[self.tasks[k].cwe_id].append(k)
            used = Counter(self.tasks[k].cwe_id for k in excluded)
            counts = self.summary()
            weights = []
            for cwe in by_cwe:
                # Smoothed mastery across distinct tasks, with a 20% replay floor.
                mastery = (counts[cwe]["easy"] + 1) / (sum(counts[cwe].values()) + 2)
                weights.append((1 - 0.8 * mastery) / (1 + used[cwe]))
            keys = by_cwe[rng.choices(list(by_cwe), weights=weights)[0]]
        key = rng.choices(keys, weights=[1 / (1 + self.visits[k]) for k in keys])[0]
        return self.tasks[key]

    def load_seed(self, path, config, partial=False):
        data = json.loads(path.read_text())
        if data["config"] != config or data["phase"] != "m1":
            raise ValueError("Pool seed mismatch: check M1, tasks, reward and generation settings")
        for key, rewards in data["rewards"].items():
            if len(rewards) != config["group_size"]:
                raise ValueError("Wrong M1 group size")
            self.observe(key, rewards)
        if not partial and self.labels.keys() != self.tasks.keys():
            raise ValueError("Incomplete M1 pool seed")


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
