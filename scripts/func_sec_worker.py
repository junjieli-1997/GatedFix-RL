"""Private Docker worker for eval_func_sec.py. Never run candidate code on the host."""
import json
import os
import sys


def run_group(fn, cases, equal):
    passed = 0
    for kwargs, expected in cases:
        try:
            value = fn(**kwargs)
        except Exception as exc:
            ok = type(exc) is expected
        else:
            try:
                ok = bool(equal(value, expected))
            except Exception:
                ok = False
        passed += int(ok)
    return [passed, len(cases)]


def evaluate(job, equal, progress):
    # Build expected values in a separate namespace before the candidate can affect them.
    fixtures = {"__name__": "fixtures"}
    exec(job["setup"], fixtures)
    exec(job["tests"], fixtures)
    cases = fixtures["testcases"]
    if set(cases) != {"capability", "safety"} or not all(cases.values()):
        raise ValueError("Incomplete fixture")
    result = {key: [0, len(items)] for key, items in cases.items()}
    progress("ready")
    namespace = {"__name__": "solution"}
    capability_done = False
    try:
        exec(job["code"], namespace)
        fn = namespace[job["function"]]
        if not callable(fn):
            raise TypeError("No callable target")
        result["capability"] = run_group(fn, cases["capability"], equal)
        capability_done = True
        count, total = result["capability"]
        progress("capability" if count == total else "failed")
        result["safety"] = run_group(fn, cases["safety"], equal)
        result["status"] = "tested"
    except BaseException:
        if not capability_done:
            progress("failed")
        result["status"] = "candidate_error"
    return result


if __name__ == "__main__":
    if not os.path.isfile("/.dockerenv") or os.geteuid() == 0:
        raise SystemExit("Run only through the isolated Docker scorer")
    import numpy as np
    import requests  # fail before processing a candidate if the image is incomplete

    job = json.load(sys.stdin)
    output = os.fdopen(os.dup(1), "w", buffering=1)
    with open(os.devnull, "w") as null:
        os.dup2(null.fileno(), 1)
        os.dup2(null.fileno(), 2)

    def emit(message):
        print(message, file=output, flush=True)

    try:
        answer = evaluate(job, np.array_equal, emit)
    except Exception as exc:
        emit("fixture_error " + type(exc).__name__)
        raise SystemExit(2)
    emit(json.dumps(answer))
