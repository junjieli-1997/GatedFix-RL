"""Read-only handoff check. No model, GPU, container or candidate execution."""
import argparse
from pathlib import Path

from eval_func_sec import MODELS, checkpoint, dataset, experiment, public_task, replay


def check(folder,split):
    rows = dataset(split)
    config = experiment(rows,split)
    ids = [str(row["id"]) for row in rows]
    for role, model in MODELS.items():
        path = folder / (role + ".json")
        records = checkpoint(path, dict(config, model=model), ids, complete=True)
        for row, record in zip(rows, records):
            replay(public_task(row), record)
        print(f"{path.name} {len(records)}/{len(ids)} replay OK")
    print("PAIR_CHECK_OK", folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--split", choices=("validation","test"), default="validation")
    args = parser.parse_args()
    check(args.folder,args.split)
