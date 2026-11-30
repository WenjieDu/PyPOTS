"""Compare migrated profiles against a Git baseline, ignoring evidence hashes and prose summaries."""

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def claims(record):
    return {
        key: (
            claim["status"],
            claim["evidence_level"],
            {(record["evidence"][ref]["path"], record["evidence"][ref]["symbol"]) for ref in claim["evidence"]},
        )
        for key, claim in record["claims"].items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="caaba6bc")
    args = parser.parse_args()
    files = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", args.baseline, "pypots/model_profiles"], cwd=ROOT, text=True
    ).splitlines()
    failures = 0
    total = 0
    for file in sorted(f for f in files if f.endswith(".json")):
        old = json.loads(subprocess.check_output(["git", "show", f"{args.baseline}:{file}"], cwd=ROOT))
        new = json.loads((ROOT / file).read_text())
        before, after = claims(old), claims(new)
        changed = sorted(k for k in before if before[k] != after.get(k))
        added = sorted(after.keys() - before.keys())
        total += len(before)
        failures += len(changed)
        print(
            f"{old['task']}/{old['model']}: {len(before) - len(changed)}/{len(before)} preserved; changed={changed}; added={added}"
        )
        for key in sorted(old.keys() - {"claims", "evidence", "summary", "sources"}):
            if old[key] != new.get(key):
                print(f"  field differs: {key}")
                failures += 1
        for key in before.keys() & after.keys():
            if old["claims"][key]["note"] != new["claims"][key]["note"]:
                print(f"  note differs: {key}")
                failures += 1
        if set(old["sources"]) != set(new["sources"]) and not added:
            print("  source inventory differs")
            failures += 1
    print(f"Baseline claims: {total}; failures: {failures}")
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
