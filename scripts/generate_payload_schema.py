"""Generate this tool's open tsa-cli/1 payload reader catalogue from the local registry."""

import argparse
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "tsa-cli-1.payloads.schema.json"
(CORE_PATH,) = (
    path
    for pattern in ("*/tsa_cli_core.py", "*/utils/tsa_cli_core.py", "src/*/core/tsa_cli_core.py")
    for path in ROOT.glob(pattern)
)
REGISTRY = json.loads(CORE_PATH.with_name("payloads.json").read_bytes())

spec = importlib.util.spec_from_file_location("tsa_cli_core_for_docs", CORE_PATH)
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)


def render():
    """Return the canonical UTF-8 publication, independent of the platform's newline policy."""
    problems = core.payload_problems(REGISTRY)
    if problems:
        raise ValueError("\n".join(problems))
    catalogue = core.payload_reader_schema(REGISTRY)
    return (json.dumps(catalogue, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def check(path):
    """Fail on any byte drift without changing the file."""
    if not path.is_file() or path.read_bytes() != render():
        raise ValueError(f"Missing or stale {path}; run python scripts/generate_payload_schema.py --write")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the catalogue instead of checking it.")
    args = parser.parse_args()
    if args.write:
        OUTPUT.write_bytes(render())
    else:
        try:
            check(OUTPUT)
        except ValueError as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
