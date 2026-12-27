"""Real root responses for leaves without a lifecycle stage."""

import json
import subprocess
import sys
from pathlib import Path

from click.testing import CliRunner

from pypots.cli.pypots_cli import cli
from pypots.utils import tsa_cli_core as core


def run_payload(args, transport, setup=""):
    if transport == "subprocess":
        if setup:
            setup = f"import sys; sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r}); " + setup
        result = subprocess.run(
            [sys.executable, "-c", setup + "from pypots.cli.pypots_cli import main; main()", *args],
            capture_output=True,
            check=False,
            timeout=600,
        )
        raw, code = result.stdout, result.returncode
    else:
        result = CliRunner().invoke(cli, args)
        raw, code = result.stdout_bytes, result.exit_code
    assert raw, result.stderr
    doc = core.load_child(raw)
    assert doc["command"] == (args[0] if args[0] not in ("model", "block", "compose", "data") else " ".join(args[:2]))
    assert doc["payloads"] == 1 and "stage" not in doc["data"] and not doc["questions"]
    shown = json.loads(raw)
    if transport == "compact" or not shown["complete"]:
        assert not shown["complete"] and shown["payloads"] == 1 and shown["data"] == {}
    assert code == int(doc["status"] == "error")
    return doc


def replace_output(patch, replacement, target, *, config=False):
    from pypots.cli import data_payloads, model_payloads

    if sys.platform != "win32":
        replacement.replace(target)
        return

    # Windows allows replacement only after the last writer descriptor closes.
    module = model_payloads if config else data_payloads
    matches = module.matches_file

    def check(file, original):
        if Path(file).absolute() == target.absolute():
            replacement.replace(target)
        return matches(file, original)

    patch.setattr(module, "matches_file", check)
