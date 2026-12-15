"""Record the tsa-cli/1 response of a CLI child a test started (round 8 §11); see ../../tsa_cli_conformance.py.

Runs the interpreter's own sitecustomize first, then wraps the shared core when the child imports it.
"""

import os
import runpy
import sys
from pathlib import Path

_BASE = Path(sys.base_prefix, "lib", f"python{sys.version_info[0]}.{sys.version_info[1]}", "sitecustomize.py")
if _BASE.is_file():
    runpy.run_path(str(_BASE))

if os.environ.get("TSA_CONFORMANCE_ID") and os.environ.get("TSA_CONFORMANCE_DIR"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import tsa_cli_conformance

    sys.path.pop(0)
    # A verifier or worker the CLI launches is not a second start of this invocation.
    tsa_cli_conformance.CHILD_ID = os.environ.pop("TSA_CONFORMANCE_ID")
    tsa_cli_conformance._write({"kind": "started", "id": tsa_cli_conformance.CHILD_ID, "argv": sys.argv})
    tsa_cli_conformance.install()
