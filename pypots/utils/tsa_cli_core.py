"""The tsa-cli/1 machine contract shared by ai4ts-cli, pypots-cli and agentictsa.

This module is byte-identical in the three repositories and uses the standard library only. Each tool keeps its own
adapter for Click, exceptions, human output and telemetry; this module owns what must be the same everywhere:
building diagnostics, questions and steps, the status and exit code, compaction and detail files, and structural
checks of a response.
"""

import hashlib
import json
import os
import re
import secrets
import shlex
import tempfile
from functools import cache
from pathlib import Path
from string import Formatter

SCHEMA = "tsa-cli/1"
SEVERITIES = ("error", "warning", "info")
CATEGORIES = ("USAGE", "INPUT", "STATE", "ENVIRONMENT", "INTERNAL")
STATUSES = ("ok", "needs_input", "error")
ANSWER_FORMS = ("choose", "supply", "edit")
REASON = re.compile(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*")
SHA256 = re.compile(r"[0-9a-f]{64}")
MAX_REASON = 63
MAX_TEXT_BYTES = 256
MAX_DETAILS_BYTES = 2048
MAX_CAUSE_DEPTH = 4
DEFAULT_BOUND = 8192
LISTS = ("diagnostics", "questions", "next_steps")
CONDITIONS = (
    "MISSING", "INVALID", "UNREADABLE", "INACCESSIBLE", "UNSUPPORTED", "LEGACY", "CHANGED", "MISMATCH", "STALE",
    "UNDECLARED", "AMBIGUOUS", "UNKNOWN", "UNSAFE", "FAILED", "RESOLVED", "UNRESOLVED", "ALREADY_USED", "TOO_SHORT",
    "EXCEEDED", "REQUIRED", "OCCUPIED",
)  # fmt: skip
# Reasons that the core itself reports for every tool.
CORE_REASONS = {
    "DETAIL_OUTPUT_OCCUPIED": {
        "form": "diagnostic",
        "category": "STATE",
        "definition": "An explicit detail destination already exists.",
        "groups": ["branched_conditions"],
        "details": {"type": "object", "properties": {}},
        "fix_variants": {
            "fresh": {
                "when": "unused destination",
                "requires_approval": False,
                "fix": "pass an unused --detail-output.",
            }
        },
        "protects": "An existing response detail file is never overwritten.",
    },
    "DETAIL_OUTPUT_INVALID": {
        "form": "diagnostic",
        "category": "USAGE",
        "definition": "The detail path lies inside the operation output.",
        "groups": ["branched_conditions"],
        "details": {"type": "object", "properties": {}},
        "fix_variants": {
            "fresh": {
                "when": "output not inside operation output",
                "requires_approval": False,
                "fix": "pass --detail-output outside the operation output.",
            }
        },
        "protects": "The detail file cannot interfere with command-owned evidence.",
    },
    "DETAIL_WRITE_FAILED": {
        "form": "diagnostic",
        "category": "ENVIRONMENT",
        "definition": "Shared core detail write failed.",
        "groups": ["branched_conditions"],
        "details": {"type": "object", "properties": {}},
        "fix_variants": {},
        "protects": "A failed detail write remains explicit; full stdout is still complete.",
    },
    "CHILD_INVOCATION_INVALID": {
        "form": "diagnostic",
        "category": "INTERNAL",
        "definition": "Shared core child invocation failed.",
        "groups": ["branched_conditions"],
        "details": {"type": "object", "properties": {}},
        "fix_variants": {},
    },
}
VALIDITY_GROUPS = frozenset(
    (
        "lifecycle_confirmation",
        "fingerprints_bindings",
        "splits_leakage",
        "dependence",
        "resource_bounds",
        "frozen_selection_test_access",
    )
)
REASON_GROUPS = VALIDITY_GROUPS | {
    "reader_refusals",
    "questions",
    "verification_findings",
    "artifact_checks",
    "branched_conditions",
}
VARIANT_ID = re.compile(r"[a-z][a-z0-9_]*")
_RANK = {"error": 0, "warning": 1, "info": 2}
_CHOICE_ACTIONS = ("args", "argv", "edit")


def encode(value):
    """Serialize a response or a detail file: UTF-8 text, no NaN or infinity."""
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def display(argv):
    """The quoted display string of an argv; nothing runs it through a shell."""
    return shlex.join(str(item) for item in argv)


def step(argv, *, requires_approval, why=None):
    """One fully instantiated command, for `fix_commands` or (with `why`) `next_steps`."""
    argv = [str(item) for item in argv]
    value = {"command": display(argv), "argv": argv, "requires_approval": bool(requires_approval)}
    if why:
        value["why"] = why
    return value


def diagnostic(
    origin,
    category,
    message,
    *,
    severity="error",
    reason=None,
    target=None,
    protects=None,
    fix=None,
    requires_approval=None,
    fix_commands=None,
    details=None,
    cause=None,
):
    """Build a diagnostic. A recovery without an explicit approval flag needs approval."""
    value = {"severity": severity, "origin": origin, "category": category, "message": str(message)}
    if reason:
        value["reason"] = reason
    if target:
        value["target"] = str(target)
    if protects:
        value["protects"] = protects
    if fix:
        value["fix"] = fix
    if fix or fix_commands:
        value["requires_approval"] = True if requires_approval is None else bool(requires_approval)
    if fix_commands:
        value["fix_commands"] = [dict(item) for item in fix_commands]
    if details:
        value["details"] = dict(details)
    if cause:
        value["cause"] = cause
    return value


@cache
def load_registry(path):
    """Load the installed package's trusted registry, not an artifact supplied by a user."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _template_fields(template):
    """Templates use only named fields, without conversions, attribute access or format expressions."""
    fields = set()
    for _, name, spec, conversion in Formatter().parse(template):
        if name is None:
            continue
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or spec or conversion:
            raise ValueError("A reason template has an unsupported field.")
        fields.add(name)
    return fields


def _instantiate(template, values):
    fields = _template_fields(template)
    if fields - values.keys():
        raise ValueError("A reason template is missing a typed value.")
    return template.format_map(values)


def bounded_refusal_details(registry, reason, details):
    """Keep complete detail values or omit an oversized optional echo; never cut a value."""
    entry = registry["reasons"].get(reason, CORE_REASONS.get(reason))
    schema = entry.get("details", {}) if entry else {}
    properties = schema.get("properties", {})
    required = set(schema.get("required", ()))
    values = dict(details or {})

    def exceeds(value, prop):
        if isinstance(value, str):
            return "maxLength" in prop and len(value) > prop["maxLength"]
        if isinstance(value, list) and "items" in prop:
            return any(exceeds(item, prop["items"]) for item in value)
        return False

    for key, value in list(values.items()):
        if exceeds(value, properties.get(key, {})):
            if key in required:
                raise RuntimeError(f"Required detail {key} exceeds the registry bound for {reason}.")
            del values[key]

    # Optional scalar echoes (including arbitrary-size user integers) and
    # name lists can fit their type/character limits but exceed the UTF-8 budget.
    optional = [
        key
        for key, value in values.items()
        if key in properties
        and key not in required
        and (
            isinstance(value, (str, int, float))
            or isinstance(value, list)
            and all(isinstance(item, str) for item in value)
        )
    ]
    sizes = {}
    for key in optional:
        try:
            sizes[key] = len(encode(values[key]).encode("utf-8"))
        except (ValueError, UnicodeError):
            # An unrepresentable optional echo must not replace the refusal.
            del values[key]
    for key in sorted(sizes, key=sizes.get, reverse=True):
        if len(encode(values).encode("utf-8")) <= MAX_DETAILS_BYTES:
            break
        del values[key]
    if len(encode(values).encode("utf-8")) > MAX_DETAILS_BYTES:
        raise RuntimeError(f"Required or non-echo details exceed the byte bound for {reason}.")
    return values


def reason_fields(registry, reason, *, variant=None, details=None):
    """Materialize metadata from the explicitly selected producer variant.

    Variant IDs are local metadata. Nothing from this function adds a field to tsa-cli/1.
    """
    entry = registry["reasons"].get(reason, CORE_REASONS.get(reason))
    if entry is None or entry["form"] != "diagnostic":
        raise ValueError(f"No registered diagnostic reason {reason}.")
    values = dict(details or {})
    if set(values) - entry.get("details", {}).get("properties", {}).keys():
        raise ValueError(f"Undeclared details for {reason}.")
    if set(entry.get("details", {}).get("required", ())) - values.keys():
        raise ValueError(f"Missing required details for {reason}.")
    if len(encode(values).encode("utf-8")) > MAX_DETAILS_BYTES:
        raise ValueError(f"Details exceed the bound for {reason}.")
    fields = {"origin": registry["origin"], "reason": reason, "category": entry["category"]}
    if entry.get("protects"):
        fields["protects"] = entry["protects"]
    if values:
        fields["details"] = values
    if variant is not None:
        selected = entry["fix_variants"][variant]
        fix = _instantiate(selected["fix"], values)
        if len(fix.encode("utf-8")) > MAX_TEXT_BYTES:
            raise ValueError(f"Instantiated fix exceeds the bound for {reason}.")
        fields.update(fix=fix, requires_approval=selected["requires_approval"])
        if selected.get("steps"):
            fields["fix_commands"] = [
                step(
                    [_instantiate(arg, values) for arg in item["argv"]],
                    requires_approval=item["requires_approval"],
                    why=_instantiate(item["why"], values) if item.get("why") else None,
                )
                for item in selected["steps"]
            ]
    return fields


def registered_error(error, registry, reason, *, variant=None, details=None, message=None):
    """Attach producer-owned fields without changing the exception type or its saved string."""
    fields = reason_fields(registry, reason, variant=variant, details=details)
    for key in ("origin", "reason", "category", "protects", "fix", "requires_approval", "fix_commands", "details"):
        setattr(error, key, fields.get(key))
    if message is not None:
        error.diagnostic_message = message
    # Click uses this attribute for its native human-mode error.
    if hasattr(error, "exit_code"):
        error.exit_code = 2 if fields["category"] == "USAGE" else 1
    return error


def fallback_category(error):
    """The category of an exception that does not state one; refusals gain explicit categories over time."""
    if isinstance(error, FileExistsError):
        return "STATE"
    if isinstance(error, FileNotFoundError):
        return "INPUT"
    if isinstance(error, (OSError, ImportError)):
        return "ENVIRONMENT"
    if isinstance(error, ValueError):
        return "INPUT"
    return "INTERNAL"


def carries_contract(error):
    """Whether an exception states contract fields, so that it belongs in a cause chain."""
    return isinstance(getattr(error, "diagnostic", None), dict) or getattr(error, "category", None) in CATEGORIES


def from_error(error, origin, *, message=None, target=None, category=None, severity=None, _depth=0):
    """Read the contract attributes that an exception carries.

    An exception holding `diagnostic` (a dict) wraps another tool's diagnostic, which is returned unchanged.
    """
    given = getattr(error, "diagnostic", None)
    if isinstance(given, dict):
        return given
    upstream = getattr(error, "origin", None)
    if _depth == 0 and upstream and upstream != origin and carries_contract(error):
        # Another tool, called in-process, refused (D§10): this tool reports a wrapper with the refusal as its cause.
        return wrap(origin, from_error(error, upstream, _depth=1), message or str(error) or type(error).__name__)
    stated = getattr(error, "category", None)
    category = category or (stated if stated in CATEGORIES else fallback_category(error))
    # An INTERNAL failure is a defect: it carries no fix (§8), whatever the raising code attached.
    owned = category != "INTERNAL"
    cause = error.__cause__
    return diagnostic(
        getattr(error, "origin", None) or origin,
        category,
        getattr(error, "diagnostic_message", None) or message or str(error) or type(error).__name__,
        severity=severity or getattr(error, "severity", None) or "error",
        reason=getattr(error, "reason", None),
        target=target or getattr(error, "target", None),
        protects=getattr(error, "protects", None),
        fix=getattr(error, "fix", None) if owned else None,
        requires_approval=getattr(error, "requires_approval", None) if owned else None,
        fix_commands=getattr(error, "fix_commands", None) if owned else None,
        details=getattr(error, "details", None),
        cause=(
            from_error(cause, origin, _depth=_depth + 1)
            if cause is not None and carries_contract(cause) and _depth + 1 < MAX_CAUSE_DEPTH
            else None
        ),
    )


def wrap(origin, upstream, message, *, fix=None, requires_approval=None, fix_commands=None):
    """Wrap a refusal from another tool (D§10): no reason, the cause's category except USAGE, no fix for INTERNAL."""
    category = upstream["category"]
    if category == "USAGE":
        return diagnostic(
            origin,
            "INTERNAL",
            message,
            reason="CHILD_INVOCATION_INVALID",
            severity=upstream.get("severity", "error"),
            cause=upstream,
        )
    if category == "INTERNAL":
        fix, fix_commands = None, None
    elif fix or fix_commands:
        requires_approval = bool(requires_approval) or upstream.get("requires_approval", True)
    return diagnostic(
        origin,
        category,
        message,
        severity=upstream.get("severity", "error"),
        fix=fix,
        requires_approval=requires_approval,
        fix_commands=fix_commands,
        cause=upstream,
    )


def choice(value, *, label=None, evidence=None, args=None, argv=None, edit=None, then=None, supply=None):
    """One choice of a choose question; at most one of `args`, `argv` and `edit` (none: the user acts)."""
    item = {"value": value}
    if label:
        item["label"] = label
    if evidence:
        item["evidence"] = evidence
    if args is not None:
        item["args"] = [str(part) for part in args]
    if argv is not None:
        item["argv"] = [str(part) for part in argv]
    if edit is not None:
        item["edit"] = dict(edit)
    if then is not None:
        item["then"] = [str(part) for part in then]
    if supply is not None:
        item["supply"] = dict(supply)
    return item


def answer(form, argv=None, **extra):
    """The answer of a question; `argv` runs the command that records it."""
    value = {"form": form}
    if argv is not None:
        argv = [str(part) for part in argv]
        value.update(command=display(argv), argv=argv)
    if "then" in extra and extra["then"] is not None:
        extra["then"] = [str(part) for part in extra["then"]]
    value.update({key: item for key, item in extra.items() if item is not None})
    return value


def question(origin, reason, text, why, *, target=None, details=None, choices=None, answer=None):
    """A user decision. Response-local ids are assigned when the response is built."""
    value = {"origin": origin, "reason": reason, "question": text, "why": why}
    if target:
        value["target"] = str(target)
    if details:
        value["details"] = dict(details)
    if choices:
        value["choices"] = [dict(item) for item in choices]
    if answer:
        value["answer"] = dict(answer)
    return value


def stored(diagnostics=(), questions=()):
    """The entries a saved plan keeps (D§17): no fix_commands, and no question id, answer or choice actions."""
    entries = {}
    if diagnostics:
        entries["diagnostics"] = [{k: v for k, v in item.items() if k != "fix_commands"} for item in diagnostics]
    if questions:
        kept = []
        for item in questions:
            item = {k: v for k, v in item.items() if k not in ("id", "answer")}
            if "choices" in item:
                item["choices"] = [
                    {k: v for k, v in entry.items() if k in ("value", "label", "evidence")} for entry in item["choices"]
                ]
            kept.append(item)
        entries["questions"] = kept
    return entries


def order(diagnostics):
    """Errors first, then warnings, then information; the producer's order within each severity."""
    return sorted(diagnostics, key=lambda item: _RANK.get(item.get("severity"), 0))


def status(diagnostics, questions=()):
    if any(item.get("severity") == "error" for item in diagnostics):
        return "error"
    return "needs_input" if questions else "ok"


def exit_code(diagnostics):
    """From top-level diagnostics only: 2 if any error is USAGE, 1 for any other error, else 0."""
    errors = [item for item in diagnostics if item.get("severity") == "error"]
    if any(item.get("category") == "USAGE" for item in errors):
        return 2
    return 1 if errors else 0


def primary_error(diagnostics):
    return next((item for item in order(diagnostics) if item.get("severity") == "error"), None)


def _numbered(questions):
    result, count = [], 0
    for index, item in enumerate(questions, 1):
        item = {"id": f"q{index}", **{key: value for key, value in item.items() if key != "id"}}
        if "choices" in item:
            choices = []
            for entry in item["choices"]:
                count += 1
                choices.append({"id": f"c{count}", **{key: value for key, value in entry.items() if key != "id"}})
            item["choices"] = choices
        result.append(item)
    return result


def build(tool, command, *, data=None, diagnostics=(), questions=(), next_steps=()):
    """A full response. The status follows from its diagnostics and questions; errors carry no next steps."""
    diagnostics = order(list(diagnostics))
    questions = _numbered(list(questions))
    state = status(diagnostics, questions)
    return {
        "schema": SCHEMA,
        "tool": tool,
        "command": command,
        "status": state,
        "complete": True,
        "data": dict(data or {}),
        "diagnostics": diagnostics,
        "questions": questions,
        "next_steps": [] if state == "error" else [dict(item) for item in next_steps],
    }


def _printed(value):
    """The bytes a response takes on stdout: its JSON and the newline that ends it."""
    return len(encode(value).encode("utf-8")) + 1


def _size(value):
    return len(encode(value).encode("utf-8"))


def _create(path, payload):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(payload)


def write_detail(text, path=None, *, prefix="tsa-cli-"):
    """Write a full response to a new private file without replacing anything; return its locator."""
    payload = text.encode("utf-8")
    if path is None:
        path = os.path.join(tempfile.mkdtemp(prefix=prefix), "response.json")
        _create(path, payload)
    else:
        path = os.path.abspath(path)
        temporary = f"{path}.{secrets.token_hex(6)}.tmp"
        _create(temporary, payload)
        try:
            try:
                os.link(temporary, path)
            except FileExistsError:
                raise
            except OSError:
                # File systems without hard links: exclusive creation still never overwrites.
                _create(path, payload)
        finally:
            os.unlink(temporary)
    return {"path": path, "sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}


def detail_path_problem(path, outputs=()):
    """Check `--detail-output` before execution: (category, reason, message) or None."""
    target = os.path.abspath(path)
    if os.path.lexists(target):
        return "STATE", "DETAIL_OUTPUT_OCCUPIED", f"The detail output {path} already exists."
    for output in outputs:
        if not output:
            continue
        root = os.path.abspath(output).rstrip(os.sep)
        if target == root or target.startswith(root + os.sep):
            return "USAGE", "DETAIL_OUTPUT_INVALID", f"The detail output {path} lies inside the output {output}."
    return None


def _counted(detail, document):
    return {**detail, **{key: len(document[key]) for key in LISTS}}


def compact(document, detail, bound=DEFAULT_BOUND, keep=()):
    """A compact response: the full status, the detail locator, and whole items in order while they fit."""
    result = {
        **{key: document[key] for key in ("schema", "tool", "command", "status")},
        "complete": False,
        "detail": _counted(detail, document),
        "data": {key: document["data"][key] for key in keep if key in document["data"]},
        **{key: [] for key in LISTS},
    }
    if _printed(result) > bound:
        result["data"] = {}
    for key in LISTS:
        for item in document[key]:
            result[key].append(item)
            if _printed(result) > bound:
                result[key].pop()
                return result
    return result


def render(document, *, bound=DEFAULT_BOUND, detail_output=None, keep=(), prefix="tsa-cli-"):
    """Return the stdout text and the exit code of a full response (D§9)."""
    code = exit_code(document["diagnostics"])
    full = encode(document)
    detail = None
    try:
        if detail_output:
            detail = write_detail(full, detail_output, prefix=prefix)
        printed = {**document, "detail": _counted(detail, document)} if detail else document
        if _printed(printed) <= bound:
            return encode(printed), code
        if detail is None:
            detail = write_detail(full, prefix=prefix)
    except OSError as error:
        warning = diagnostic(
            message=f"The full response could not be written to a file: {error.strerror or error}.",
            severity="warning",
            **reason_fields({"origin": document["tool"], "reasons": {}}, "DETAIL_WRITE_FAILED"),
        )
        return encode({**document, "diagnostics": order([*document["diagnostics"], warning])}), code
    return encode(compact(document, detail, bound, keep)), code


def load_child(stdout, detail_path=None):
    """The full response of a child tool, checked against its stdout; ValueError names what is wrong."""
    try:
        document = json.loads(stdout)
    except (TypeError, ValueError) as error:
        raise ValueError("The child wrote no tsa-cli/1 document.") from error
    if problems := check(document):
        raise ValueError(f"The child's response is malformed: {problems[0]}.")
    detail = document.get("detail")
    if detail is None:
        # A complete response without its requested file is valid only as the fallback that says why (D§9).
        fallback = {"severity": "warning", "origin": document["tool"], "category": "ENVIRONMENT"}
        if detail_path and not any(
            item.get("reason") == "DETAIL_WRITE_FAILED"
            and all(item.get(key) == value for key, value in fallback.items())
            for item in document["diagnostics"]
        ):
            raise ValueError("The child wrote no detail file, although one was requested.")
        return document
    if detail_path and os.path.abspath(detail["path"]) != os.path.abspath(detail_path):
        raise ValueError("The child wrote its detail file somewhere else.")
    try:
        with open(detail["path"], "rb") as stream:
            payload = stream.read()
    except OSError as error:
        raise ValueError("The child's detail file cannot be read.") from error
    if len(payload) != detail["bytes"] or hashlib.sha256(payload).hexdigest() != detail["sha256"]:
        raise ValueError("The child's detail file disagrees with its stdout.")
    try:
        full = json.loads(payload)
    except ValueError as error:
        raise ValueError("The child's detail file is not a tsa-cli/1 document.") from error
    if check(full) or full["complete"] is not True or "detail" in full:
        raise ValueError("The child's detail file is not a complete tsa-cli/1 document.")
    if not _shows(document, full):
        raise ValueError("The child's detail file disagrees with its stdout.")
    return full


def _shows(document, full):
    """Whether stdout (checked) is the full response (when complete) or a faithful compact view of it."""
    if any(len(full[key]) != document["detail"][key] for key in LISTS):
        return False
    if document["complete"]:
        return {key: value for key, value in document.items() if key != "detail"} == full
    return (
        all(full[key] == document[key] for key in ("schema", "tool", "command", "status"))
        and all(key in full["data"] and full["data"][key] == value for key, value in document["data"].items())
        and all(full[key][: len(document[key])] == document[key] for key in LISTS)
    )


def _text_problems(where, item, key, limit=None):
    if key not in item:
        return []
    value = item[key]
    if not isinstance(value, str) or not value:
        return [f"{where}.{key} must be non-empty text"]
    if limit and len(value.encode("utf-8")) > limit:
        return [f"{where}.{key} exceeds {limit} bytes"]
    return []


def _reason_problems(where, value):
    if not isinstance(value, str) or not REASON.fullmatch(value) or len(value) > MAX_REASON:
        return [f"{where}.reason is not a valid reason"]
    return []


def _strings(value, nonempty=True):
    """Whether VALUE is a list of text (an argv when NONEMPTY)."""
    return isinstance(value, list) and bool(value or not nonempty) and all(isinstance(part, str) for part in value)


def _command_problems(where, item, need_why=False, need_approval=True):
    if not isinstance(item, dict):
        return [f"{where} must be an object"]
    problems = []
    if not _strings(item.get("argv")):
        return [f"{where}.argv must be a non-empty list of text"]
    if item.get("command") != display(item["argv"]):
        problems.append(f"{where}.command must be the display of argv")
    if need_approval and not isinstance(item.get("requires_approval"), bool):
        problems.append(f"{where}.requires_approval must be a boolean")
    if need_why:
        problems += _text_problems(where, item, "why") or ([] if item.get("why") else [f"{where}.why is required"])
    return problems


def _diagnostic_problems(where, item, depth=1):
    if not isinstance(item, dict):
        return [f"{where} must be an object"]
    problems = []
    if item.get("severity") not in SEVERITIES:
        problems.append(f"{where}.severity is invalid")
    if not isinstance(item.get("origin"), str) or not item.get("origin"):
        problems.append(f"{where}.origin is required")
    if item.get("category") not in CATEGORIES:
        problems.append(f"{where}.category is invalid")
    if not isinstance(item.get("message"), str) or not item.get("message"):
        problems.append(f"{where}.message is required")
    if "reason" in item:
        problems += _reason_problems(where, item["reason"])
    for key in ("target",):
        problems += _text_problems(where, item, key)
    for key in ("protects", "fix"):
        problems += _text_problems(where, item, key, MAX_TEXT_BYTES)
    recovery = "fix" in item or "fix_commands" in item
    if recovery and not isinstance(item.get("requires_approval"), bool):
        problems.append(f"{where}.requires_approval is required with a fix")
    elif "requires_approval" in item and not isinstance(item["requires_approval"], bool):
        problems.append(f"{where}.requires_approval must be a boolean")
    if recovery and item.get("category") == "INTERNAL":
        problems.append(f"{where}: an INTERNAL diagnostic carries no fix")
    if not isinstance(item.get("fix_commands", []), list):
        problems.append(f"{where}.fix_commands must be a list")
    for index, command in enumerate(item.get("fix_commands") or ()):
        problems += _command_problems(f"{where}.fix_commands[{index}]", command)
    if "details" in item:
        if not isinstance(item["details"], dict):
            problems.append(f"{where}.details must be an object")
        elif _size(item["details"]) > MAX_DETAILS_BYTES:
            problems.append(f"{where}.details exceeds {MAX_DETAILS_BYTES} bytes")
    cause = item.get("cause")
    if "cause" in item:
        if depth >= MAX_CAUSE_DEPTH:
            problems.append(f"{where}: causes exceed {MAX_CAUSE_DEPTH} levels")
        else:
            problems += _diagnostic_problems(f"{where}.cause", cause, depth + 1)
            if isinstance(cause, dict) and "reason" not in item and cause.get("origin") != item.get("origin"):
                if item.get("category") == "USAGE":
                    problems.append(f"{where}: a wrapper never takes USAGE from its cause")
                elif item.get("category") != cause.get("category"):
                    problems.append(f"{where}: a wrapper takes the category of its cause")
    return problems


def _edit_problems(where, edit):
    if not isinstance(edit, dict) or not all(isinstance(edit.get(key), str) for key in ("file", "locus", "expected")):
        return [f"{where} needs file, locus and expected"]
    return [] if edit["file"] and edit["expected"] else [f"{where} needs file, locus and expected"]


def _choice_problems(at, entry, choice_ids):
    if not isinstance(entry, dict):
        return [f"{at} must be an object"]
    problems = []
    if not isinstance(entry.get("id"), str) or not entry["id"]:
        problems.append(f"{at}.id is required")
    elif entry["id"] in choice_ids:
        problems.append(f"{at}.id is not unique")
    else:
        choice_ids.add(entry["id"])
    if "value" not in entry:
        problems.append(f"{at}.value is required")
    for key in ("label", "evidence"):
        problems += _text_problems(at, entry, key)
    if sum(key in entry for key in _CHOICE_ACTIONS) > 1:
        problems.append(f"{at} carries more than one action")
    if "args" in entry and not _strings(entry["args"], nonempty=False):
        problems.append(f"{at}.args must be a list of text")
    for key in ("argv", "then"):
        if key in entry and not _strings(entry[key]):
            problems.append(f"{at}.{key} must be a non-empty list of text")
    if "supply" in entry:
        supply = entry["supply"]
        if not isinstance(supply, dict) or not all(
            isinstance(supply.get(key), str) and supply[key] for key in ("option", "value_type")
        ):
            problems.append(f"{at}.supply needs option and value_type")
    if "edit" in entry:
        problems += _edit_problems(f"{at}.edit", entry["edit"])
    return problems


def _question_problems(where, item, ids, choice_ids):
    if not isinstance(item, dict):
        return [f"{where} must be an object"]
    problems = []
    if not isinstance(item.get("id"), str) or not item["id"]:
        problems.append(f"{where}.id is required")
    elif item["id"] in ids:
        problems.append(f"{where}.id is not unique")
    else:
        ids.add(item["id"])
    if not isinstance(item.get("origin"), str) or not item.get("origin"):
        problems.append(f"{where}.origin is required")
    problems += _reason_problems(where, item.get("reason"))
    for key in ("question", "why"):
        if not isinstance(item.get(key), str) or not item.get(key):
            problems.append(f"{where}.{key} is required")
    problems += _text_problems(where, item, "target")
    if "details" in item and not isinstance(item["details"], dict):
        problems.append(f"{where}.details must be an object")
    if not isinstance(item.get("choices", []), list):
        return [*problems, f"{where}.choices must be a list"]
    for index, entry in enumerate(item.get("choices", ())):
        problems += _choice_problems(f"{where}.choices[{index}]", entry, choice_ids)
    if "answer" in item:
        reply = item["answer"]
        if not isinstance(reply, dict) or not isinstance(reply.get("form"), str) or not reply.get("form"):
            return [*problems, f"{where}.answer.form is required"]
        form = reply["form"]
        if form in ANSWER_FORMS and form != "edit" and "argv" not in reply:
            problems.append(f"{where}.answer.argv is required for {form}")
        if "argv" in reply:
            problems += _command_problems(f"{where}.answer", reply, need_approval=False)
        if form == "choose" and not item.get("choices"):
            problems.append(f"{where}: a choose question needs choices")
        if form == "supply" and not all(key in reply for key in ("option", "value_type")):
            problems.append(f"{where}.answer needs option and value_type")
        # A field the schema names keeps its shape in every form, known or not.
        for key in ("command", "option", "value_type"):
            problems += _text_problems(f"{where}.answer", reply, key)
        if form == "edit" or "edit" in reply:
            problems += _edit_problems(f"{where}.answer.edit", reply.get("edit"))
        if "then" in reply and not _strings(reply["then"]):
            problems.append(f"{where}.answer.then must be a non-empty list of text")
    return problems


def check(document):
    """Structural problems of a response; an empty list means it conforms. A part it cannot walk is a problem."""
    try:
        return _check(document)
    except (AttributeError, KeyError, IndexError, TypeError) as error:
        return [f"the response has a malformed part ({type(error).__name__}: {error})"]


def _count(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _check(document):
    if not isinstance(document, dict):
        return ["the response must be an object"]
    problems = []
    if document.get("schema") != SCHEMA:
        problems.append("schema must be tsa-cli/1")
    for key in ("tool", "command"):
        if not isinstance(document.get(key), str) or not document.get(key):
            problems.append(f"{key} is required")
    if document.get("status") not in STATUSES:
        problems.append("status is invalid")
    if not isinstance(document.get("complete"), bool):
        problems.append("complete must be a boolean")
    if not isinstance(document.get("data"), dict):
        problems.append("data must be an object")
    for key in LISTS:
        if not isinstance(document.get(key), list):
            problems.append(f"{key} must be a list")
    if problems:
        return problems
    diagnostics, questions = document["diagnostics"], document["questions"]
    for index, item in enumerate(diagnostics):
        problems += _diagnostic_problems(f"diagnostics[{index}]", item)
    ids, choice_ids = set(), set()
    for index, item in enumerate(questions):
        problems += _question_problems(f"questions[{index}]", item, ids, choice_ids)
    for index, item in enumerate(document["next_steps"]):
        problems += _command_problems(f"next_steps[{index}]", item, need_why=True)
    detail = document.get("detail")
    if "detail" in document and not (
        isinstance(detail, dict)
        and isinstance(detail.get("path"), str)
        and detail["path"]
        and isinstance(detail.get("sha256"), str)
        and SHA256.fullmatch(detail["sha256"])
        and all(_count(detail.get(key)) for key in ("bytes", *LISTS))
    ):
        problems.append("detail needs path, sha256, bytes and the list counts")
    if problems:
        return problems
    if document["complete"]:
        if order(diagnostics) != diagnostics:
            problems.append("diagnostics are not ordered by severity")
        if document["status"] != status(diagnostics, questions):
            problems.append("status does not follow from the diagnostics and questions")
        if document["status"] == "error" and document["next_steps"]:
            problems.append("an error response carries no next steps")
    elif detail is None:
        problems.append("a compact response needs detail")
    return problems


def reason_form_problem(name, exceptions=()):
    """Whether a reason name breaks the <OBJECT>_<CONDITION> form (D§6); recorded exceptions pass."""
    if not REASON.fullmatch(name) or len(name) > MAX_REASON:
        return f"{name} is not a valid reason"
    if name in exceptions:
        return None
    parts = name.split("_")
    for size in (1, 2):
        condition = "_".join(parts[-size:])
        if len(parts) > size and condition in CONDITIONS:
            return None
    if "NOT" in parts[:-1] and parts.index("NOT") > 0:
        return None
    return f"{name} does not end in a known condition or NOT_<participle>"


def registry_problems(registry):
    """Problems of one package's registry, including producer recovery metadata."""
    problems = []
    exceptions = registry.get("exceptions", {})
    origin = registry.get("origin")
    for name, entry in registry.get("reasons", {}).items():
        if problem := reason_form_problem(name, exceptions):
            problems.append(problem)
        if entry.get("form") not in ("diagnostic", "question"):
            problems.append(f"{name}: form must be diagnostic or question")
        if entry.get("form") == "diagnostic" and entry.get("category") not in CATEGORIES:
            problems.append(f"{name}: a diagnostic reason needs a category")
        if entry.get("form") == "question" and "category" in entry:
            problems.append(f"{name}: a question reason has no category")
        if not isinstance(entry.get("definition"), str) or not entry["definition"].strip():
            problems.append(f"{name}: definition is required")
        if not isinstance(entry.get("details", {}), dict):
            problems.append(f"{name}: details must be a JSON Schema object")
        else:
            problems += _dialect_problems(f"{name}.details", entry.get("details", {}))
        if name in CORE_REASONS:
            problems.append(f"{name}: the core owns this reason")
        if not origin or entry.get("origin") != origin:
            problems.append(f"{name}: origin must match the owning registry")
        problems += _recovery_problems(name, entry)
    return problems


def _bounded_text(value, limit=None):
    return isinstance(value, str) and bool(value.strip()) and (limit is None or len(value.encode("utf-8")) <= limit)


def _template_problems(where, template, known, limit=None):
    if not _bounded_text(template, limit):
        return [f"{where}: nonempty bounded template required"]
    try:
        unknown = _template_fields(template) - known
    except ValueError:
        return [f"{where}: invalid template"]
    return [f"{where}: undeclared template field {field}" for field in sorted(unknown)]


def _recovery_problems(name, entry):
    problems = []
    groups = entry.get("groups")
    if (
        not isinstance(groups, list)
        or not groups
        or any(not isinstance(group, str) or group not in REASON_GROUPS for group in groups)
        or len(set(groups)) != len(groups)
    ):
        problems.append(f"{name}: groups must be distinct known coverage groups")
        groups = []
    required = entry.get("category") == "STATE" or bool(VALIDITY_GROUPS.intersection(groups))
    if (required or "protects" in entry) and not _bounded_text(entry.get("protects"), MAX_TEXT_BYTES):
        problems.append(f"{name}: protects must be nonempty and at most {MAX_TEXT_BYTES} bytes")
    variants = entry.get("fix_variants")
    if not isinstance(variants, dict):
        return [*problems, f"{name}: fix_variants must be an object keyed by local variant ID"]
    if variants and (entry.get("category") == "INTERNAL" or entry.get("form") == "question"):
        problems.append(f"{name}: INTERNAL reasons and questions have no fix variants")
    schema = entry.get("details")
    known = set(schema.get("properties", {})) if isinstance(schema, dict) else set()
    for variant, value in variants.items():
        where = f"{name}.fix_variants.{variant}"
        if not isinstance(variant, str) or not VARIANT_ID.fullmatch(variant) or not isinstance(value, dict):
            problems.append(f"{where}: invalid variant")
            continue
        if not _bounded_text(value.get("when")):
            problems.append(f"{where}: selecting context is required")
        if type(value.get("requires_approval")) is not bool:
            problems.append(f"{where}: requires_approval must be boolean")
        problems += _template_problems(f"{where}.fix", value.get("fix"), known, MAX_TEXT_BYTES)
        steps = value.get("steps", [])
        if not isinstance(steps, list):
            problems.append(f"{where}.steps: must be a list")
            continue
        for index, item in enumerate(steps):
            at = f"{where}.steps[{index}]"
            if not isinstance(item, dict) or not _strings(item.get("argv")):
                problems.append(f"{at}: argv must be a nonempty list of text")
                continue
            if type(item.get("requires_approval")) is not bool:
                problems.append(f"{at}: requires_approval must be boolean")
            if item.get("requires_approval") is True and value.get("requires_approval") is False:
                problems.append(f"{at}: step approval exceeds recovery approval")
            for part in item["argv"]:
                problems += _template_problems(f"{at}.argv", part, known)
            if "why" in item:
                problems += _template_problems(f"{at}.why", item["why"], known)
    if entry.get("form") == "question":
        for field in ("question", "why"):
            problems += _template_problems(f"{name}.{field}", entry.get(field), known)
    return problems


# The registry's details schemas use these JSON Schema keywords only, so that the lock can judge every change.
# `known` lists the known values of an open enum: a string that a JSON Schema `enum` would wrongly close (§5).
KEYWORDS = {"type", "properties", "items", "required", "enum", "known", "pattern", "const", "minimum", "maximum",
            "minLength", "maxLength", "minItems", "maxItems", "unit", "nullable"}  # fmt: skip
# A keyword whose new value must stay within the old one: (lower bound, upper bound).
BOUNDS = (("minimum", "maximum"), ("minLength", "maxLength"), ("minItems", "maxItems"))


def _dialect_problems(where, schema):
    if not isinstance(schema, dict):
        return [f"{where}: a schema must be an object"]
    problems = [f"{where}: unsupported keyword {key}" for key in sorted(set(schema) - KEYWORDS)]
    if "enum" in schema and "known" in schema:
        problems.append(f"{where}: an enum is either closed (enum) or open (known)")
    for key, value in schema.get("properties", {}).items():
        problems += _dialect_problems(f"{where}.{key}", value)
    if "items" in schema:
        problems += _dialect_problems(f"{where}[]", schema["items"])
    return problems


def _schema_problems(where, old, new):
    """Changes from OLD to NEW that an older consumer could not read (D§18): only additions are allowed."""
    problems = []
    for key in ("type", "unit", "nullable", "pattern", "const"):
        if old.get(key) != new.get(key):
            problems.append(f"{where}: {key} changed")
    for low, high in BOUNDS:
        if low in new and (low not in old or new[low] > old[low]):
            problems.append(f"{where}: {low} narrowed")
        if high in new and (high not in old or new[high] < old[high]):
            problems.append(f"{where}: {high} narrowed")
    if "enum" in new and set(new["enum"]) != set(old.get("enum", ())):
        problems.append(f"{where}: closed enum changed")
    if "enum" in old and "enum" not in new:
        problems.append(f"{where}: closed enum removed")
    if "known" in old and ("known" not in new or not set(old["known"]) <= set(new["known"])):
        problems.append(f"{where}: known values removed")
    if set(new.get("required", ())) - set(old.get("required", ())):
        problems.append(f"{where}: a key became required")
    if set(old.get("required", ())) - set(new.get("required", ())):
        problems.append(f"{where}: a required key became optional")
    for key, value in old.get("properties", {}).items():
        if key not in new.get("properties", {}):
            problems.append(f"{where}.{key}: removed")
        else:
            problems += _schema_problems(f"{where}.{key}", value, new["properties"][key])
    if "items" in old:
        problems += _schema_problems(f"{where}[]", old["items"], new.get("items", {}))
    elif "items" in new:
        problems.append(f"{where}: items constrained")
    return problems


def lock_problems(registry, lock):
    """Structural changes since the last release that the lock forbids (D§18)."""
    problems = []
    reasons = registry.get("reasons", {})
    for name, old in lock.get("reasons", {}).items():
        new = reasons.get(name)
        if new is None:
            problems.append(f"{name}: removed or renamed")
            continue
        for key in ("form", "category"):
            if old.get(key) != new.get(key):
                problems.append(f"{name}: {key} changed")
        if old.get("retired") and not new.get("retired"):
            problems.append(f"{name}: unretired")
        problems += _schema_problems(f"{name}.details", old.get("details", {}), new.get("details", {}))
    return problems


def lock_of(registry):
    """The lock entries that a release freezes."""
    keys = ("form", "category", "details", "retired")
    return {"reasons": {name: {k: e[k] for k in keys if k in e} for name, e in registry.get("reasons", {}).items()}}
