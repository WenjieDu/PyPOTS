"""Run the shared tsa-cli/1 contract vectors through this repository's copy of the core.

This file and contract_vectors.json are identical in AI4TS, PyPOTS and AgenticTSA.
"""

import hashlib
import importlib.util
import json
import os
import stat
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = next(path for path in HERE.parents if (path / "pyproject.toml").is_file())
CORE_PATH = next(
    path
    for pattern in ("*/tsa_cli_core.py", "*/utils/tsa_cli_core.py", "src/*/core/tsa_cli_core.py")
    for path in ROOT.glob(pattern)
)
VECTORS = json.loads((HERE / "contract_vectors.json").read_text(encoding="utf-8"))
SCHEMA = json.loads((ROOT / "docs" / "tsa-cli-1.schema.json").read_text(encoding="utf-8"))

spec = importlib.util.spec_from_file_location("tsa_cli_core_under_test", CORE_PATH)
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)


def by_name(section):
    return [pytest.param(item, id=item["name"]) for item in VECTORS[section]]


def test_core_is_the_shared_copy():
    assert hashlib.sha256(CORE_PATH.read_bytes()).hexdigest() == VECTORS["core_sha256"]


@pytest.mark.parametrize("vector", by_name("valid"))
def test_valid(vector):
    assert core.check(vector["document"]) == []
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.Draft202012Validator(SCHEMA).validate(vector["document"])


@pytest.mark.parametrize("vector", by_name("invalid"))
def test_invalid(vector):
    problems = core.check(vector["document"])
    assert any(vector["problem"] in problem for problem in problems), problems


@pytest.mark.parametrize("vector", by_name("exit"))
def test_status_and_exit_code(vector):
    diagnostics = [
        core.diagnostic("ai4ts-cli", category, "m", severity=severity) for severity, category in vector["diagnostics"]
    ]
    questions = [core.question("ai4ts-cli", "CLOCK_UNDECLARED", "Which clock?", "Order.")] * vector["questions"]
    document = core.build("ai4ts-cli", "data plan", diagnostics=diagnostics, questions=questions)
    assert (document["status"], core.exit_code(document["diagnostics"])) == (vector["status"], vector["exit_code"])
    assert core.check(document) == []


@pytest.mark.parametrize("vector", by_name("wrap"))
def test_wrap(vector):
    wrapped = core.wrap(
        "agentictsa",
        vector["upstream"],
        "The child refused.",
        fix=vector["fix"],
        requires_approval=vector["requires_approval"],
    )
    expect = vector["expect"]
    assert wrapped["category"] == expect["category"]
    assert wrapped.get("reason") == expect["reason"]
    assert ("fix" in wrapped) == expect["fix"]
    if "requires_approval" in expect:
        assert wrapped["requires_approval"] is expect["requires_approval"]
    assert wrapped["cause"] == vector["upstream"]
    document = core.build("agentictsa", "forecast run", diagnostics=[wrapped])
    assert core.check(document) == []


def render_document(vector):
    questions = [
        core.question(
            "ai4ts-cli",
            "CLOCK_UNDECLARED",
            "Which column holds the clock of this source? " * 4,
            "The clock decides the order of the observations.",
            answer=core.answer(
                "supply",
                ["ai4ts-cli", "data", "compose", "--input", "sales.csv"],
                option="--timestamp-column",
                value_type="string",
            ),
        )
        for _ in range(vector["questions"])
    ]
    data = {"stage": "prepared"}
    if vector.get("review_items"):
        data["review"] = [
            {
                "key": f"setting_{index}",
                "value": "x" * 40,
                "reason": "Chosen for this study.",
                "locus": {"file": "design.md", "locus": "Settings"},
                "attention": True,
            }
            for index in range(vector["review_items"])
        ]
    diagnostics = (
        [core.diagnostic("ai4ts-cli", "INPUT", "x" * vector["error_bytes"])] if vector.get("error_bytes") else []
    )
    return core.build("ai4ts-cli", "data compose", data=data, diagnostics=diagnostics, questions=questions)


@pytest.mark.parametrize("vector", by_name("render"))
def test_render(vector, tmp_path):
    document = render_document(vector)
    output = str(tmp_path / vector["detail_output"]) if vector.get("detail_output") else None
    text, code = core.render(
        document, bound=vector["bound"], detail_output=output, keep=("stage",) if "review_items" not in vector else ()
    )
    printed = json.loads(text)
    expect = vector["expect"]
    assert core.check(printed) == []
    assert printed["complete"] is expect["complete"]
    assert printed["status"] == expect.get("status", document["status"])
    assert code == expect.get("exit_code", core.exit_code(document["diagnostics"]))
    for key in ("questions", "diagnostics"):
        if key in expect:
            assert len(printed[key]) == expect[key]
    if "data" in expect:
        assert printed["data"] == expect["data"]
    if "warning" in expect:
        assert any(item.get("reason") == expect["warning"] for item in printed["diagnostics"])
    if expect.get("detail"):
        assert core.load_child(text, output) == document
    if not printed["complete"]:
        assert len(text.encode("utf-8")) <= vector["bound"]
        full = core.load_child(text)
        assert full == document
        for key in core.LISTS:
            assert printed[key] == full[key][: len(printed[key])]
            assert printed["detail"][key] == len(full[key])
        if os.name != "nt":
            assert stat.S_IMODE(Path(printed["detail"]["path"]).stat().st_mode) == 0o600


def test_detail_files_never_overwrite(tmp_path):
    target = tmp_path / "detail.json"
    core.write_detail("{}", str(target))
    with pytest.raises(FileExistsError):
        core.write_detail("[]", str(target))
    assert target.read_text() == "{}"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["detail.json"]


def test_detail_output_problems(tmp_path):
    occupied = tmp_path / "taken.json"
    occupied.write_text("{}")
    assert core.detail_path_problem(str(occupied))[1] == "DETAIL_OUTPUT_OCCUPIED"
    assert (
        core.detail_path_problem(str(tmp_path / "out" / "d.json"), [str(tmp_path / "out")])[1]
        == "DETAIL_OUTPUT_INVALID"
    )
    assert core.detail_path_problem(str(tmp_path / "d.json"), [str(tmp_path / "out")]) is None


def test_child_responses_are_checked(tmp_path):
    document = render_document({"questions": 20})
    text, _ = core.render(document, bound=2000)
    printed = json.loads(text)
    Path(printed["detail"]["path"]).write_text("{}")
    with pytest.raises(ValueError, match="disagrees"):
        core.load_child(text)
    with pytest.raises(ValueError, match="no tsa-cli/1 document"):
        core.load_child("Traceback (most recent call last):")
    with pytest.raises(ValueError, match="compact response needs detail"):
        core.load_child(json.dumps({key: value for key, value in printed.items() if key != "detail"}))


def test_errors_carry_their_contract():
    class Refusal(ValueError):
        category = "STATE"
        reason = "PLAN_CHANGED"
        protects = "A confirmed plan is the plan that runs."
        fix = "Restore the plan."
        requires_approval = True

    try:
        try:
            raise Refusal("The plan changed.")
        except Refusal as error:
            raise RuntimeError("The step failed.") from error
    except RuntimeError as error:
        plain = core.from_error(error, "agentictsa")
    assert plain["category"] == "INTERNAL"
    assert plain["cause"]["reason"] == "PLAN_CHANGED"
    assert plain["cause"]["requires_approval"] is True
    assert core.from_error(PermissionError("denied"), "ai4ts-cli")["category"] == "ENVIRONMENT"
    assert core.from_error(FileExistsError("out"), "ai4ts-cli")["category"] == "STATE"
    assert core.from_error(FileNotFoundError("in"), "ai4ts-cli")["category"] == "INPUT"
    assert core.from_error(ModuleNotFoundError("statsmodels"), "ai4ts-cli")["category"] == "ENVIRONMENT"
    undecodable = core.from_error(UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"), "ai4ts-cli")
    assert undecodable["category"] == "INPUT" and "reason" not in undecodable

    upstream = ValueError("x")
    upstream.diagnostic = {"severity": "error", "origin": "pypots-cli", "category": "STATE", "message": "No receipt."}
    upstream.diagnostic["future"] = 1
    assert core.from_error(upstream, "agentictsa") == upstream.diagnostic


def test_an_internal_failure_carries_no_fix():
    failure = RuntimeError("The worker failed.")
    failure.fix, failure.requires_approval = "Read the log.", True
    found = core.from_error(failure, "ai4ts-cli")
    assert found["category"] == "INTERNAL" and "fix" not in found and "requires_approval" not in found
    assert core.check(core.build("ai4ts-cli", "test", diagnostics=[found])) == []


def test_an_in_process_refusal_of_another_tool_is_wrapped():
    class NotReady(ValueError):
        origin, category, reason = "ai4ts-cli", "STATE", "PLAN_NOT_READY"
        fix, requires_approval = "Plan again.", False

    found = core.from_error(NotReady("The plan is not ready."), "pypots-cli")
    assert (found["origin"], found["category"]) == ("pypots-cli", "STATE")
    assert "reason" not in found and "fix" not in found
    assert (found["cause"]["origin"], found["cause"]["reason"]) == ("ai4ts-cli", "PLAN_NOT_READY")
    assert core.from_error(NotReady("Same tool."), "ai4ts-cli")["reason"] == "PLAN_NOT_READY"


@pytest.mark.parametrize("requested", [False, True])
def test_the_bound_covers_the_printed_line(tmp_path, requested):
    for size in range(7900, 8200, 7):
        document = core.build("ai4ts-cli", "test", data={"x": "a" * size})
        detail = str(tmp_path / f"d{size}.json") if requested else None
        text, _ = core.render(document, bound=8192, detail_output=detail)
        assert len(text.encode("utf-8")) + 1 <= 8192, size


def test_a_requested_detail_file_must_exist(tmp_path):
    text = core.encode(core.build("pypots-cli", "doctor", data={"x": 1}))
    assert core.load_child(text)["data"] == {"x": 1}
    with pytest.raises(ValueError, match="no detail file"):
        core.load_child(text, str(tmp_path / "missing.json"))
    # A detail file that cannot be written leaves the full response with a warning that says so (D§9): it is valid.
    taken = tmp_path / "taken.json"
    taken.write_text("{}")
    fallback, _ = core.render(core.build("pypots-cli", "doctor", data={"x": 1}), detail_output=str(taken))
    warning = core.load_child(fallback, str(taken))["diagnostics"][0]
    assert warning["reason"] == "DETAIL_WRITE_FAILED"
    assert warning["protects"] == core.CORE_REASONS["DETAIL_WRITE_FAILED"]["protects"]
    assert warning["severity"] == "warning" and warning["category"] == "ENVIRONMENT"
    assert "fix" not in warning and "fix_commands" not in warning
    assert taken.read_text() == "{}"
    # Only that warning, in that form, from the child itself, excuses the missing file.
    shown = json.loads(fallback)
    for change in ({"severity": "info"}, {"category": "INPUT"}, {"origin": "ai4ts-cli"}):
        diagnostic = {**shown["diagnostics"][0], **change}
        with pytest.raises(ValueError, match="no detail file"):
            core.load_child(json.dumps({**shown, "diagnostics": [diagnostic]}), str(taken))


NESTED = {
    "a question without an id": lambda doc: doc["questions"][0].pop("id"),
    "a choice without an id": lambda doc: doc["questions"][0]["choices"][0].pop("id"),
    "choice args as one string": lambda doc: doc["questions"][0]["choices"][0].update(args="--x a"),
    "a choice supply without its fields": lambda doc: doc["questions"][0]["choices"][0].update(supply=[]),
    "question details as a list": lambda doc: doc["questions"][0].update(details=[]),
    "question choices as an object": lambda doc: doc["questions"][0].update(choices={}),
    "a null choice": lambda doc: doc["questions"][0].update(choices=[None]),
    "fix_commands as an object": lambda doc: doc["diagnostics"][0].update(fix_commands={}),
    "a null cause": lambda doc: doc["diagnostics"][0].update(cause=None),
    "a cause as a list": lambda doc: doc["diagnostics"][0].update(cause=[]),
    "a null fix": lambda doc: doc["diagnostics"][0].update(fix=None),
    "a null detail": lambda doc: doc.update(detail=None),
    "a next step that is no object": lambda doc: doc.update(next_steps=[None]),
    "an answer option of null in a new form": lambda doc: doc["questions"][0]["answer"].update(form="new", option=None),
    "a choose answer with an edit of null": lambda doc: doc["questions"][0]["answer"].update(edit=None),
    "a value_type that is no text": lambda doc: doc["questions"][0]["answer"].update(value_type=123),
    "a supply answer with empty texts": lambda doc: doc["questions"][0]["answer"].update(
        form="supply", option="", value_type=""
    ),
    "an edit answer with a command of null": lambda doc: doc["questions"][0].update(
        answer={"form": "edit", "edit": {"file": "plan.json", "locus": "/x", "expected": "x"}, "command": None}
    ),
    "requires_approval of null without a fix": lambda doc: doc["diagnostics"].__setitem__(
        0, {**core.diagnostic("pypots-cli", "INPUT", "Odd.", severity="warning"), "requires_approval": None}
    ),
}
NEW = {
    "an unknown field": lambda doc: doc.update(future_field={"foo": None}),
    "an unknown answer form with an unknown field": lambda doc: doc["questions"][0]["answer"].update(
        form="future", new_option=1
    ),
    "a new value type": lambda doc: doc["questions"][0]["answer"].update(
        form="supply", option="--value", value_type="future_type"
    ),
    "an edit with an empty locus": lambda doc: doc["questions"][0].update(
        answer={"form": "edit", "edit": {"file": "plan.json", "locus": "", "expected": "x"}}
    ),
}


def nested_document():
    question = core.question(
        "pypots-cli", "VALUE_UNDECLARED", "Which value?", "Choose one.",
        choices=[core.choice("a", label="A", args=["--value", "a"])],
        answer=core.answer("choose", ["pypots-cli", "doctor", "--json"]),
    )  # fmt: skip
    warning = core.diagnostic(
        "pypots-cli", "INPUT", "Odd.", severity="warning", fix="Look.", fix_commands=[], requires_approval=False
    )
    return core.build("pypots-cli", "doctor", diagnostics=[warning], questions=[question])


@pytest.mark.parametrize("name", NEW)
def test_known_shapes_leave_room_for_new_fields_forms_and_values(name):
    document = nested_document()
    NEW[name](document)
    assert core.check(document) == [], name


@pytest.mark.parametrize("name", NESTED)
def test_nested_shapes_are_checked(name):
    document = nested_document()
    assert core.check(document) == []
    NESTED[name](document)
    assert core.check(document), name
    with pytest.raises(ValueError):
        core.load_child(json.dumps(document))


@pytest.mark.parametrize("compact", [False, True])
def test_stdout_preserves_detail_value_types(tmp_path, compact):
    full = core.build("t", "x", data={"rows": 1, "padding": "x" * (9000 if compact else 0)})
    path = str(tmp_path / "detail.json")
    text, _ = core.render(full, detail_output=path, keep=("rows",))
    shown = json.loads(text)
    assert shown["complete"] is not compact and shown["data"]["rows"] == 1
    shown["data"]["rows"] = True
    with pytest.raises(ValueError, match="disagrees"):
        core.load_child(json.dumps(shown), path)


def test_a_child_detail_file_must_match_its_stdout(tmp_path):
    full = core.build("pypots-cli", "doctor", data={"x": 1}, questions=[])
    path = str(tmp_path / "detail.json")
    text, _ = core.render(full, detail_output=path)
    assert core.load_child(text, path)["data"] == {"x": 1}
    edited = json.loads(text)
    edited["data"]["x"] = 2
    with pytest.raises(ValueError, match="disagrees"):
        core.load_child(json.dumps(edited), path)
    for malformed in ([], {"path": 3}):
        with pytest.raises(ValueError, match="malformed"):
            core.load_child(json.dumps({**edited, "detail": malformed}), path)
    compact, _ = core.render(render_document({"questions": 30}), bound=3000, detail_output=str(tmp_path / "c.json"))
    shown = json.loads(compact)
    assert len(core.load_child(compact, str(tmp_path / "c.json"))["questions"]) == 30
    shown["questions"][0]["question"] = "Something else?"
    with pytest.raises(ValueError, match="disagrees"):
        core.load_child(json.dumps(shown), str(tmp_path / "c.json"))
    shown = json.loads(compact)
    for key, value in (("data", {**shown["data"], "invented": None}), ("complete", "bad")):
        with pytest.raises(ValueError):  # a key the full response lacks; a completeness that is no boolean
            core.load_child(json.dumps({**shown, key: value}), str(tmp_path / "c.json"))
    with pytest.raises(ValueError, match="malformed"):
        core.load_child(json.dumps({**json.loads(text), "detail": None, "data": []}))
    payload = json.dumps({**json.loads((tmp_path / "c.json").read_text()), "complete": False}).encode()
    (tmp_path / "partial.json").write_bytes(payload)
    descriptor = {"path": str(tmp_path / "partial.json"), "bytes": len(payload)}
    descriptor["sha256"] = hashlib.sha256(payload).hexdigest()
    with pytest.raises(ValueError, match="not a complete"):
        core.load_child(json.dumps({**shown, "detail": {**shown["detail"], **descriptor}}))


PAYLOADS = VECTORS["payloads"]


def test_the_payload_registry_vector_is_valid():
    assert core.payload_problems(PAYLOADS["registry"]) == []
    assert core.payload_problems(PAYLOADS["registry"], leaves={"data plan", "version"}) == [
        "commands.tune: not a command of the tool"
    ]


@pytest.mark.parametrize("vector", [pytest.param(item, id=item["name"]) for item in PAYLOADS["registry_invalid"]])
def test_payload_registries_are_checked(vector):
    problems = core.payload_problems(vector["registry"])
    assert any(vector["problem"] in problem for problem in problems), problems


@pytest.mark.parametrize("vector", [pytest.param(item, id=item["name"]) for item in PAYLOADS["values"]])
def test_payload_values_are_checked(vector):
    value = float("nan") if vector.get("nan") else vector["value"]
    problems = core.payload_value_problems(
        vector["schema"], value, strict=vector["strict"], review_keys=PAYLOADS["registry"]["review_keys"]
    )
    if vector["problem"] is None:
        assert problems == []
    else:
        assert any(vector["problem"] in problem for problem in problems), problems


@pytest.mark.parametrize("vector", [pytest.param(item, id=item["name"]) for item in PAYLOADS["project"]])
def test_projection(vector):
    projected = core.project(PAYLOADS["registry"], vector["command"], vector["status"], vector["data"])
    assert (projected, list(projected)) == (vector["expect"], list(vector["expect"]))


@pytest.mark.parametrize("vector", [pytest.param(item, id=item["name"]) for item in PAYLOADS["lock"]])
def test_the_payload_lock(vector):
    problems = core.payload_lock_problems(vector["registry"], core.payload_lock_of(PAYLOADS["registry"]))
    if vector["problem"] is None:
        assert problems == []
    else:
        assert any(vector["problem"] in problem for problem in problems), problems
    assert core.payload_lock_problems(vector["registry"], {"commands": {}, "review_keys": {}}) == []


def test_the_reader_schema_is_open_json_schema():
    schema = core.payload_reader_schema(PAYLOADS["registry"])
    ok = schema["x-commands"]["data plan"]["ok"]
    assert ok["properties"]["stage"] == {"type": "string", "x-known": ["ready", "blocked"]}
    assert ok["properties"]["artifacts"] == {"$ref": "#/$defs/artifacts"}
    assert "additionalProperties" not in json.dumps(schema)
    assert schema["$defs"]["pages"]["items"]["properties"]["next_offset"]["type"] == ["integer", "null"]
    assert schema["$defs"]["review"]["items"]["properties"]["value"] == {}
    assert set(schema["$defs"]["review"]["x-review-keys"]) == {"test_policy", "budget_seconds"}
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.Draft202012Validator.check_schema(schema)


def test_a_selected_outcome_schema_validates_data_as_the_core_reads_it():
    jsonschema = pytest.importorskip("jsonschema")
    registry = PAYLOADS["registry"]
    schema = core.payload_outcome_schema(registry, "data plan", "ok")
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    column = {"column": "a", "position": 0, "role": "feature", "origin": "structural", "reason": "r", "evidence": "x"}
    good = {"stage": "later", "rows": 3, "columns": [column], "future": {"any": 1}}
    assert list(validator.iter_errors(good)) == []
    assert core.payload_value_problems(registry["commands"]["data plan"]["outcomes"]["ok"], good, strict=False) == []
    for bad in ({"rows": 3}, {"stage": "ready", "rows": -1}, {"stage": "ready", "columns": [{"column": "a"}]}):
        assert list(validator.iter_errors(bad)), bad
    assert core.payload_outcome_schema(registry, "data compose", "ok") is None
    assert core.payload_outcome_schema(registry, "tune", "ok")["required"] == ["version"]
    assert core.payload_reader_schema(registry)["$defs"]["artifacts"]["description"].startswith("sha256 and bytes")


@pytest.mark.parametrize(
    ("node", "value", "valid"),
    [
        ({"type": "string", "enum": ["a"], "nullable": True}, None, True),
        ({"type": "integer", "const": 1, "nullable": True}, None, True),
        ({"type": "integer", "const": 1, "nullable": True}, 2, False),
        ({"type": "string", "pattern": "[a-z]+"}, "abc1", False),
        ({"type": "string", "pattern": "[a-z]+"}, "abc", True),
        ({"type": "string", "pattern": "a"}, "a\n", False),
        ({"type": "string", "pattern": "a|b"}, "ab", False),
    ],
)
def test_the_reader_schema_agrees_with_the_core(node, value, valid):
    jsonschema = pytest.importorskip("jsonschema")
    reader = jsonschema.Draft202012Validator(core._reader_node(node))
    assert reader.is_valid(value) is valid
    assert (core.payload_value_problems(node, value, strict=False) == []) is valid


def test_the_payload_generation_marks_active_commands_only():
    registry = PAYLOADS["registry"]
    assert [core.payload_generation(registry, name) for name in ("data plan", "tune", "data compose")] == [1, 1, None]
    document = core.build("ai4ts-cli", "data plan", data={"stage": "ready"}, payloads=1)
    assert list(document)[:6] == ["schema", "tool", "command", "status", "complete", "payloads"]
    assert core.check(document) == []
    for marker in (0, True, "1", -1, 1.0):
        assert "payloads must be a positive integer" in core.check({**document, "payloads": marker})
    assert "payloads" not in core.build("ai4ts-cli", "data compose")


def test_the_payload_generation_travels_with_compact_responses(tmp_path):
    full = core.build("ai4ts-cli", "data plan", data={"stage": "ready", "rows": "x" * 9000}, payloads=1)
    path = str(tmp_path / "detail.json")
    text, _ = core.render(full, detail_output=path, keep=("stage",))
    shown = json.loads(text)
    assert (shown["complete"], shown["payloads"], shown["data"]) == (False, 1, {"stage": "ready"})
    assert core.load_child(text, path)["payloads"] == 1
    for edited in ({**shown, "payloads": 2}, {key: value for key, value in shown.items() if key != "payloads"}):
        with pytest.raises(ValueError, match="disagrees"):
            core.load_child(json.dumps(edited), path)


def test_the_internal_response_is_valid_by_construction():
    document = core.internal_response("pypots-cli", "train")
    assert core.check(document) == []
    assert (document["status"], core.exit_code(document["diagnostics"]), document["data"]) == ("error", 1, {})
    (only,) = document["diagnostics"]
    assert (only["category"], only["reason"]) == ("INTERNAL", "RESPONSE_CONSTRUCTION_FAILED")
    assert not {"fix", "fix_commands", "details", "cause"} & set(only)
    assert "payloads" not in document and document["questions"] == document["next_steps"] == []


def test_shared_fields_are_declarable():
    for name in core.SHARED:
        registry = {"origin": "t", "generation": 1, "commands": {"x": {"outcomes": {
            "ok": {"type": "object", "properties": {name: {"shared": name}}},
            "error": {"type": "object", "properties": {}},
        }}}}  # fmt: skip
        assert core.payload_problems(registry) == [], name


@pytest.mark.parametrize(
    "broken",
    [
        {"data": {"x": float("nan")}},
        {"data": {"x": object()}},
        {"diagnostics": ["not a diagnostic"]},
        {"diagnostics": [{"severity": "error", "category": "USAGE", "origin": "t", "message": "m"}], "data": None},
        {"questions": [{"question": "Which?"}]},
        {"next_steps": [{"argv": "not a list"}]},
        {"diagnostics": [{"severity": "error", "category": "INPUT", "origin": "t", "message": "m", "fix_commands": 3}]},
    ],
    ids=["nan", "object", "non-dict diagnostic", "no data", "malformed question", "malformed step", "malformed fix"],
)
def test_a_response_that_cannot_be_finished_is_the_fallback(broken):
    arguments = {"data": {}, "diagnostics": [], "questions": [], "next_steps": [], **broken}
    document = core.finish("pypots-cli", "train", PAYLOADS["registry"], **arguments)
    assert document == core.internal_response("pypots-cli", "train")


def test_a_finished_response_is_projected_and_marked():
    registry = PAYLOADS["registry"]
    document = core.finish("ai4ts-cli", "data plan", registry, data={"stage": "ready", "rows": 3, "status": "ready"})
    assert (document["payloads"], document["data"]) == (
        1,
        {"stage": "ready", "rows": 3, "unstable": {"status": "ready"}},
    )
    control = core.finish("ai4ts-cli", "data plan", registry, data={"notes": [{"text": "x"}]}, control=True)
    assert ("payloads" not in control, control["data"]) == (True, {"notes": [{"text": "x"}]})
    unencodable = core.finish("ai4ts-cli", "data plan", registry, data={"stage": "ready", "path": "x\udcff"})
    assert unencodable == core.internal_response("ai4ts-cli", "data plan")
    document = core.finish("ai4ts-cli", "data compose", registry, data={"status": "success"})
    assert ("payloads" not in document, document["data"]) == (True, {"status": "success"})
    assert core.finish("ai4ts-cli", None, registry, data={})["command"] == "ai4ts-cli"


@pytest.mark.parametrize(
    "argv,flag,why",
    [
        ([], True, None),
        ((item for item in ()), True, None),
        (bytearray(b"tool"), True, None),
        ("tool leaf", True, None),
        (["tool", None], True, None),
        (["tool", True], True, None),
        (["tool", ""], True, None),
        (["tool", "a\0b"], True, None),
        (["tool", "leaf"], 1, None),
        (["tool", "leaf"], None, None),
        (["tool", "leaf"], True, ""),
    ],
)
def test_step_refuses_what_it_cannot_publish(argv, flag, why):
    with pytest.raises((TypeError, ValueError)):
        core.step(argv, requires_approval=flag, why=why)


def test_step_defaults_to_approval_and_keeps_argument_boundaries():
    assert core.step(["tool", "leaf"])["requires_approval"] is True
    path = Path("a b/c.csv")
    built = core.step(["tool", "leaf", "--input", path, "--n", 3], requires_approval=False, why="Next.")
    assert built == {
        "command": f"tool leaf --input '{path}' --n 3",
        "argv": ["tool", "leaf", "--input", str(path), "--n", "3"],
        "requires_approval": False,
        "why": "Next.",
    }


@pytest.mark.parametrize(
    "text,quoted",
    [
        ("Run `pypots-cli backtest show --run r` next.", 1),
        ("```\n$ ai4ts-cli data inspect --result r\n```", 1),
        ("`python -m agentictsa.cli status`", 1),
        ("`agentictsa forecast status --name 'a b'` and `ai4ts-cli data plan`", 2),
        ("Use `pypots-cli` with `--json`.", 0),
        ("Read `data.stage` in `out/pypots-cli/x`.", 0),
        ("ai4ts-cli data inspect is not quoted here.", 0),
    ],
)
def test_note_command_guard(text, quoted):
    assert len(core.note_command_problems(text)) == quoted


def test_note_command_lint_reports_unquoted_commands_only():
    assert core.note_command_lint("Then ai4ts-cli data inspect, or `pypots-cli backtest show`.") == [
        "a note may name the command 'ai4ts-cli data'"
    ]
