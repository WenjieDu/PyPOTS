"""Check the published open reader catalogue, not just the envelope or its annotations."""

import importlib.util
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

HERE = Path(__file__).resolve().parent
ROOT = next(path for path in HERE.parents if (path / "pyproject.toml").is_file())
CATALOGUE = ROOT / "docs" / "tsa-cli-1.payloads.schema.json"


def test_the_reader_catalogue_is_published():
    assert CATALOGUE.is_file(), "Missing payload reader catalogue"
    assert f"]({CATALOGUE.name})" in (ROOT / "docs" / "agent-contract.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def writer():
    spec = importlib.util.spec_from_file_location("reader_writer", ROOT / "scripts" / "generate_payload_schema.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def catalogue(writer):
    writer.check(CATALOGUE)
    schema = json.loads(CATALOGUE.read_bytes())
    assert schema["x-origin"] == writer.REGISTRY["origin"]
    assert schema["x-generation"] == writer.REGISTRY["generation"]
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert set(schema["x-commands"]) == set(writer.REGISTRY["commands"])
    Draft202012Validator.check_schema(schema)
    return schema


@pytest.mark.parametrize("drift", ["missing", "deleted", "extra", "stale", "crlf"])
def test_the_byte_check_rejects_drift_without_rewriting(writer, tmp_path, drift):
    path = tmp_path / CATALOGUE.name
    contents = CATALOGUE.read_bytes()
    catalogue = json.loads(contents)
    commands = catalogue["x-commands"]
    if drift == "deleted":
        commands.pop(next(iter(commands)))
    elif drift == "extra":
        commands["unknown leaf"] = commands[next(iter(commands))]
    elif drift == "stale":
        catalogue["x-generation"] += 1
    if drift != "missing":
        data = (json.dumps(catalogue, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
        if drift == "crlf":
            assert data == contents
            data = data.replace(b"\n", b"\r\n")
        path.write_bytes(data)
    with pytest.raises(ValueError, match="Missing or stale"):
        writer.check(path)
    if drift == "missing":
        assert not path.exists()
    else:
        assert path.read_bytes() == data


def standalone(catalogue, node):
    return {"$schema": catalogue["$schema"], "$defs": catalogue["$defs"], **node}


def select(catalogue, command, status):
    commands = catalogue["x-commands"]
    entry = commands[command]
    if "x-alias-of" in entry:
        entry = commands[entry["x-alias-of"]]
    return standalone(catalogue, entry[status])


def check_refs(node, definitions):
    if isinstance(node, dict):
        if "$ref" in node:
            assert node["$ref"] in {f"#/$defs/{key}" for key in definitions}
        for value in node.values():
            check_refs(value, definitions)
    elif isinstance(node, list):
        for value in node:
            check_refs(value, definitions)


def test_every_outcome_selects_the_standalone_reader(writer, catalogue):
    registry = writer.REGISTRY
    definitions = catalogue["$defs"]
    check_refs(catalogue, definitions)
    assert set(definitions) == set(writer.core.SHARED)
    for key, rule in writer.core.SHARED_RULES_TEXT.items():
        assert definitions[key]["description"] == rule
    for command, declaration in registry["commands"].items():
        entry = declaration
        if "alias_of" in declaration:
            assert catalogue["x-commands"][command] == {"x-alias-of": declaration["alias_of"]}
            entry = registry["commands"][declaration["alias_of"]]
        else:
            assert set(catalogue["x-commands"][command]) == set(entry["outcomes"])
        for status in entry["outcomes"]:
            schema = select(catalogue, command, status)
            assert schema == writer.core.payload_outcome_schema(registry, command, status)
            Draft202012Validator.check_schema(schema)
            if status == "error":
                # Recovery facts are optional; a future reader can see new fields.
                Draft202012Validator(schema).validate({"future_field": {"nested": 1}})


def test_review_key_schemas_are_addressable(writer, catalogue):
    declarations = writer.REGISTRY.get("review_keys", {})
    review = catalogue["$defs"]["review"]
    assert set(review["x-review-keys"]) == set(declarations)
    for key, node in review["x-review-keys"].items():
        assert node == writer.core._reader_node(declarations[key])
        Draft202012Validator.check_schema(standalone(catalogue, node))


def test_the_compact_projection_does_not_require_full_fields(writer, catalogue):
    commands = writer.REGISTRY["commands"]
    for command, declaration in commands.items():
        entry = commands[declaration.get("alias_of", command)]
        for status, outcome in entry["outcomes"].items():
            full = select(catalogue, command, status)
            stage = full["properties"].get("stage")
            assert bool(stage) == ("stage" in outcome["properties"])
            properties = {}
            if stage:
                assert "object" in entry
                properties["stage"] = stage
            # Reader objects stay open; the producer's keep list, not JSON Schema, limits what survives.
            reader = Draft202012Validator(standalone(catalogue, {"type": "object", "properties": properties}))
            reader.validate({})
            data = {"other": 1}
            if stage:
                data["stage"] = stage["x-known"][0]
                assert not reader.is_valid({"stage": 0})
            document = writer.core.build(catalogue["x-origin"], command, data=data, payloads=catalogue["x-generation"])
            document["status"] = status
            shown = writer.core.compact(document, {}, keep=("stage",))
            assert shown["data"] == ({"stage": data["stage"]} if stage else {})
            reader.validate(shown["data"])
            assert writer.core.compact(document, {}, bound=1, keep=("stage",))["data"] == {}


def test_the_reader_preserves_units_open_values_and_whole_strings(writer):
    # Open and closed choices are distinct. Exercise an alias even for tools without one yet.
    properties = {
        "elapsed": {"type": "number", "unit": "seconds"},
        "state": {"type": "string", "known": ["current"]},
        "mode": {"type": "string", "enum": ["known"], "nullable": True},
        "count": {"type": "integer", "const": 1, "nullable": True},
        "key": {"type": "string", "pattern": "a|b"},
    }
    declaration = {"type": "object", "properties": properties}
    entry = {"outcomes": {"ok": declaration, "error": {"type": "object", "properties": {}}}}
    registry = {"origin": "t", "generation": 1, "commands": {"original": entry, "alias": {"alias_of": "original"}}}
    assert writer.core.payload_problems(registry) == []
    schema = select(writer.core.payload_reader_schema(registry), "alias", "ok")
    assert schema["properties"]["elapsed"]["x-unit"] == "seconds"
    assert schema["properties"]["state"]["x-known"] == ["current"]
    reader = Draft202012Validator(schema)
    for data, valid in [
        ({"mode": None, "count": None, "key": "b", "state": "future", "later": 42}, True),
        ({"mode": "known", "count": 1}, True),
        ({"mode": "future"}, False),
        ({"count": 2}, False),
        ({"key": "a\n"}, False),
        ({"key": "ab"}, False),
    ]:
        assert reader.is_valid(data) is valid
        assert (writer.core.payload_value_problems(declaration, data, strict=False) == []) is valid


def test_saved_examples_match_both_readers(writer, catalogue):
    for name in ["data-members", "anomaly-verify-error"]:
        doc = json.loads((HERE / "golden" / f"{name}.json").read_bytes())
        assert doc["complete"] is True and doc["payloads"] == catalogue["x-generation"]
        schema = select(catalogue, doc["command"], doc["status"])
        data = doc["data"]
        Draft202012Validator(schema).validate(data)
        entry = writer.REGISTRY["commands"][doc["command"]]
        problems = writer.core.payload_value_problems(
            entry["outcomes"][doc["status"]], data, strict=False, review_keys=writer.REGISTRY.get("review_keys")
        )
        assert not problems, problems
