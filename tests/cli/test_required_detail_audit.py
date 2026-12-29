"""Pin the reviewed source and maximum size of every required diagnostic detail."""

import json
from pathlib import Path

from tests.cli.test_tsa_cli_reasons import REGISTRY, core


def test_required_detail_sources_fit_budget():
    audit = json.loads(Path(__file__).with_name("required_detail_audit.json").read_text(encoding="utf-8"))
    assert audit.keys() <= REGISTRY["reasons"].keys()
    for reason, entry in REGISTRY["reasons"].items():
        schema = entry.get("details", {})
        reviewed = audit.get(reason, {})
        required = set(schema.get("required", ()))
        assert required == {key for key, item in reviewed.items() if item["max_value_bytes"] is not None}, reason
        assert set(reviewed) <= schema.get("properties", {}).keys(), reason
        # Bounds include the serialized values; account for JSON object keys and separators too.
        total = 2
        for key in required:
            item = reviewed[key]
            assert item["source"]
            prop = schema["properties"][key]
            assert prop["type"] == item["schema_type"]
            kind = item["kind"]
            if kind == "number":
                assert prop["type"] in ("integer", "number")
            elif kind == "bounded_list":
                assert prop["type"] == "array" and prop["maxItems"] <= 20
            elif kind == "bounded_string":
                assert prop["type"] == "string"
                assert "maxLength" in prop
            else:
                assert kind == "tool_enum" and prop["type"] == "string"
                if values := prop.get("enum", prop.get("known")):
                    assert max(len(core.encode(value).encode("utf-8")) for value in values) <= item["max_value_bytes"]
            size = item["max_value_bytes"]
            assert type(size) is int and 0 < size <= core.MAX_DETAILS_BYTES
            total += len(core.encode(key).encode("utf-8")) + 2 + size
        assert total <= core.MAX_DETAILS_BYTES, (reason, total)
