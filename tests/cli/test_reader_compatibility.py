"""Consumer behavior vectors before a compatible public reader exists."""

import json

import pytest

from pypots.utils import tsa_cli_core as core


def test_forward_and_backward_data():
    prior = {
        "type": "object",
        "properties": {
            "stage": {"type": "string", "known": ["finished"]},
            "details": {
                "type": "object",
                "properties": {"mode": {"type": "string", "enum": ["first", "second"]}},
                "required": ["mode"],
            },
        },
        "required": ["stage", "details"],
    }
    current = {**prior, "properties": {**prior["properties"], "comment": {"type": "string"}}}
    old = {"stage": "finished", "details": {"mode": "first"}}
    assert not core.payload_value_problems(current, old, strict=False)
    new = {"stage": "pending_later", "details": {"mode": "second", "future": {"nested": 1}}, "comment": "ok"}
    assert not core.payload_value_problems(prior, new, strict=False)
    assert core.payload_value_problems(prior, new, strict=True)
    assert core.payload_value_problems(prior, {**new, "details": {"mode": "other"}}, strict=False)
    doc = core.load_child(core.encode(core.build("ai4ts-cli", "data plan", data=new, payloads=1)))
    assert doc["data"]["stage"] not in {"finished", "completed"}


@pytest.mark.parametrize(
    "answer",
    [
        None,
        {"form": "future", "field": "x"},
        core.answer("supply", ["ai4ts-cli", "data", "plan", "--json"], option="--value", value_type="future"),
    ],
)
def test_uncertain_answers_remain_questions(answer):
    question = core.question("ai4ts-cli", "VALUE_UNDECLARED", "Which value?", "A choice is needed.", answer=answer)
    doc = core.load_child(core.encode(core.build("ai4ts-cli", "data plan", questions=[question])))
    assert doc["status"] == "needs_input" and not doc["next_steps"]
    assert doc["questions"][0].get("answer") == answer
    assert doc["questions"][0]["question"] == "Which value?"
    assert "answer" not in core.stored(questions=doc["questions"])["questions"][0]


def test_unrecognized_cause_is_not_recovery_authority():
    class LaterError(ValueError):
        origin, category, reason = "ai4ts-cli", "STATE", "LATER_RUN_STATE"

    outer = core.from_error(LaterError("Later state."), "pypots-cli")
    doc = core.build("pypots-cli", "backtest status", diagnostics=[outer])
    seen = core.load_child(json.dumps(doc))
    error = core.primary_error(seen["diagnostics"])
    assert error["category"] == error["cause"]["category"] == "STATE"
    assert error["cause"]["reason"] == "LATER_RUN_STATE"
    assert not {"fix", "fix_commands", "reason"} & error.keys()
    assert not seen["next_steps"] and core.exit_code(seen["diagnostics"]) == 1
    with pytest.raises(ValueError, match="status"):
        core.load_child(json.dumps({**doc, "status": "future"}))
