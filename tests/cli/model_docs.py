"""Coverage of public model docstrings and the model docs parser."""

import inspect

from pypots.cli.utils import get_model_class, list_available_models


def test_public_model_docstrings():
    from pypots.model_docs import load_references, parse_model_docstring

    references = load_references()
    assert references, "This source test requires docs/references.bib"
    problems = []
    for task, models in list_available_models().items():
        assert models, f"No models imported for {task}"
        for name in models:
            model = get_model_class(task, name)
            doc = parse_model_docstring(model.__doc__)
            expected = {
                param.name
                for param in inspect.signature(model).parameters.values()
                if param.name != "self" and param.kind not in (param.VAR_POSITIONAL, param.VAR_KEYWORD)
            }
            missing = expected - doc["parameters"].keys()
            unknown = set(doc["citation_keys"]) - references.keys()
            if missing or unknown:
                problems.append(f"{task}.{name}: undocumented={sorted(missing)}, missing references={sorted(unknown)}")
    assert not problems, "\n" + "\n".join(problems)


def test_docstring_parses_grouped_parameters_and_multiline_descriptions():
    from pypots.model_docs import parse_model_docstring

    parsed = parse_model_docstring("""Use :class:`~torch.Tensor` values :cite:p:`first, second`.
    Another sentence.

    Parameters
    ----------
    low, high : int
        Use the :func:`bounds <package.bounds>` operation.

        Pass ``0`` for an open bound.

    Notes
    -----
    low : int
        This is outside the Parameters section :cite:`first`.
    """)

    assert parsed == {
        "summary": "Use Tensor values.",
        "parameters": {
            "low": {"type": "int", "description": "Use the bounds operation.\n\nPass 0 for an open bound."},
            "high": {"type": "int", "description": "Use the bounds operation.\n\nPass 0 for an open bound."},
        },
        "citation_keys": ["first", "second"],
        "capabilities": {},
    }


def test_model_doc_references_without_bibliography(monkeypatch, tmp_path):
    from pypots import model_docs

    monkeypatch.setattr(model_docs, "_REFERENCES_PATH", tmp_path / "references.bib")

    assert model_docs.describe_model("imputation", "SAITS")["references"] == [
        {"key": "du2023SAITS", "resolved": False},
    ]


def test_model_doc_uses_documented_type_when_signature_is_unannotated():
    from pypots.model_docs import describe_model

    params = {param["name"]: param for param in describe_model("anomaly_detection", "FEDformer")["parameters"]}
    assert params["modes"]["type"] == "int"
