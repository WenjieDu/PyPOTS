"""Machine-readable documentation for public PyPOTS models."""

import inspect
import json
import re
from pathlib import Path
from textwrap import dedent

from .cli.utils import get_model_class, list_available_models
from .model_profiles import get_model_profile
from .version import __version__

__all__ = ["describe_model", "list_model_docs", "load_references", "parse_model_docstring"]

_REFERENCES_PATH = Path(__file__).resolve().parents[1] / "docs" / "references.bib"
_CITATION = re.compile(r":cite(?::[\w-]+)?:`([^`]+)`")
_ROLE = re.compile(r":(?:[\w-]+:)+`(?:~(?:[\w.]+\.)?|!)?([^`]+?)(?: <[^`]+>)?`")
_SECTION = re.compile(r"^([A-Z][\w ]*)\n-{3,}$", re.MULTILINE)
_PARAMETER = re.compile(r"^([A-Za-z_]\w*(?:[ \t]*,[ \t]*[A-Za-z_]\w*)*)(?:[ \t]*:[ \t]*([^\n]*))?[ \t]*$", re.MULTILINE)
_BIB_ENTRY = re.compile(r"^[ \t]*@\w+\s*\{\s*([^,\s]+)\s*,", re.MULTILINE)
_BIB_FIELD = re.compile(r"^[ \t]*(\w+)[ \t]*=[ \t]*", re.MULTILINE)


def _plain_text(text):
    text = _CITATION.sub("", text)
    text = _ROLE.sub(r"\1", text)
    text = re.sub(r"``?([^`]+)``?", r"\1", text)
    paragraphs = [" ".join(paragraph.split()) for paragraph in re.split(r"\n[ \t]*\n", text)]
    return re.sub(r" +([,.;:!?])", r"\1", "\n\n".join(filter(None, paragraphs)))


def _summary(docstring):
    intro = _SECTION.split(docstring, maxsplit=1)[0].strip().split("\n\n", 1)[0]
    text = _plain_text(intro)
    first_end = re.search(r"[.!?](?=\s|$)", text)
    return text[: first_end.end()] if first_end else text


def parse_model_docstring(docstring: str | None) -> dict:
    """Extract the summary, parameter descriptions and ordered citation keys."""
    docstring = inspect.cleandoc(docstring or "")
    sections = _SECTION.split(docstring)
    parameters = {}
    for heading, body in zip(sections[1::2], sections[2::2]):
        if heading != "Parameters":
            continue
        fields = list(_PARAMETER.finditer(body))
        for i, field in enumerate(fields):
            end = fields[i + 1].start() if i + 1 < len(fields) else len(body)
            description = _plain_text(dedent(body[field.end() : end]).strip())
            if description:
                declared_type = re.split(r",\s*(?:optional\b|default\s*=)", field[2] or "", maxsplit=1)[0]
                entry = {"type": _plain_text(declared_type) or None, "description": description}
                parameters.update((name.strip(), entry) for name in field[1].split(","))
        break
    keys = (key.strip() for citation in _CITATION.findall(docstring) for key in citation.split(","))
    return {
        "summary": _summary(docstring),
        "parameters": parameters,
        "citation_keys": list(dict.fromkeys(filter(None, keys))),
    }


def _bib_text(value):
    value = value.strip().removesuffix(",").strip()
    if value.startswith('"') and value.endswith('"'):
        value = value[1:-1]
    return " ".join(re.sub(r"\\([{}$&%])|[{}]", lambda match: match[1] or "", value).split())


def load_references() -> dict:
    """Read the source checkout's bibliography, or return an empty mapping if absent."""
    try:
        bibliography = _REFERENCES_PATH.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}

    # shortcut: parse the project's field-per-line BibTeX, use a full parser if it adopts macros or concatenation
    entries = _BIB_ENTRY.split(bibliography)
    references = {}
    for key, body in zip(entries[1::2], entries[2::2]):
        fields = _BIB_FIELD.split(body.rpartition("}")[0])
        record = {name.lower(): _bib_text(value) for name, value in zip(fields[1::2], fields[2::2])}
        url, doi = record.get("url"), record.get("doi")
        references[key] = {
            "key": key,
            "title": record.get("title"),
            "authors": record["author"].split(" and ") if record.get("author") else [],
            "year": record.get("year"),
            "venue": record.get("journal") or record.get("booktitle"),
            "url": url or (f"https://doi.org/{doi}" if doi else None),
        }
    return references


def _parameter_default(value):
    if value is inspect.Parameter.empty:
        return None
    if isinstance(value, type):
        return value.__name__
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError):
        return str(value)


def _parameters(model_class, documentation):
    for param in inspect.signature(model_class).parameters.values():
        if param.name == "self" or param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        doc = documentation.get(param.name, {})
        annotation = param.annotation
        if annotation is param.empty:
            annotation = doc.get("type")
        elif not isinstance(annotation, str):
            annotation = inspect.formatannotation(annotation)
        yield {
            "name": param.name,
            "type": re.sub(r"\b(?:pypots\.(?:\w+\.)+|typing\.)", "", annotation) if annotation else None,
            "required": param.default is param.empty,
            "default": _parameter_default(param.default),
            "description": doc.get("description", ""),
            "documented": bool(doc),
        }


def _model_io(task, profile):
    # The public fit/predict contract of each task's base class.
    fit_keys = {"forecasting": ["X", "X_pred"], "classification": ["X", "y"]}.get(task, ["X"])
    fit = {"train_keys": fit_keys, "validation_keys": list(fit_keys)}
    outputs = ["classification", "classification_proba"] if task == "classification" else [task]
    predict = {"input_keys": ["X"], "output_keys": outputs}
    if task == "anomaly_detection":
        scores = ["anomaly_score", "anomaly_valid_mask", "reconstruction"]
        predict.update(
            optional_input_keys=["valid_mask"],
            output_keys_by_option={"return_scores=True": scores, "threshold supplied": [*scores, "threshold", task]},
        )
    overrides = profile.get("io", {}) if profile["evidence_state"] == "current" else {}
    fit.update(overrides.get("fit", {}))
    predict.update(overrides.get("predict", {}))
    return {"source": "profile" if overrides else "task_contract", "fit": fit, "predict": predict}


def describe_model(task: str, name: str) -> dict:
    """Describe a registered model without constructing it."""
    if name not in list_available_models(task)[task]:
        raise ValueError(f"Model '{name}' not found in task '{task}'. Run pypots-cli model list --task {task}.")
    model_class = get_model_class(task, name)
    doc = parse_model_docstring(model_class.__doc__)
    bibliography = load_references() if doc["citation_keys"] else {}
    profile = get_model_profile(task, name)
    result = {
        "model": name,
        "task": task,
        "class_path": f"{model_class.__module__}.{model_class.__qualname__}",
        "package_version": __version__,
        "summary": doc["summary"],
        "references": [bibliography.get(key, {"key": key, "resolved": False}) for key in doc["citation_keys"]],
        "parameters": list(_parameters(model_class, doc["parameters"])),
        "io": _model_io(task, profile),
    }
    if profile["status"] == "profiled":
        result["profile"] = {key: profile[key] for key in ("task", "model", "profile_sha256")}
    return result


def list_model_docs(task: str | None = None) -> list[dict]:
    """List registered models and their docstring summaries."""
    records = []
    for task_name, models in list_available_models(task).items():
        for name in models:
            profile = get_model_profile(task_name, name)
            record = {
                "task": task_name,
                "model": name,
                "summary": _summary(inspect.cleandoc(get_model_class(task_name, name).__doc__ or "")),
                "profile_status": profile["status"],
            }
            if profile["status"] == "profiled":
                record["claim_statuses"] = {key: claim["status"] for key, claim in profile["claims"].items()}
            records.append(record)
    return records
