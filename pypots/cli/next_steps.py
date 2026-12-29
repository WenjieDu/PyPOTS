"""Collect producer continuations and validate only registered local CLI metadata."""

import math
import re
from collections.abc import Sequence
from contextvars import ContextVar

import click

from ..utils import tsa_cli_core as core

_collector = ContextVar("pypots_next_step_collector", default=None)
_CODE_SPAN = re.compile(r"`([^`\n]+)`")
_FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
_COMMAND = re.compile(
    r"""^[ \t]*(?:[$>]\s+)?['"]?(?:[^\s'"]*/)?(?:"""
    r"""(?:agentictsa|ai4ts-cli|pypots-cli|pip|uv)['"]?\s+\S"""
    r"""|python[\w.]*['"]?\s+-m\s+(?:agentictsa|ai4ts|pypots)(?:[.\s]|$))"""
)


def offer_step(argv, *, why, requires_approval):
    """Give the outer machine response one candidate; human/API callers have no collector."""
    if (collect := _collector.get()) is not None:
        collect(click.get_current_context(silent=True), argv, why, requires_approval)


def step_vector(argv, why, requires_approval):
    # Validate before calling the shared helper, including on the pre-integration core that coerces values.
    if type(requires_approval) is not bool or not isinstance(why, str) or not why.strip() or "\0" in why:
        raise ValueError("A continuation needs an explicit boolean approval and a reason.")
    return core.step(_vector(argv), why=why, requires_approval=requires_approval)


def _vector(argv):
    if not isinstance(argv, Sequence) or isinstance(argv, (str, bytes)) or not argv:
        raise ValueError("A continuation needs an argv vector.")
    if any(not isinstance(arg, str) or not arg or "\0" in arg for arg in argv):
        raise ValueError("A continuation needs nonempty text arguments.")
    return list(argv)


def check_notes(data):
    """Notes carry facts, not commands; also check notes that projection would hide."""
    for view in (data, data.get("unstable")):
        if not isinstance(view, dict):
            continue
        # Block descriptions publish a separate scalar architecture note. The command guard
        # applies only to the structured display-note collection, not that documented scalar.
        rows = view.get("notes")
        if not isinstance(rows, list):
            continue
        for note in rows:
            text = note["text"]
            # The baseline core does not yet expose the integration guard. This check never creates an argv.
            shared = getattr(core, "note_command_problems", None)
            snippets = _CODE_SPAN.findall(text) + [
                line for block in _FENCE.findall(text) for line in block.splitlines()
            ]
            if (shared and shared(text)) or any(_COMMAND.match(snippet) for snippet in snippets):
                raise ValueError("A display note quotes a command.")


def _options(command):
    # Context construction and Option metadata are passive: never call make_context or a parser.
    return {
        name: param
        for param in command.params
        if isinstance(param, click.Option)
        for name in (*param.opts, *param.secondary_opts)
    }


def _value(value, kind):
    if isinstance(kind, click.Choice):
        key = value if kind.case_sensitive else value.casefold()
        choices = {str(item) if kind.case_sensitive else str(item).casefold() for item in kind.choices}
        if key not in choices:
            raise ValueError("A continuation uses an unknown choice.")
    elif isinstance(kind, (click.types.IntParamType, click.types.FloatParamType)):
        number = int(value) if isinstance(kind, click.types.IntParamType) else float(value)
        if isinstance(number, float) and not math.isfinite(number):
            raise ValueError("A continuation uses a non-finite number.")
        low, high = getattr(kind, "min", None), getattr(kind, "max", None)
        if low is not None and (number < low or number == low and getattr(kind, "min_open", False)):
            raise ValueError("A continuation uses a number below the lower bound.")
        if high is not None and (number > high or number == high and getattr(kind, "max_open", False)):
            raise ValueError("A continuation uses a number above the upper bound.")
    elif not isinstance(kind, (click.types.StringParamType, click.Path)):
        raise TypeError("The continuation validator has no passive rule for this parameter type.")


def _values(param, values):
    kind = param.type
    kinds = kind.types if isinstance(kind, click.Tuple) else [kind] * len(values)
    for value, element_type in zip(values, kinds, strict=True):
        _value(value, element_type)


def _operand_groups(params, operands):
    """Bind positional values using registered arity, including a variadic argument."""
    for index, param in enumerate(params):
        if param.nargs == -1:
            trailing = sum(item.nargs for item in params[index + 1 :])
            size = max(0, len(operands) - trailing)
        else:
            size = param.nargs
        values = operands[:size]
        operands = operands[size:]
        if (not values and param.required) or (values and param.nargs != -1 and len(values) != size):
            raise ValueError("A continuation is missing a required operand.")
        _values(param, values)
    if operands:
        raise ValueError("A continuation has unexpected operands.")


def _arguments(command, tokens):
    options, used, operands = _options(command), set(), []
    is_group = isinstance(command, click.Group)
    machine = False
    index = 0
    while index < len(tokens):
        word = tokens[index]
        index += 1
        if word == "--":
            if is_group:
                raise ValueError("A continuation cannot terminate options before selecting its leaf.")
            operands.extend(tokens[index:])
            index = len(tokens)
        elif word.startswith("-") and word != "-":
            name, equal, attached = word.partition("=")
            param = options.get(name)
            # Transport paths belong to the new caller. Help/version/control options never continue work.
            if param is None or param.is_eager or name == "--detail-output":
                raise ValueError("A continuation uses an unknown or control/transport option.")
            if param in used and not (param.multiple or param.count):
                raise ValueError("A continuation repeats a single-valued option.")
            used.add(param)
            machine |= name == "--json"
            if param.is_flag or param.count:
                if equal:
                    raise ValueError("A continuation supplies a value to a flag.")
                continue
            if equal and not attached:
                raise ValueError("A continuation option value cannot be empty.")
            if equal and param.nargs != 1:
                raise ValueError("A continuation gives a multi-value option its values as separate tokens.")
            values = [attached] if equal else []
            arity = param.nargs - len(values)
            following = tokens[index : index + arity]
            if len(following) != arity or any(item.startswith("-") and item != "-" for item in following):
                raise ValueError("A continuation option is missing a value; use --option=value for leading hyphens.")
            index += arity
            _values(param, [*values, *following])
        elif is_group:
            index -= 1
            break
        else:
            operands.append(word)
    if any(isinstance(p, click.Option) and p.required and p not in used for p in command.params):
        raise ValueError("A continuation is missing a required option.")
    _operand_groups([p for p in command.params if isinstance(p, click.Argument)], operands)
    return tokens[index:], machine


def validate_route(tree, argv, *, require_json):
    """Prove the argument vector names a local leaf with a passive match to its Click declaration."""
    tool, *tokens = _vector(argv)
    if tool != "pypots-cli":
        raise ValueError("A continuation must use the local console script.")
    command, seen_json, parent, name = tree, False, None, tree.name
    while True:
        tokens, machine = _arguments(command, tokens)
        seen_json |= machine
        if not isinstance(command, click.Group):
            break
        if not tokens:
            raise ValueError("A continuation must select a leaf, not a group.")
        # PyPOTS registers the top-level groups lazily. Resolve the requested registration only,
        # using plain Click contexts so the resolver cannot alter the producer's response identity.
        parent = click.Context(command, info_name=name, parent=parent)
        name, *tokens = tokens
        command = command.get_command(parent, name)
        if command is None:
            raise ValueError("A continuation names an unregistered leaf.")
    if require_json and not seen_json:
        raise ValueError("A continuation must request a machine response.")
