"""Render one machine-readable response for a PyPOTS CLI invocation."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
import re
import sys
from contextlib import redirect_stdout
from contextvars import ContextVar
from dataclasses import dataclass, field

import click

TOOL = "pypots-cli"
CODE_PATTERN = re.compile(r"(?:AI4TS|PYPOTS|AGENTICTSA)_[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*")
_active = ContextVar("pypots_cli_response", default=None)


class CommandError(click.ClickException):
    """A failure that carries its diagnostic separately from Click rendering."""

    def __init__(self, message, *, code="PYPOTS_INPUT", target=None, fix=None):
        super().__init__(message)
        self.code = code
        self.target = target
        self.fix = fix


@dataclass
class Response:
    command: str = TOOL
    status: str = "ok"
    data: dict = field(default_factory=dict)
    diagnostics: list = field(default_factory=list)
    next_steps: list = field(default_factory=list)

    def render(self):
        return json.dumps(
            {"schema": "tsa-cli/1", "tool": TOOL, **vars(self)},
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
        )


def machine_requested():
    return _active.get() is not None


def _owned_code(error):
    code = getattr(error, "code", None)
    return code if isinstance(code, str) and CODE_PATTERN.fullmatch(code) else None


def _diagnostic(error, command):
    if isinstance(error, click.UsageError):
        code = "PYPOTS_USAGE"
    else:
        code = _owned_code(error)
        if not code:
            if isinstance(error, FileExistsError):
                code = "PYPOTS_STATE"
            elif isinstance(error, (ValueError, OSError, click.ClickException)):
                code = "PYPOTS_INPUT"
            else:
                code = "PYPOTS_INTERNAL"
    message = error.format_message() if isinstance(error, click.ClickException) else str(error)
    diagnostic = {"severity": "error", "code": code, "message": message or type(error).__name__}
    target = getattr(error, "target", None)
    if isinstance(error, click.BadParameter):
        target = error.param_hint or (error.param.get_error_hint(error.ctx) if error.param else None)
        if isinstance(target, (tuple, list)):
            target = ", ".join(target)
        if target:
            target = target.strip("'")
    if target:
        diagnostic["target"] = target
    diagnostic["fix"] = getattr(error, "fix", None) or f"Run {TOOL} {command} --help and check the provided inputs."
    if _owned_code(error.__cause__):
        diagnostic["cause"] = _diagnostic(error.__cause__, command)
    return diagnostic


def publish(data):
    """Collect the command payload for the root renderer."""
    response = _active.get()
    if response is None:
        return False
    response.data = dict(data)
    if response.data.get("status") == "not_tested":
        response.status = "needs_input"
    if hints := response.data.pop("next_steps", None):
        response.data["guidance"] = hints
        for key, why in (
            ("command", "Inspect the saved result or continue the backtest."),
            ("add_candidates", "Add candidates to the previous selection."),
        ):
            if (command := hints.get(key)) and command.startswith(f"{TOOL} "):
                response.next_steps.append({"command": command, "why": why})
        for candidate in hints.get("inconclusive_candidates", ()):
            if candidate.get("command", "").startswith(f"{TOOL} "):
                response.next_steps.append(
                    {"command": candidate["command"], "why": candidate.get("message") or "Retry this candidate."}
                )
    return True


class ContractContext(click.Context):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (response := _active.get()) is not None:
            response.command = self.command_path.removeprefix(self.find_root().command_path).strip() or TOOL


def add_json_options(command):
    command.context_class = ContractContext
    if not any("--json" in getattr(param, "opts", ()) for param in command.params):
        command.params.append(
            click.Option(["--json"], is_flag=True, expose_value=False, help="Emit one JSON response.")
        )
    if isinstance(command, click.Group):
        for child in command.commands.values():
            add_json_options(child)
    return command


class ContractGroup(click.Group):
    context_class = ContractContext

    def main(self, args=None, prog_name=None, complete_var=None, standalone_mode=True, **extra):
        args = list(sys.argv[1:] if args is None else args)
        options = args[: args.index("--")] if "--" in args else args
        if "--json" not in options:
            return super().main(args, prog_name, complete_var, standalone_mode, **extra)

        response = Response()
        token = _active.set(response)
        exit_code = 0
        try:
            with redirect_stdout(sys.stderr):
                try:
                    result = super().main(args, prog_name, complete_var, False, **extra)
                    if type(result) is int and result:
                        raise CommandError("The command did not complete.", code="PYPOTS_STATE")
                    if isinstance(result, dict) and not response.data:
                        publish(result)
                    payload = response.render()
                except (Exception, SystemExit) as error:  # noqa: BLE001 - render the single failure document
                    response.status = "error"
                    response.diagnostics.append(_diagnostic(error, response.command))
                    exit_code = 2 if isinstance(error, click.UsageError) else 1
                    try:
                        payload = response.render()
                    except (TypeError, ValueError):
                        response.data.clear()
                        payload = response.render()
        finally:
            _active.reset(token)
        click.echo(payload)
        if standalone_mode:
            raise SystemExit(exit_code)
        return exit_code
