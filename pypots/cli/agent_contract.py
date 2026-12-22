"""Render one machine-readable response for a PyPOTS CLI invocation."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import sys
from contextlib import redirect_stdout, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path

import click

from ..utils import tsa_cli_core as core
from . import next_steps

TOOL = "pypots-cli"
PAYLOADS = Path(core.__file__).with_name("payloads.json")
_active = ContextVar("pypots_cli_response", default=None)


class CommandError(click.ClickException):
    """A failure that states its contract fields separately from Click rendering."""

    def __init__(
        self,
        message,
        *,
        category="INPUT",
        reason=None,
        target=None,
        protects=None,
        fix=None,
        requires_approval=None,
        fix_commands=None,
        details=None,
    ):
        super().__init__(message)
        self.category = category
        self.reason = reason
        self.target = target
        self.protects = protects
        self.fix = fix
        self.requires_approval = requires_approval
        self.fix_commands = fix_commands
        self.details = details
        self.exit_code = 2 if category == "USAGE" else 1


def record_error(error, *, target, fix, requires_approval=False):
    """A failure to read records the tools wrote: STATE, or ENVIRONMENT when a file cannot be opened."""
    if getattr(error, "reason", None) or isinstance(getattr(error, "diagnostic", None), dict):
        return click.ClickException(str(error))
    category = getattr(error, "category", None)
    if category not in core.CATEGORIES:
        unreadable = isinstance(error, OSError) and not isinstance(error, FileNotFoundError)
        category = "ENVIRONMENT" if unreadable else "STATE"
    return CommandError(str(error), category=category, target=target, fix=fix, requires_approval=requires_approval)


def verifier_error(error):
    """Decision 13: only the actual typed first failure; no generic recovery guess."""
    if core.carries_contract(error):
        detail = core.from_error(error, TOOL)
        if "cause" in detail:
            detail["message"] = detail["cause"]["message"]
        failure = click.ClickException(str(error))
        failure.diagnostic = detail
        return failure
    return CommandError(str(error) or type(error).__name__, category="INTERNAL")


def verification_failure(fn):
    """Preserve the non-checker refusal across task-specific CLI adapters."""

    @wraps(fn)
    def invoke(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (ValueError, OSError, KeyError, TypeError, RuntimeError, ImportError) as error:
            raise verifier_error(error) from error

    return invoke


@dataclass
class Response:
    command: str = TOOL
    data: dict = field(default_factory=dict)
    diagnostics: list = field(default_factory=list)
    questions: list = field(default_factory=list)
    next_steps: list = field(default_factory=list)
    leaf_context: click.Context | None = None
    detail_output: str = None
    backtest: object = None
    data_files: list = field(default_factory=list)
    writes: list = field(default_factory=list)
    validation_files: list = field(default_factory=list)
    ran: bool = False  # a leaf command's callback was invoked
    broken: bool = False  # collecting the response failed

    def offer(self, argv, *, why, requires_approval):
        """Record a typed candidate from this response's verified producer."""
        self.next_steps.append((argv, why, requires_approval))

    def collect_step(self, ctx, argv, why, requires_approval):
        if ctx is not None and ctx is self.leaf_context:
            self.offer(argv, why=why, requires_approval=requires_approval)


def machine_requested():
    return _active.get() is not None


def diagnostic(error):
    """Convert an exception at the CLI boundary, keeping Click's message and option name."""
    if isinstance(getattr(error, "diagnostic", None), dict):
        return error.diagnostic
    if type(error) is click.ClickException and core.carries_contract(error.__cause__):
        # A command re-raised a stated refusal as Click text: report the refusal, a wrapper if another tool's.
        return core.from_error(error.__cause__, TOOL)
    category, target, message = None, None, None
    if isinstance(error, click.ClickException):
        message = error.format_message()
        if getattr(error, "category", None) not in core.CATEGORIES:
            if isinstance(error, click.UsageError):
                category = "USAGE"
            elif not isinstance(error, CommandError):
                category = "INPUT"
    if isinstance(error, click.BadParameter):
        target = error.param_hint or (error.param.get_error_hint(error.ctx) if error.param else None)
        if isinstance(target, (tuple, list)):
            target = ", ".join(target)
        target = target.strip("'") if target else None
    entry = core.from_error(error, TOOL, message=message, target=target, category=category)
    if (
        isinstance(error, click.UsageError)
        and entry["category"] == "USAGE"
        and not entry.get("reason")
        and not entry.get("fix")
    ):
        ctx = error.ctx or click.get_current_context(silent=True)
        path = ctx.command_path.removeprefix(ctx.find_root().command_path) if ctx else ""
        fix = (
            f"Correct what the message names and rerun; {TOOL}{path} --help lists the commands and options. "
            "Ask the user before changing a value they chose."
        )
        entry.update(fix=fix if len(fix.encode()) <= 256 else fix.replace(TOOL + path, TOOL), requires_approval=False)
    return entry


def report(diagnostics):
    """Add diagnostics that a checker command found, such as artifact checks."""
    if (response := _active.get()) is not None:
        response.diagnostics.extend(diagnostics)


def publish(data):
    """Collect the command payload for the root renderer."""
    response = _active.get()
    if response is None:
        return False
    response.data = dict(data)
    # Saved/API and human hints are data, never execution input for the response renderer.
    response.data.pop("next_steps", None)
    response.data.pop("next_step", None)
    # Backtest supplies its stage only after validating the current receipt.
    if response.backtest is None and isinstance(data.get("status"), str):
        response.data.setdefault("stage", data["status"])
    return True


def _detail_option(ctx, param, value):
    if value and (response := _active.get()) is not None:
        response.detail_output = value


class ContractContext(click.Context):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # The parsed command is the response's identity: contexts a leaf creates (invoke, forward) never change it.
        if (response := _active.get()) is not None and not response.ran:
            response.command = self.command_path.removeprefix(self.find_root().command_path).strip() or TOOL

    def invoke(self, callback, *args, **kwargs):
        response = _active.get()
        leaf = callback is getattr(self.command, "callback", None) and not isinstance(self.command, click.Group)
        if response is not None and leaf and not response.ran:
            response.leaf_context = self
            response.ran = True  # the parsed command reached its leaf: not a control response
        if response is not None and response.detail_output and callback is getattr(self.command, "callback", None):
            outputs = [str(value) for name, value in self.params.items() if "output" in name and value]
            if problem := core.detail_path_problem(response.detail_output, outputs):
                category, reason, message = problem
                raise core.registered_error(
                    CommandError(message, category=category, target="--detail-output"),
                    {"origin": TOOL, "reasons": {}},
                    reason,
                    variant="fresh",
                )
        if response is not None and leaf and response.command.startswith("backtest ") and response.backtest is None:
            from .backtest.payloads import Backtest

            response.backtest = Backtest(response.command, self.params, self.meta.get("backtest_command"))
        return super().invoke(callback, *args, **kwargs)


def add_json_options(command):
    """Make the contract, with --json and --detail-output, available throughout this Click tree."""
    command.context_class = ContractContext
    names = {opt for param in command.params for opt in getattr(param, "opts", ())}
    if "--json" not in names:
        command.params.append(
            click.Option(["--json"], is_flag=True, expose_value=False, help="Emit one JSON response.")
        )
    if "--detail-output" not in names:
        command.params.append(
            click.Option(
                ["--detail-output"],
                type=click.Path(dir_okay=False),
                expose_value=False,
                callback=_detail_option,
                help="Also write the full JSON response to this new file.",
            )
        )
    if isinstance(command, click.Group):
        for child in command.commands.values():
            add_json_options(child)
    return command


def _detail_requested(options):
    for index, arg in enumerate(options):
        if arg == "--detail-output" and index + 1 < len(options):
            return options[index + 1]
        if arg.startswith("--detail-output="):
            return arg.split("=", 1)[1]
    return None


def _settle(response, tree):
    """Publish the outer refusal's typed recovery or a single continuation on ok."""
    primary = core.primary_error(response.diagnostics)
    for diagnostic in response.diagnostics:
        if "fix_commands" not in diagnostic:
            continue
        if diagnostic is not primary or diagnostic["origin"] != TOOL:
            diagnostic.pop("fix_commands")
            continue
        for fix in diagnostic["fix_commands"]:
            if type(fix.get("requires_approval")) is not bool:
                raise ValueError("A recovery requires explicit approval semantics.")
            next_steps.validate_route(tree, fix["argv"], require_json=True)
    if primary or response.questions or _control(response):
        return []
    if len(response.next_steps) > 1:
        raise ValueError("A producer offered multiple continuations.")
    steps = []
    for argv, why, approval in response.next_steps:
        step = next_steps.step_vector(argv, why, approval)
        next_steps.validate_route(tree, step["argv"], require_json=True)
        steps.append(step)
    return steps


def _finish(response, tree=None):
    """Settle the response and finish it in the core (round 8 §2): any failure after collection is the fallback."""
    try:
        if response.broken:
            raise RuntimeError("the response could not be collected")
        next_steps.check_notes(response.data)
        if response.backtest is not None and not _control(response):
            response.data = response.backtest.present(response)
        if response.data_files and not _control(response):
            from .data_payloads import artifacts

            artifacts(response)
        if response.writes:
            from .model_payloads import config_artifacts

            config_artifacts(response)
        steps = _settle(response, tree)
        next_steps.check_notes(response.data)
        document = core.finish(
            TOOL,
            response.command,
            core.load_registry(PAYLOADS),
            data=response.data,
            diagnostics=response.diagnostics,
            questions=response.questions,
            next_steps=steps,
            control=_control(response),
        )
    except Exception:  # noqa: BLE001 - one valid document whatever the failure
        document = core.internal_response(TOOL, response.command or TOOL)
    if document["diagnostics"][:1] and document["diagnostics"][0].get("reason") == "RESPONSE_CONSTRUCTION_FAILED":
        _explain(response)
    return document


def _control(response):
    """Help, a root or group without a leaf, or a usage error (round 8 §2): never projected and never marked."""
    usage = any(isinstance(item, dict) and item.get("category") == "USAGE" for item in response.diagnostics)
    return not response.ran or usage


def _explain(response):
    """The original reasons on stderr, for a person: best effort, never part of the contract, never fatal."""
    with suppress(Exception):
        for item in response.diagnostics:
            reason = item.get("reason") if isinstance(item, dict) else None
            if isinstance(reason, str) and len(reason) <= 64 and core.REASON.fullmatch(reason):
                print(f"{TOOL}: {reason}", file=sys.stderr)


class ContractGroup(click.Group):
    context_class = ContractContext

    def main(self, args=None, prog_name=None, complete_var=None, standalone_mode=True, **extra):
        args = list(sys.argv[1:] if args is None else args)
        options = args[: args.index("--")] if "--" in args else args
        detail_output = _detail_requested(options)
        if "--json" not in options and detail_output is None:
            return super().main(args, prog_name, complete_var, standalone_mode, **extra)

        response = Response(detail_output=detail_output)
        token = _active.set(response)
        step_token = next_steps._collector.set(response.collect_step)
        try:
            try:
                with redirect_stdout(sys.stderr):
                    try:
                        result = super().main(args, prog_name, complete_var, False, **extra)
                        if type(result) is int and result:
                            raise CommandError("The command did not complete.", category="INTERNAL")
                        if isinstance(result, dict) and not response.data:
                            publish(result)
                    except (Exception, SystemExit) as error:  # noqa: BLE001 - render the single failure document
                        response.diagnostics.append(diagnostic(error))
            except Exception:  # noqa: BLE001 - a failure while collecting is a construction failure (round 8 §2)
                response.broken = True
            document = _finish(response, self)
            keep = ("stage",) if "payloads" in document else ("stage", "status")
            payload, exit_code = core.render(
                document, detail_output=response.detail_output, keep=keep, prefix=f"{TOOL}-"
            )
        finally:
            next_steps._collector.reset(step_token)
            _active.reset(token)
        # UTF-8 bytes whatever the console encoding, so the byte bound and the digest hold.
        click.echo(payload.encode("utf-8"))
        if standalone_mode:
            raise SystemExit(exit_code)
        return exit_code
