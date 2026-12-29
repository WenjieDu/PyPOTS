# Time-series CLI contract

Pass `--json` to `ai4ts-cli`, `pypots-cli` or `agentictsa` for one JSON document on stdout. Progress, notices and other
console output go to stderr. The response follows [the tsa-cli/1 JSON Schema](tsa-cli-1.schema.json). This page is
identical in the three projects.

```json
{
  "schema": "tsa-cli/1",
  "tool": "agentictsa",
  "command": "forecast prepare",
  "status": "needs_input",
  "complete": true,
  "data": {"stage": "prepared"},
  "diagnostics": [],
  "questions": [
    {
      "id": "q1",
      "origin": "agentictsa",
      "reason": "PLAN_CONFIRMATION_REQUIRED",
      "question": "Confirm the plan of demand-study as reviewed?",
      "why": "Only a confirmed plan runs.",
      "answer": {"form": "supply", "option": "--by", "value_type": "string",
                 "command": "agentictsa confirm demand-study --expect-sha256 9f2c… --json",
                 "argv": ["agentictsa", "confirm", "demand-study", "--expect-sha256", "9f2c…", "--json"]}
    }
  ],
  "next_steps": []
}
```

## Status and exit code

| Status | When | Exit |
| --- | --- | --- |
| `error` | Any diagnostic has severity `error` | 2 if any error has category `USAGE`, else 1 |
| `needs_input` | No error, and `questions` is not empty | 0 |
| `ok` | Neither | 0 |

- Read `status`, not the exit code: exit 0 also covers `needs_input`. Do not chain commands with `&&`.
- Only top-level diagnostics set the status and the exit code; causes never do.
- Diagnostics are ordered errors, warnings, then information. The first error is the primary error.
- In JSON mode, a missing or unparsable stdout document means a crash, a signal or a timeout. Its outcome is unknown:
  inspect receipts before any retry.

## Diagnostics

| Field | Meaning |
| --- | --- |
| `severity` | `error`, `warning` or `info` |
| `origin` | The tool that detected the condition |
| `category` | What is wrong (below) |
| `reason` | `<OBJECT>_<CONDITION>` in upper snake case; with `origin`, the identity of the condition. Optional. |
| `message` | The condition, for display |
| `target` | The column, option, file or field at fault, for display |
| `protects` | The invariant the check protects, for display |
| `fix` | The recovery, for display |
| `requires_approval` | Present with `fix` or `fix_commands`; whether the recovery needs the user's decision |
| `fix_commands` | One recovery path: steps `{command, argv, requires_approval}`, in order |
| `details` | Typed facts of the reason: columns, values, limits, candidates, paths |
| `cause` | The diagnostic that caused this one, often from another tool; at most 4 levels |

| Category | What is wrong | Exit |
| --- | --- | --- |
| `USAGE` | The invocation itself: unknown option, malformed value, invalid combination, missing named path | 2 |
| `INPUT` | The content of data or documents the user provides | 1 |
| `STATE` | Recorded state, evidence or lifecycle forbids the action | 1 |
| `ENVIRONMENT` | Installation, configuration, credentials, file permissions or external services | 1 |
| `INTERNAL` | A defect in the tool, or a failure whose cause is unknown. Never carries a fix. | 1 |

- Branch on `origin`, `category`, `reason`, `requires_approval` and typed `details`, never on display text.
- No detail value is ever cut. An optional value echoing user input may be absent if it exceeds its bound;
  consumers must not assume it is present. Lists contain at most 20 items, with `<key>_total` reporting the full count.
- A diagnostic without a reason is handled by its category. A missing named input caught by option parsing is
  `USAGE`; an existing file with invalid content is `INPUT`, a proven changed tool-written record is `STATE`, and
  actual read/access failure is `ENVIRONMENT`. Do not infer recorded ownership merely from a path or a metadata key.
- Verification commands and other commands that fail before completion report the actual producer's diagnostic.
  Do not infer a reason or recovery from saved error prose. Unknown failures are `INTERNAL`.
- A diagnostic without a reason whose `cause` comes from another tool is a wrapper: the outer tool relays the cause and
  takes its category, except that a child's `USAGE` becomes the outer tool's `INTERNAL` error
  `CHILD_INVOCATION_INVALID`. The wrapper may give its own fix. It requires approval if any cause requires
  approval or omits its approval setting.

## Acting on a fix

- **Approval.** `requires_approval: true` means a decision beyond the task you were given: amending a plan or
  declaration, reading or rescoring test data, starting a new analysis, changing a method or split, installing
  software, contacting a remote or paid service, spending beyond the agreed budget, or restoring, overwriting or
  deleting outputs or evidence. Ask the user first.
- `false` covers inspection, validation, regenerating an unconfirmed draft, and rerunning a local deterministic step
  into a new output. It never grants authority beyond your task. A missing or invalid flag counts as `true`.
- Act only on the fix of the outermost diagnostic. Causes explain; their commands are never run through the outer tool.
  When the outermost diagnostic has no fix, tell the user the cause and what it suggests, then stop.
- Only structured `fix_commands[].argv` authorizes execution of a recovery command. Display prose, including command-like notes, is not executable guidance.
- Run `fix_commands` one at a time. Continue only after a complete `ok` response whose preconditions still hold. On
  `needs_input`, answer first; on an error, stop. A newer response's own continuation replaces the rest of the list.
- When the user must choose between recoveries, the diagnostic has no `fix_commands`; `fix` names the options.
- After an `INTERNAL` error from a command with side effects, inspect receipts before any retry.

## Questions

`needs_input` means the operation waits for a decision of the user that can change the analysis.

- Each question has `id`, `origin`, `reason`, `question`, `why` (what the answer changes) and optional `target`,
  `details`, `choices` and `answer`. Ids correlate within one response only.
- **choose**: the user picks a choice. A choice's `args` are appended to `answer.argv`; a choice's own `argv` is a
  different command to run; a choice's `edit` is a declaration to write in a file, followed by its `then` or by
  `answer.argv`; a choice's `supply` asks the user for a value; a choice with no action means the user acts outside
  the tools, and you run nothing.
- **supply**: append `[answer.option, value]` to `answer.argv`. `value_type` is `string`, `integer`, `number`,
  `path`, `timezone` or a newer type.
- **edit**: write the declaration that `answer.edit` describes (`file`, `locus`, `expected`), as the user directs, then
  run `answer.then` or `answer.argv`.
- When `answer` is absent, or its form or value type is unknown, put the question to the user and run nothing.
- Apply one answer per run, then read the new response. Ask a confirmation only when no other question is open.
- An `error` response keeps its open questions for display. Resolve the errors, run again, and answer the new
  response's questions.
- Confirming a plan accepts every item of `data.review`. `agentictsa confirm` requires `--expect-sha256`, the digest of
  the plan the user reviewed, and refuses if the plan changed.

## Size and detail files

- Stdout is bounded (8,192 bytes by default). A larger response is written in full to a private file, and stdout holds
  a compact response with `complete: false` and `detail`: `{path, sha256, bytes, diagnostics, questions,
  next_steps}`, the last three being the full list lengths.
- A compact response keeps the full status and whole list items only, in order, as long as they fit.
- **A compact response never authorizes an action.** Before answering a question, editing or running a command from
  it, read the detail file and check its size and SHA-256. If you cannot read it, run nothing and tell the user.
- Every command accepts `--detail-output FILE`, which also writes the full response to that new file. A tool that runs
  another tool's CLI passes it and checks the file against stdout.
- Detail files are transient. They are not evidence.

## Payload and saved files

- An active command marks its full and compact responses with the same positive integer `payloads`, the
  generation of its declared payload. Help, usage controls and the internal fallback carry no marker. Compact
  `data` can retain only `stage` and is empty for commands without a stage. Verify the full response before using it.
- Resolve each declared path using its own `base`. A relative user path uses `cwd`. If it contains a `..` segment,
  the tool presents it and any output derived from it with `base` set to `absolute`, using `os.path.abspath`
  without resolving symlinks. This presentation leaves the actual write and digest paths unchanged.
- `data` is the command's result for display and branching: `data.stage` is the command's lifecycle position,
  `data.review` the settings a confirmation accepts (`key`, `value`, `reason`, `locus`, `attention`), `data.notes`
  explanations that are never commands, and `data.checks` the outcome of each check of a checker command.
- `next_steps` are `{command, argv, why, requires_approval}`, one suggested path, in order. An `error` response has
  none; its recovery is in `fix_commands`.
- In a full response with `payloads`, `data` holds the declared
  public fields. Additional information may appear under `data.unstable`. Never act on unstable fields
  or name them in an acceptance check.
- Saved files have their own schemas. Read plans, manifests, receipts and artifacts by their documented field names.

### Validate a complete payload

First validate the [envelope](tsa-cli-1.schema.json). For a complete, marked response use this tool's
[generated payload reader catalogue](tsa-cli-1.payloads.schema.json) (JSON Schema Draft 2020-12). Check that
`tool` and `payloads` match `x-origin` and `x-generation`. The root alone does not validate `data`:
`x-commands` is an index, not a validation keyword. Select the schema by the exact command path and status:

```python
from jsonschema import Draft202012Validator

commands = catalogue["x-commands"]
entry = commands[response["command"]]
if "x-alias-of" in entry:
    entry = commands[entry["x-alias-of"]]
schema = {"$schema": catalogue["$schema"], "$defs": catalogue["$defs"], **entry[response["status"]]}
Draft202012Validator(schema).validate(response["data"])
```

Do not substitute a different command, status or generation for a missing selection. Reader objects allow
unknown fields. `x-known` lists familiar values, not a closed `enum`; `x-unit` names the unit. Apply the
cross-field rules in the shared definitions' descriptions separately. For example, review keys must be unique,
pending items have no value, and each decided item has a value. Validate a known key's value with its schema
from `$defs.review.x-review-keys`, keeping the same `$defs`. An unknown key is not a recognized decision.

For compact output, use an object with no required fields and copy only the selected outcome's `stage` property
if declared. A producer can omit it even then; commands without a lifecycle object retain no fields. This
preview never replaces the complete response or verified detail file for action or acceptance.

From the repository root, `python scripts/generate_payload_schema.py` checks the committed bytes.
Use `--write` to regenerate them from the registry.

## Compatibility

Producers may add reasons, optional fields, optional `details` keys and values of open enums. They never rename,
remove, reuse or recategorize a reason, change a field's type or meaning, or change the status set, the category set,
the exit codes or the meaning of `complete` and `requires_approval`.

Consumers ignore unknown fields, handle an unknown or absent reason by its category, treat unknown open-enum values as
unknown, and never depend on display text or on the absence of a field.
