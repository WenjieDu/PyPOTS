# Time-series CLI contract

Pass `--json` to AI4TS, PyPOTS or AgenticTSA for one JSON document on
stdout. Human-readable progress, notices and other console output go to
stderr. AI4TS options that select JSON summary mode, such as
`--detail-output`, use the same contract.

The response follows [the tsa-cli/1 JSON Schema](tsa-cli-1.schema.json).

```json
{
  "schema": "tsa-cli/1",
  "tool": "agentictsa",
  "command": "impute select",
  "status": "needs_input",
  "data": {"status": "needs_confirmation"},
  "diagnostics": [],
  "next_steps": [
    {
      "command": "agentictsa confirm study --by USER --json",
      "why": "Record approval of the prepared plan."
    }
  ]
}
```

| Exit | Response status | Meaning |
| --- | --- | --- |
| 0 | `ok` | The operation completed. |
| 0 | `needs_input` | The caller must provide input or confirm a decision to continue. |
| 1 | `error` | The operation failed. |
| 2 | `error` | The command line was invalid. |

`command` is the command path. Command-specific lifecycle values and
payload fields are in `data`. Follow `next_steps[].command` when the
reason and project state apply.

Diagnostics provide a severity, stable namespaced code and a message.
A diagnostic can include the affected `target`, a `fix`, and a nested
`cause` with the diagnostic code of the tool that owns the failure.
Use the code for branching and the fix and message for display. The
generic suffixes are `USAGE`, `INPUT`, `STATE` and `INTERNAL`, prefixed
with `AI4TS_`, `PYPOTS_` or `AGENTICTSA_`. Domain findings can use the
same diagnostic shape within `data`.

Saved files have their own schemas. Use their documented field names
when reading a plan, manifest, receipt or artifact from disk.
