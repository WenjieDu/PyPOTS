# Backtest responses

Each pair covers one leaf on success and refusal. Run
`tests/cli/test_backtest_payloads.py` to compare the full responses in
each transport. The test uses synthetic data and a fresh working directory.
The coverage matrix names the lifecycle tests and each variant they exercise.

First verify the envelope and detail with `load_child`, then check the run
and artifact paths, existence, byte counts and hashes. Check the stage against
the plan, estimate, progress or manifest and selection. For a tested run,
check the active attempt, selection digest and test receipt before comparison.

Normalize only after these checks. Replace the working directory in strings,
rebuild command displays from normalized argv, and mask artifact sizes,
digests and elapsed or consumed time. Recorded plans, scores, ordered list
keys, stages and process states remain part of the comparison.

# Model and block responses

The `models-*.json` files are complete generation 1 responses. They cover
editable config output and refusal, trusted legacy inspection and a blocked
checker, named block ports, graph validation and refusal, and a dimension
recommendation. Run `tests/cli/test_model_payloads.py` for these goldens and
the other variants in `payload_coverage.json`.

Each case invokes the contract root. The test verifies the response and any
detail bytes and digest with `load_child`, then checks artifact roles, paths,
existence, usability and saved model names. It compares static identities to
the header and profile digests to the canonical input. The goldens use stable
relative paths and require no normalization. The production bound can compact
large queries in either process. The compact route forces a 128-byte bound
and verifies the full detail and empty compact data. An occupied detail file
is a root control before the leaf runs and does not count as coverage. No command in this family asks
a question or publishes a lifecycle stage.

# Environment responses

The `environment-*.json` files are complete generation 1 responses for
`info` (success and a broken optional package), `env` (a Conda stand-in and a
missing checkout), `doc` and `dev`. Run `tests/cli/test_environment_payloads.py`
for these goldens and the other variants in `payload_coverage.json`. Each case
runs in a fresh working directory; a synthetic checkout root and local stand-ins
for `conda` and `pytest` replace every installer, build and test run. The test
checks `info`'s three strings against the running interpreter before masking
them, and that every other response has empty data and no child output.
Normalization replaces the working directory with `<cwd>`.

# Data responses

Run `tests/cli/test_data_payloads.py` to check the `data-*.json` generation 1
responses in all three transports. They cover an inferred validation split,
ordered H5 members, undefined reductions, an incomplete set of benchmark
splits, seeded partitioning, NumPy suffix handling, semantic CSV export,
a malformed X and an interrupted partition. Fixtures use local arrays and
tables. Catalog and benchmark dependencies supply synthetic inputs.

Verify the complete envelope or detail, marker, exit code, empty compact
data, path bases, existence, access, split counts and every reported size
and digest before comparison. Only the system-specific HDF5 error text
for the occupied validation destination is normalized, after checking its
filename. These commands have no lifecycle stage or question outcome.

# Training and scoring responses

Run `tests/cli/test_training_payloads.py` for the six commands. The nine
`training-*.json` files cover training without a save, prediction with
auxiliaries, scaled errors with integer and string feature identities,
undefined classification and anomaly scores, a mixed benchmark and
three refusals. The envelope gives the outcome. There is no lifecycle stage.

Each transport verifies the full response or detail, command, exit code,
marker, path bases, existence, access and every advertised byte count and
digest before comparison. These goldens need no normalization. Assertions
cover changing checkpoint paths and trial durations separately.
