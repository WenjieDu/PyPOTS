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
