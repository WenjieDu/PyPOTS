Public integration API
======================

The following Python imports support embedding PyPOTS backtests. They use
the same plans, receipts and output paths as the backtest commands.

* ``pypots.forecasting.backtest`` exports ``SCORED_BASELINES``, ``baseline_predictions``,
  ``build_candidate``, ``run_lock``, ``select``, ``test_state``,
  ``test_run`` and ``verify_run``. ``SCORED_BASELINES`` contains ordered
  ``(name, description)`` pairs for persistence and seasonal naive (a day,
  or a week of daily data, by default). Persistence uses a training mean as a fallback.
* ``pypots.imputation.backtest`` exports ``FittedCandidate``, ``build_model``,
  ``causal_baseline_predictions``, ``model_class``, ``predict_fitted_queries``,
  ``render_report``, ``select``, ``test_run`` and ``verify_run``.
* ``pypots.anomaly_detection.backtest`` exports ``ExternalCandidate``,
  ``render_report``, ``select`` and ``test_run``.
* ``pypots.sample_backtest`` exports ``IneligibleSampleCandidate``,
  ``SampleCandidate``, ``SamplePrediction``, ``render_report``, ``select``
  and ``test_run``.
* ``pypots.model_registry.get_model_class(task, model_name)`` resolves the
  same class as the CLI registry. It can be used from Python to reconstruct
  a saved model, without loading the command layer.

Each backtest package exports ``validate_candidates(source, plan, candidates, ...)``.
It resolves the planned candidates and constructor overrides against the fitted input
dimensions without training. Missing required constructor options are reported by name.
For forecasting, ``validate_bootstrap(plan, replicates=..., block=...)`` checks
declared settings, and ``plan_bootstrap(source, plan, replicates=..., block=..., period=...)``
returns the settings that the test will use, with the seasonal period given to
``select``. For imputation,
``validate_bootstrap(source, plan, ...)`` returns the settings that selection and
test bind. When the test holds fewer than 20 complete blocks, ``scheme`` is
``None`` and ``reason`` says why there is no interval.

The Click integration points are ``pypots.cli.pypots_cli.cli``,
``pypots.cli.pypots_cli.main`` and ``pypots.cli.backtest.backtest``.
Use them for command discovery or invocation. Programmatic backtest operations
are available through the task packages above.

Existing imports from backtest submodules and ``pypots.cli.utils`` continue
to work. The package exports listed here are the stable paths for new callers.
The packages also resolve a few internal names. These are not in ``__all__`` and may change.
