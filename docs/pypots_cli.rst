pypots-cli Guidance
===================

This guide uses local time-series imputation to show how to prepare model
inputs, generate a config, train, predict, and score saved predictions.
Start with an installed PyPOTS environment. See :doc:`install` for setup.

Check the installation
----------------------

Use ``info`` to see the installed PyPOTS version and available devices.
Each command and subgroup has its own ``--help``. With ``--json``, stdout
contains one ``tsa-cli/1`` response. The exit code distinguishes invalid
command lines (2) from failed operations (1). A completed operation or
request for input exits 0. Use a complete response or verify the detail
with ``pypots.utils.tsa_cli_core.load_child``. Never repeat a writer to
recover compact output. Read the result from ``data`` and branch on the
envelope's ``status``:

* On ``ok``, read ``why`` and use ``next_steps[].argv`` for a suggested
  continuation, if present.
* On ``error``, read ``diagnostics``. Only the outermost error's
  ``fix_commands[].argv`` can supply recovery commands. If absent, explain
  the problem and stop. Do not run a cause's commands.
* On ``needs_input``, put the questions to the user and apply one answer
  at a time. There is no continuation to run while waiting.

Check ``requires_approval`` on the diagnostic and each proposed step as
applicable. Ask first if true, missing or invalid. A false flag never
extends the user's authorization. Pass the argument vector as supplied
without a shell. Never parse ``command``, notes, prose or saved receipts to
construct a step. Read each new response before proceeding. A new
continuation replaces any remaining steps from an earlier response.

``info --json`` publishes only three identity strings in ``data``: ``version``
(PyPOTS), ``python`` (the interpreter version) and ``os`` (the operating system
family). Devices, accelerators and optional dependencies are human output only.
``env``, ``doc`` and ``dev`` publish no data: read the envelope ``status`` and
``diagnostics``. Success means the command finished without reporting an
error, not that an installation, a build or a test run was verified.

The category identifies what is wrong, not where a fix could be applied.
For ``recommend --data`` and ``predict --test_set``, an invalid HDF5 format
reports ``DATASET_INVALID`` with ``check=format`` (``INPUT``, exit 1).
The generic dataset reader also reports ``DATASET_INVALID`` with
``check=window_count`` for empty input windows or different sample counts
in ``X`` and ``X_pred``. Recommendation checks split role and array layout;
when a matching tool-written registry proves the binding, changed content
reports ``PREDICTION_BINDING_MISMATCH`` (``STATE``, exit 1).
For bound H5 loading, a component digest mismatch or undecodable component
is ``PREDICTION_BINDING_MISMATCH`` under the same proof, or
``DATASET_INVALID`` with ``check=binding`` without proof. A bound component
whose digest matches but whose validation fails also reports
``PREDICTION_BINDING_MISMATCH`` under proof and keeps the upstream diagnostic
as its cause; without proof the upstream ``INPUT`` refusal is retained.
An undecodable binding itself cannot establish proof. A supplied registry or
manifest without evidence of tool authorship is ``INPUT``. An HDF5 open or
read error carrying an OS errno gives ``FILE_INACCESSIBLE``
(``ENVIRONMENT``, exit 1). A verified
``data prepare --plan`` task override reports ``PLAN_OVERRIDE_MISMATCH``
(``STATE``, exit 1). Incompatible supplied configuration content exits 1;
mutually exclusive explicit options still exit 2. An occupied backtest
workflow reports ``WORKFLOW_OCCUPIED`` (``STATE``, exit 1). Inspect status
and wait; do not kill the active command or start a competing run.
See the shared ``docs/agent-contract.md`` for outer diagnostics, causes and approval rules.

.. code-block:: bash

   pypots-cli info
   pypots-cli --help
   pypots-cli data prepare --help

Choose and inspect a model
--------------------------

``model list`` lists available model classes. ``model describe`` shows the
constructor arguments, defaults and declared capabilities for a model.
Use ``model inspect --path CHECKPOINT.pypots`` for a saved checkpoint.

.. code-block:: bash

   pypots-cli model list --task imputation
   pypots-cli model describe --task imputation --name SAITS

Add ``--json`` to query documentation for the installed PyPOTS version.
These commands can run offline and do not construct models or fetch weights.

.. code-block:: bash

   pypots-cli model list --json
   pypots-cli model list --task imputation --json
   pypots-cli model describe --task imputation --name SAITS --json

For model, block, compose and recommend commands, the envelope's ``status``
is the operation outcome. These commands have no lifecycle stage. Generation 1
responses carry ``payloads: 1``. If ``complete`` is false, the data on stdout
is empty. Read the full response with
``pypots.utils.tsa_cli_core.load_child(stdout, detail_path)``, which verifies
the requested detail location, byte count and SHA-256. Omit the second
argument for an automatic detail file. Never repeat a write to recover data.

Read ``data.models`` in registry order and match ``task`` and ``model`` exactly.
Each entry includes a summary and capabilities. The description adds class
path, package version, references and ``parameters`` in signature order.
Check ``name``, ``type`` (null if unknown), ``required``, ``description`` and
``documented``. A required parameter has null ``default_text``. The string
``"null"`` displays an explicit None. Text values preserve JSON spelling,
including quotation marks around strings. Use these for display and comparison.

``io.fit`` gives ``train_keys`` and ``validation_keys``. ``io.predict`` gives
``input_keys``, default ``output_keys``, and, where available, optional input
keys and ``output_keys_by_option`` rows keyed by ``option`` with ``output_keys``. ``io.source`` is ``task_contract``:
these keys describe the task, not every model-specific exception. Consult the
model docstring for additional inputs, outputs and exceptions.

In a source checkout, citation keys resolve against ``docs/references.bib``.
When that file is absent, each reference contains the citation ``key`` and
``"resolved": false``. Resolved rows add authors, title, year, venue and URL.
For an unknown model, read the envelope diagnostics. Python callers can use ``pypots.model_docs.list_model_docs``
and ``pypots.model_docs.describe_model``.

.. _pypots-cli-model-profiles:

Model capabilities
~~~~~~~~~~~~~~~~~~

Model class docstrings supply the ``data.capabilities`` list. Match the exact
``capability`` and read its ``value`` and ``note``. An empty list means no
declaration.

.. code-block:: bash

   pypots-cli model describe --task forecasting --name FITS --json

Every model with a ``Capabilities`` section declares ``training``:
``from_scratch``, ``pretrained_finetune`` (including frozen backbones with
trainable heads), ``zero_shot`` or ``fit_free``. Forecasting models, and some
imputation and anomaly-detection models, add ``channel_mixing`` and
``covariate_use``. Forecasting models add ``target_subset``: whether the model
can forecast fewer channels than it takes as input. Support values are
``supported``, ``unsupported`` and ``unknown``; ``configurable`` marks channel
mixing or covariate use that depends on a constructor argument. Forecasting
profiles also declare ``input_missingness``: whether the model consumes the
observation mask, requires a documented option to do so, ignores the mask, or
is unqualified for this backtest input path. NaN ingestion does not imply that
a fitted model uses the mask. Check the resolved candidate configuration and
target layout as well as its profile. Forecasting targets go in the first
``n_pred_features`` columns of ``X``.

Models treat unequal physical intervals as equal record steps. Unknown does
not mean unsupported. These declarations
describe behavior, not runtime qualification or forecast quality. For saved
weights, check feature identity and order, frequency or observation basis,
preprocessing and distribution assumptions on new data.

Composable neural network blocks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``block list`` for block names and applicable tasks and ``block describe``
for a block's constructor parameters, input order, output shape, and mask
requirements. These queries load only catalog metadata. A task filter with
no matches returns an empty ``data.blocks`` list. An unknown block gives a
usage diagnostic with suggestions and exit 2. Match ``block`` in the list,
then use describe for ``layout``, ordered ``inputs`` and ``outputs`` with
symbolic shapes and any named ``port``. In ``params`` and ``derived_params``,
look up ``parameter``. Check declared bounds in ``min_text`` and ``max_text``,
choices and ``default_text``. Missing defaults mean required parameters.
Derived expressions are fixed by the graph.

.. code-block:: bash

   pypots-cli block list --task forecasting --json
   pypots-cli block describe saits_embedding --json

``block coverage`` reports every module class in ``pypots.nn.modules`` as
a ``module_class`` in ``data.catalogued`` with its ``block``, in
``data.excluded`` with its ``reason``, or in ``data.pending`` or
``data.unaccounted``. Check ``data.stale`` for obsolete entries.
Derive totals from these complete lists.

.. code-block:: bash

   pypots-cli block coverage --json

The Python API can infer a block's output shape before building it. For
example, the SAITS embedding projects values and an observation mask of
shape ``[3, 7, 5]`` to shape ``[3, 7, 8]``.

.. code-block:: python

   from pypots.nn.blocks import infer_output_shape

   shape = infer_output_shape("saits_embedding", {"B": 3, "T": 7, "F": 5, "D": 8}, {})

Train a declarative forecaster
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Save this forecasting composition as ``forecast.json``.

.. code-block:: json

   {
     "spec_version": 1,
     "task": "forecasting",
     "dims": {"T": 24, "F": 3, "H": 6, "K": 1},
     "stages": [
       {"block": "saits_embedding", "dims": {"D": 16}},
       {"block": "transformer_encoder", "params": {"n_layers": 1, "n_heads": 2, "d_ffn": 32}},
       {"block": "time_linear", "params": {"out_len": "H"}},
       {"block": "feature_linear", "params": {"d_out": "K"}}
     ]
   }

``T`` and ``F`` are history length and feature count. ``H`` and ``K`` are
forecast horizon and target feature count, with ``K <= F``. Batch size ``B``
is symbolic. Each stage binds its input length ``L``, width ``D``, or patch
count ``P`` from the preceding shape where possible. Set ``stages[].dims.D``
when a stage introduces a width, as in ``saits_embedding`` above. Numeric
parameters and stage ``D`` can use integer expressions over ``T``, ``F``,
``H``, and ``K`` with ``+``, ``-``, ``*``, ``//``, and parentheses.

Without ``inputs``, only the first stage reads history and its observation mask,
and each later stage receives the output of the stage before it. The final
output must be time-first ``[B, H, K]``.
Use ``swap_axes`` to enter and leave a channel-first block such as TCN. A
PatchTST encoder expects ``D`` folded channels per sample and emits a rank-four
tensor that ``patchtst_prediction_head`` projects to the horizon. As in the
PatchTST imputer, reach ``D`` channels first: ``saits_embedding`` (``dims.D``),
``swap_axes``, ``patchtst_embedding`` (same ``dims.D``), ``patchtst_encoder``,
``patchtst_prediction_head`` and a final ``feature_linear`` to ``K``.

.. code-block:: bash

   pypots-cli compose schema --json
   pypots-cli compose validate forecast.json --json
   pypots-cli compose validate forecast.json --count-params

Check ``data.task`` and ``data.spec_version`` and decode ``data.schema_json``
once as the complete JSON Schema document. Use a local schema reader
with remote resolution disabled. Validation succeeds when the envelope
status is ``ok``. For a failure read ``diagnostics`` for the field, stage
and any expected and actual shapes.

Check ``data.dims`` for ``n_steps``, ``n_features`` and the task-specific
``n_pred_steps``, ``n_pred_features`` or ``n_classes``. Follow ``data.stages``
in order to ``data.output``. Each stage lists positional ``inputs`` with
their ``source``, ``outputs`` with optional ``port``, symbolic batch and
integer extents in each shape, and ``resolved_params`` with ``parameter``
and ``value_text``. A pretrained path records a reference only. Validation
builds blocks for ``parameter_count`` only with ``--count-params``.

For training, the HDF5 files contain ``X`` of shape ``[N, T, F]`` and
``X_pred`` of shape ``[N, H, K]``. Prediction only needs ``X``. Missing
targets are excluded from the loss by their masks. Missing history is
zero-filled; only a stage that reads ``missing_mask`` (such as
``saits_embedding``) can tell it apart from observed zeros.

.. code-block:: bash

   pypots-cli train --model-spec forecast.json --train_set train.h5 \
     --val_set val.h5 --epochs 2 --saving_path runs --device cpu
   pypots-cli predict --model-spec forecast.json --model_path runs/RUN/ComposedForecaster.pypots \
     --test_set test.h5 --output predictions.h5 --device cpu

Use the checkpoint path printed by training. Prediction checks that the
supplied spec matches the checkpoint spec. A YAML or JSON ``--config`` can
provide data and training options when its model section is empty.
In Python, use ``pypots.compose.ComposedForecaster`` to build the model and
``pypots.compose.load_composed`` to restore it directly from the checkpoint.

Derive the profile a spec implies:

.. code-block:: bash

   pypots-cli compose profile forecast.json --json

The profile gives the task, model, capability rows, ``mask_readers`` and
``spec_sha256`` of the canonical spec. Both commands identify the read spec
in ``data.artifacts``. For classification or explicit frozen or pretrained
stages the profile lists ``frozen_stages`` and computes ``parameter_count``
and ``trainable_parameter_count``. Counted validation also reports both in
these cases. Look for ``pretrained_stages`` when weights are referenced.
Check covariate use and the first mixing stage in the notes, then measure
quality against backtest baselines. The Python method
``ComposedForecaster.profile()`` retains the Python capability mapping.

Wire stages as a graph
~~~~~~~~~~~~~~~~~~~~~~

Stages are listed in topological order. A stage without ``inputs`` reads the
previous stage, and stage 0 reads the task inputs its block declares, so a
linear chain needs no wiring. To branch, merge or add residuals, give stages
an ``id`` and list ``inputs``: each entry is ``X``, ``missing_mask`` or the id
of an earlier stage. ``output`` names the result stage and defaults to the
last one. Every stage must lie on a path to the output. ``add``,
``multiply``, ``concat_axis1`` and ``concat_axis2`` join two inputs that share
one layout. A residual connection, for example:

.. code-block:: json

   {"stages": [
     {"id": "emb", "block": "saits_embedding", "dims": {"D": 32}},
     {"id": "enc", "block": "transformer_encoder"},
     {"id": "res", "block": "add", "inputs": ["emb", "enc"]},
     {"block": "time_linear", "params": {"out_len": "H"}},
     {"block": "feature_linear", "params": {"d_out": "K"}}]}

Blocks with several outputs declare named ports, which later stages reference
as ``ID.PORT``. For example, ``series_decomposition`` produces ``ID.seasonal``
and ``ID.trend``, and ``transformer_decoder`` reads a query and an encoder
memory as two inputs. Build the query from data available at the forecast
origin, for example with ``time_linear`` on the encoder output.
``revin_norm`` outputs ``ID.x`` and ``ID.stats``; pass ``ID.stats`` with the
model output to ``revin_denorm`` to invert the normalization for the first
``D`` channels. RevIN reads ``missing_mask`` only to compute its statistics,
so it does not make the model mask-aware.

Wiring errors name the stage and the input reference at fault. The derived
profile follows the graph: it lists the stages that read ``missing_mask``,
and it reports covariate or cross-feature use from the earliest mixing stage
on a path from ``X`` to the output.

Compose an imputer
~~~~~~~~~~~~~~~~~~

An imputation spec uses ``"task": "imputation"`` and the dims ``T`` and ``F``
only, and its last stage must output ``[B, T, F]``. For example:
``saits_embedding`` (``dims.D``), ``transformer_encoder``, then
``feature_linear`` with ``d_out`` set to ``"F"``. Training follows PyPOTS's
SAITS-style imputers: observed values are reconstructed and artificially
masked values are imputed, so the training H5 needs only ``X``. Validation
needs ``X_ori``. Observed values pass through unchanged. Use
``pypots-cli compose schema --task imputation``, the same ``validate``,
``profile``, ``train --model-spec`` and ``predict --model-spec`` commands, or
``pypots.compose.ComposedImputer`` in Python. Instead of ``covariate_use``, the
derived ``channel_mixing`` states whether one feature's missing values can be
imputed from other features. Every derived profile also lists, under
``mask_readers``, the stages that read the observation mask as features.

Compose a classifier
~~~~~~~~~~~~~~~~~~~~

A classification spec uses ``T`` input steps, ``F`` input features, and
``N_CLASSES`` classes. It returns logits with shape ``[B, N_CLASSES]``.
For example, this spec pools the observed time steps before a linear head.

.. code-block:: json

   {
     "spec_version": 1,
     "task": "classification",
     "dims": {"T": 16, "F": 3, "N_CLASSES": 2},
     "stages": [
       {"block": "masked_temporal_pool", "params": {"mode": "mean"}},
       {"block": "classification_head"}
     ]
   }

Both ``temporal_pool`` and ``masked_temporal_pool`` accept ``mean``, ``max``,
and ``last``. The masked block uses a time step when any input feature is
observed and gives an all-missing sample a zero embedding. When pooling a
length-preserving encoder, wire ``["encoder", "missing_mask"]`` to the masked
pool (with ``encoder`` as the encoder stage ID). The unmasked pool includes
all steps.

Use ``pypots-cli compose schema --task classification``, ``compose validate``,
and ``compose profile`` to inspect the spec. Train with ``train --model-spec``
on H5 files with ``X`` and integer label ``y``, or use
``pypots.compose.ComposedClassifier`` in Python. Predictions include
``classification``, ``classification_proba``, and ``logits``.

Set ``"frozen": true`` on any stage to keep it in evaluation mode throughout
training and omit its parameters from the optimizer. At least one parameter
must remain trainable. Classification profiles, and profiles for other specs
that use the ``frozen`` field, list the frozen stage IDs and report total and
trainable parameter counts separately. These profiles instantiate blocks to
count parameters.

Initialize an encoder from a local checkpoint
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``ts2vec_masked_encoder`` with ``pretrained`` set to the local path of a
saved ``pypots.representation.TS2Vec`` or ``pypots.classification.TS2Vec`` model.
This is an example first stage.

.. code-block:: json

   {
     "id": "encoder",
     "block": "ts2vec_masked_encoder",
     "params": {"n_pred_features": 64, "d_hidden": 32, "n_layers": 2},
     "pretrained": "weights/ts2vec.pypots",
     "frozen": true
   }

Specify the source model's ``d_hidden`` and ``n_layers`` and map its
``n_output_dims`` to ``n_pred_features``. The graph input and observation mask
must agree in shape, and the input feature width must match the source model.
The encoder preserves the input length and yields ``[B, L, n_pred_features]``.
It uses the saved encoder modules and the public TS2Vec evaluation mask
semantics. Set ``frozen`` to false to fine-tune through the stage.

Paths are relative to the working directory unless they are absolute.
Validation and profiling use the declared shapes. Initialization checks the
checkpoint metadata and loads the encoder tensors. Once a composed model is
saved, ``load_composed`` and ``predict --model-spec`` restore its embedded
weights independently of the original file. SAITS, other library models,
and composed checkpoints as encoder sources are currently unsupported.

.. _pypots-cli-preparation:

Prepare model data
------------------

For this example, use three CSVs named ``train.csv``, ``val.csv``, and
``test.csv``. Each file has the same ``time,temperature`` header and
enough rows for several eight-step windows. Keep the three periods disjoint
and chronological. Leave existing missing measurements empty. Create
``roles.json`` to identify the timestamp and measurement columns.

.. code-block:: json

   {"timestamp_col": "time", "feature_cols": ["temperature"]}

.. code-block:: bash

   pypots-cli data prepare --task imputation \
     --train train.csv --val val.csv --test test.csv --schema_mapping roles.json \
     --window_size 8 --missing_rate 0.25 --seed 2024 --output_dir prepared
   pypots-cli data describe --input prepared/train.h5

``data prepare`` writes H5 model inputs and window registries. The
``--missing_rate`` option controls artificial holdouts used in the example.
Keep the feature order and window length learned from the training split.
A ``--task_state`` that you pass is input. A malformed state, or one that
disagrees with the requested preprocessing, scaler, units, roles, window,
covariates, targets or training rows, gives the AI4TS ``DECLARATION_INVALID``
(``INPUT``, exit 1). Pass the original state with matching options. The JSON
files that ``data prepare`` reads (``--task_state``, ``--scaler``,
``--schema_mapping``, ``--feature_units`` and ``--unit_state``) must hold a
JSON object with finite numbers; any other content gives the same refusal. A
``--plan`` that is not a readable plan gives ``PLAN_KIND_MISMATCH`` (``INPUT``,
exit 1). A held-out
label class that is missing from the training classes gives
``TRAINING_CLASS_MISSING`` (``INPUT``, exit 1).

The seven marked ``data`` commands have no lifecycle stage. On success,
``data prepare --json`` reports the resolved ``data.task`` and effective
``data.splits`` in train, validation and test order, skipping omitted inputs.
Single-file mode returns one role, including an inferred role or explicit
``full``. Check each ``split_role``, original ``n_samples``, packed ``n_windows``,
``n_steps``, ``n_features``, ``strategy`` and ordered ``feature_columns`` when
available. Natural and actual missing rates are fractions excluding padding.
Only batch mode includes ``data.output_dir``.

Read ``data.artifacts`` in handling order. Match the role and ``split_role``,
and resolve each path by its base. The written ``data`` artifact locates the
H5. Consult the registry for roles, targets and source bindings. Only usable
written files are handoffs. Reads provide context. On error, a writer can
identify current leftovers as ``left``, always unusable. Absence of a row
does not prove that no file was touched.

For ``data describe --json``, use the input artifact to locate the file.
Count the ordered ``data.keys`` rows and select a member by its exact ``key``
string. An empty file gives an empty list. Check array shape, dtype and
numeric missing fraction. Diagnostics identify omitted reductions without
finite real results. For non-array values, read the original member.
The nullable X extents count packed samples, steps and features. A matrix
has feature width on axis 1 and no step extent.

You can also pass a ready AI4TS ingestion plan. Use the exact CSV that the plan
describes and select its split explicitly. PyPOTS validates the ingestion
plan before writing the H5 data.

.. code-block:: bash

   pypots-cli data prepare --input source.csv --plan intake/plan.json \
     --set_type train --output train.h5

For transformed inputs, pass the directory of the result with ``--result`` to
the AI4TS plan creator.
See the AI4TS guides for
`long-to-wide ingestion <https://github.com/TimeSeries-AI/AI4TS/blob/main/docs/long-format-ingestion.md>`_
and
`temporal preprocessing <https://github.com/TimeSeries-AI/AI4TS/blob/main/docs/temporal-preprocessing.md>`_.

Configure and train
-------------------

``model config`` writes a template from the constructor. ``recommend`` uses
the same template and supplies suggested values from training data or explicit
input dimensions. The following commands illustrate each way to create a config.

.. code-block:: bash

   pypots-cli model config --task imputation --name SAITS --output template.yaml

   pypots-cli recommend --task imputation --model SAITS \
     --data prepared/train.h5 --output config.yaml

   pypots-cli recommend --task imputation --model SAITS \
     --n_steps 8 --n_features 1 --n_samples 100 --output dimensions.yaml

Use the model's training window length for ``--n_steps``. With ``--data``,
the supplied H5 becomes ``data.train_set``. A sibling ``val.h5`` or
``val.hdf5`` with the same extension supplies ``data.val_set`` when present.
If the input declares a split, it must be the training split. Review the
suggested values and fill in any remaining placeholders.

Every imputer, anomaly detector and classifier that a backtest admits gets a
complete configuration, so it runs without ``--configs``. GPT4TS, MOMENT and
TimeLLM are the exceptions: they load pretrained weights, and the choice of
weights and of how to train them is yours. The other values come from each paper
and its official code where they state one. Most of these papers report another
task, so treat the values as starting points and tune them on validation data.
Reformer, RevIN_SCINet, SCINet and TimeMixerPP need a window with an even number
of steps. TimeMixerPP uses the same learned temporal convolution at each
scale. Its recommended stride (``downsampling_window``) is 2, as in Eq. 1.
Earlier average-pooling checkpoints lack the convolution weights and need
retraining.

With explicit dimensions, forecasting recommendations leave the horizon
(``n_pred_steps``), the target width (``n_pred_features``) and the arguments
derived from the horizon as placeholders. For data-specific target dimensions,
pass a training H5 with both ``X`` and ``X_pred``. The
recommendation derives the target width and horizon from ``X_pred`` and
validates each configuration with a forward and backward pass on a real
training batch. In ``data.models``, check each ``model`` and ``outcome``.
A simple recommendation is ``suggested``. Forecasting H5 probes report
``ok`` with ``parameter_count`` and estimated ``seconds_per_epoch``, or
``ineligible`` or ``invalid_config`` with a ``message``. The command can
succeed even when every candidate fails. Only successful probes can write
configs. The probe uses training data even when a validation file is bound.

Inline settings are rows of ``section``, ``parameter`` and ``value_text``.
A proposed ``saving_path`` is a future destination. Use ``--output`` or
the forecasting ``--models`` and ``--output_dir`` pair for editable files.
Inspect ``data.artifacts`` for read inputs by ``split_role`` and written
configs by model. Read each path using its ``base`` (``cwd`` or ``absolute``).
Only a usable written config is a handoff. A file left on failure has
``access`` set to ``left`` and cannot be used as a result.

.. code-block:: bash

   pypots-cli recommend --task forecasting --data prepared/train.h5 \
     --models DLinear,TEFN,MixLinear --output_dir configs --device cpu --json

For a short CPU run, edit these two fields inside the existing ``training``
section in ``config.yaml``. Keep the other generated fields. For SAITS,
``patience`` must be at most ``epochs``.

.. code-block:: yaml

   training:
     epochs: 2
     patience: 1

Run training with the edited config. This example saves a checkpoint under
``artifacts``.

.. code-block:: bash

   pypots-cli train --config config.yaml --device cpu --saving_path artifacts

To train your own model class instead of a built-in one, pass
``--model-class`` as ``FILE.py:Class`` or ``package.module:Class``, together
with ``--task`` (or ``task`` in the config). The class must derive from the
task's PyPOTS base class, such as ``BaseNNForecaster``. The config's ``model``
section supplies its constructor arguments and must not name a built-in
model. This option imports and runs that code, so use it only with code you
trust. Pass the same ``--model-class`` to ``predict``.

.. code-block:: bash

   pypots-cli train --config config.yaml --model-class my_models.py:MyForecaster \
     --train_set prepared/train.h5 --device cpu --saving_path artifacts

Training and scoring in JSON
----------------------------

For ``train``, ``predict``, ``evaluate``, ``hpo``, ``tune`` and ``benchmark``,
check the envelope status on the complete response or verified detail.
These commands have no lifecycle stage. The fields below require
``payloads: 1``. With older tools, verify the saved files separately.

* ``train`` reports task, model and an optional seed. Find existing, usable
  written ``model`` files in ``data.artifacts`` by role and path base.
  A fit can save zero or several models. Order gives no ranking.
  TensorBoard files may share the suffix. Keep the original trusted
  class or spec argument for prediction.
* ``predict`` lists each output key and shape in ``data.predictions``.
  Find the optional saved H5 by the ``predictions`` artifact role.
  Likewise, ``evaluate`` reports a written ``metrics`` file only on save.
  The files keep their original formats.
* Read ``data.metrics.scores`` by metric. Check support, scale, units
  and any reason for a null value. Compare raw and standardized errors
  separately. In ``per_feature`` and ``per_target``, use ``feature_json``
  as the key. Decode it once to distinguish an integer from text with
  the same display string in ``feature``. Class indices align with
  support and both confusion matrix axes, with truth on rows.
* ``hpo`` and its deprecated alias ``tune`` report trials in study order.
  Find the completed winner by ``data.best_trial_number`` and join
  the sampled parameters to the original config before retraining.
* ``benchmark`` requires unique candidate names. Read ``data.candidates``
  in configuration order. Failed rows and warnings can accompany a
  successful command. A completed candidate can have unevaluated metrics
  or an empty score list. Match artifacts by model. If none completes,
  the command fails. Logs, failure ledgers and files marked ``left``
  cannot be used as results.

Predict and export
------------------

Set ``CHECKPOINT`` to the saved ``.pypots`` file reported during training.
Use the same model configuration to load it. ``--output`` saves task results
as H5.

.. code-block:: bash

   CHECKPOINT="path/to/saved-model.pypots"
   pypots-cli predict --config config.yaml --model_path "$CHECKPOINT" \
     --test_set prepared/test.h5 --device cpu --output predictions.h5

Saved anomaly detectors lack the training scores used for automatic
calibration. Pass ``--return-scores`` to obtain ``anomaly_score``,
``anomaly_valid_mask`` and ``reconstruction``. Pass ``--threshold`` with a finite
nonnegative cutoff to also obtain ``anomaly_detection``. Scores above the
cutoff are anomalies. Unscorable points have a NaN score and label -1.
Both options are exclusive to anomaly detection and may be used together.

.. code-block:: bash

   pypots-cli predict --model_path detector.pypots --test_set test.h5 --return-scores --output scores.h5

Keep predictions paired with their prepared input. For imputation CSV export,
predict on the complete matching source prepared with ``--set_type full``.
Pass those predictions, the full-source window registry, and the original CSV
to ``data reconstruct --source_csv``. The export fills natural gaps while
preserving observed values and source order. In the complete JSON response,
``data.key`` identifies the selected prediction array and ``data.mode`` is
``source_csv`` for this export or ``array`` for generic feature columns.
Use the written data artifact for the final CSV. A registry whose window IDs do
not number the prediction windows 0 to n-1 exactly once, mixes text and
numeric sample IDs, or (outside forecasting) does not cover each sample once is
refused with ``DECLARATION_INVALID`` (``INPUT``, exit 1), with or without
``--source_csv``.

.. _pypots-cli-scoring:

Score saved predictions
-----------------------

``evaluate`` accepts a task, prediction H5, and matching ground-truth H5.
Use ``--metrics`` to select metrics and ``--output`` to write JSON.
``benchmark`` applies the same scoring rules for each candidate. Use validation
results to compare candidates and reserve the test set for final evaluation.

.. code-block:: bash

   pypots-cli evaluate --task imputation --predictions predictions.h5 \
     --ground_truth prepared/test.h5 --metrics mae,rmse --output metrics.json

* For **imputation**, predictions and ``X_ori`` must have matching shapes. Score
  finite, valid artificial holdouts. Natural gaps and padding are excluded.
  An invalid or empty scoring mask is rejected.
* For **forecasting**, match the future target array ``X_pred`` in shape and
  target order. Score finite future values permitted by ``X_pred_valid_mask``.
  A future with no known eligible targets returns ``not_evaluated``.
* For **classification**, compare sample predictions to ``y`` in the training
  class order. Probability metrics require ``classification_proba``.
  Macro-F1 includes all training classes. Binary precision, recall, F1,
  ROC-AUC, and PR-AUC use class 1 as the positive class.
* For **clustering**, compare predicted clusters with optional reference labels
  for external metrics. Internal geometry metrics require finite 2D
  representations. Without reference labels, external metrics are unevaluated.
* For **anomaly detection**, use known point-level ``anomaly_y`` labels at scorable
  positions. ROC-AUC and PR-AUC use continuous scores. Without genuine point
  truth the supervised result is ``not_evaluated``.

For classification and anomaly detection, PR-AUC integrates the
precision–recall curve by the trapezoidal rule. Undefined metrics report
null with a reason.

Forecasting backtest
--------------------

Saved runs record absolute source paths, so anyone verifying a run needs the sources at those same paths.

Start with a ready AI4TS forecasting plan and the source CSV bound to that
plan. ``select`` trains candidates using the plan's training and validation
windows and ranks their raw-unit validation macro MAE against persistence
and seasonal naive. Each entity has equal weight. When the plan includes
covariates, the default also runs each candidate with target-only history.
The default seasonal period is a day when the regular cadence divides one day,
and a week for daily data. Otherwise, supply ``--seasonal_period`` in
observation steps.

.. code-block:: bash

   pypots-cli backtest select --input source.csv --plan intake/plan.json \
     --candidates DLinear,TEFN,MixLinear --device cpu --budget_seconds 1800 \
     --max_epochs 5 --output_dir run --estimate_only

   pypots-cli backtest select --input source.csv --plan intake/plan.json \
     --candidates DLinear,TEFN,MixLinear --device cpu --budget_seconds 1800 \
     --max_epochs 5 --output_dir run --json

   pypots-cli backtest test --run run --bootstrap 1000 --json
   pypots-cli backtest verify --run run
   pypots-cli backtest status --run run --json
   pypots-cli backtest show --run run --section validation --json
   pypots-cli backtest report --run run --output report-backtest.md
   pypots-cli backtest report --run run --output report-backtest.md --check
   pypots-cli backtest report --run run --output validation-backtest.md --validation-only

For every backtest task, read the envelope's ``status`` for the command
outcome. In a response marked ``payloads``, ``data.stage`` gives the verified
run position. A sample plan is ``planned``, a standalone estimate is
``estimated``, and a started selection is ``selecting``. A completed selection
is ``selected``, or ``ranked`` for unlabelled anomaly data and
``evaluated_without_selection`` for unlabelled clustering. These last two
have no winner. Only the current confirmatory test establishes ``tested``.
If verification fails, read the upstream reason when supplied. For a local
``BACKTEST_RECORD_INVALID`` diagnostic, ``details.record`` names the deciding
record and ``details.check`` identifies the failed check. A successful
exploratory write can have a warning and no stage when the original
confirmatory result is unavailable. Check ``test_accesses``, ``test_used``
and ``retry_allowed`` before considering another attempt.

Forecasting status reports ``data.process.state`` separately as
``not_started``, ``running``, ``interrupted`` or ``finished``. A missing or
empty run directory has no stage and gives ``not_started``.
Use a complete response or its verified detail file. The compact response
retains at most the stage in data. Read ``data.run_dir`` and each path in
``data.artifacts`` relative to its own base. Relative arguments containing
a parent segment are displayed as absolute paths. Use only usable artifacts.
An inline report returns Markdown in ``data.report`` where supported. A file
report returns a report artifact. Verification and report comparisons return
named ``data.checks`` and leave the lifecycle unchanged.

Forecasting selection previews up to 18 validation rows including the winner.
A completed selection offers one read-only ``backtest show`` step: validation
from offset zero if the preview is incomplete, otherwise the summary.
An estimate does not start a selection.

Use ``backtest show --run run --section SECTION --offset N --json`` for
validation, cost or entities (ten rows per page) and for untried or
inconclusive guidance (eight per page). Start at zero and use the matching
collection's ``next_offset`` in ``data.pages`` until null. Offsets beyond the
total are refused. A page offers at most one continuation for the requested
collection. The summary prefers the next inconclusive page over the next
untried page. Track the two lists independently, even when both have more
rows. The entities data artifact holds the entire CSV. Test comparisons are
ordered by baseline. Keep full method and entity strings when joining rows.

Viewing an untested run does not prompt for or propose held-out scoring.
Get approval before changing candidates, increasing a budget, retrying a
selection or accessing held-out data.

Use ``--validation-only`` to render the same report that the run produced before
held-out scoring. Add ``--check`` to compare a saved validation report against
the run's validation receipts.

Use ``--baselines_only`` in place of ``--candidates`` to score persistence and
seasonal naive on the same validation windows without training or probing.
This mode cannot be combined with ``--estimate_only``. The human summary's
``--resume`` example is not a machine continuation. After held-out scoring
produces metrics, the selection is frozen.
Use a new ``--output_dir`` to compare another selection.

External selectors can call ``commit_selection(run, receipt, selector)`` from
``pypots.forecasting.backtest``, ``pypots.imputation.backtest``,
``pypots.anomaly_detection.backtest`` or ``pypots.sample_backtest``. The API
commits the choice under the run lock and returns its digest. Pass
``prior_sha256`` to bind the update to the validation receipt used in the
decision. The selector metadata identifies who made the choice and which
metric and tie rule they used.

Text-mode selection prints one progress line per candidate and writes training
diagnostics to ``--output_dir/.training.log``. The log is separate from the
sealed receipts. Use ``backtest status --run run`` for live epoch progress and
``backtest show --run run --section validation`` for candidate diagnostics.
The text summary from ``backtest test`` links to the full test view.
Without ``--block``, ``backtest test`` decides the moving block from the plan
before opening test: the larger of the horizon and the cube root of the test
span, both in time steps, rounded up to whole seasonal periods when 20 blocks
still fit. The stride does not change how long a block lasts.
The receipt records it with ``block`` null and the rule's inputs in
``block_rule``. A declared ``--block`` wins.
A test with fewer than 20 complete blocks is too short for an interval. The
comparison then counts the blocks in which the selected method had the smaller
error (``blocks_won`` of ``blocks``), and the report says why.
Before it records test access, ``backtest test`` checks the run's recorded
artifacts and its task state. A changed artifact gives
``ARTIFACT_DIGEST_MISMATCH``, and an invalid recorded task state gives
``ANALYSIS_RECORD_INVALID`` (both AI4TS ``STATE``, exit 1). Restore the run's
original files. Neither refusal records a test attempt.

The ``train``, ``hpo`` (also ``tune``), and ``benchmark`` commands write epoch diagnostics to
``training.log`` and print its path. The log follows the training save
directory or benchmark artifact directory when one is provided. Otherwise it
is written next to the output file or configuration.

Use ``--resume`` with the original inputs and settings to reuse completed
candidates. Optional ``--hpo_trials N`` selects the best trial for each
candidate and input variant by the same validation macro MAE. Supply
``--search_space space.yaml`` to override the defaults. The file maps model
parameters or optimizer ``lr`` to Optuna distributions. This example searches
learning rate and layer count.

.. code-block:: yaml

   lr: {type: float, low: 0.0001, high: 0.01, log: true}
   n_layers: {type: int, low: 1, high: 3}

Training defaults to at most 100 epochs with early stopping: training ends
after ``patience`` = 10 epochs without a better validation loss, and the best
epoch's weights are kept. ``--configs`` can set other ``epochs`` or
``patience``. ``--budget_seconds`` (default 1800) is split evenly: each
candidate and input variant gets the remaining budget divided by the number of
candidates still to run. The probe estimates training and validation separately.
For each split it discards one warm-up batch, times three batches using the
same loader path as ``fit()``, and scales the median by the split's batch count.
The training timing includes collation, device transfer, forward and backward
passes, and an optimizer step on copies of the core and optimizer. The
validation timing uses evaluation mode and the validation metric.
``train_seconds_per_epoch`` and ``validation_seconds_per_epoch`` sum to
``seconds_per_epoch`` in the estimate and candidate records. ``probe_batches``
counts the timed batches per split, and ``probe_seconds`` records elapsed
time for the probe itself. A candidate whose single
estimated epoch does not fit its share is skipped as
``over_budget``. Otherwise it trains until early stopping or until its share
runs out, stops at the end of that epoch (``budget_stopped``), and is scored
with its best checkpoint so far. The share reaches the model as its
``training_time_limit``, which every PyPOTS neural-network model also accepts
directly in Python. Selection writes ``selection.json``, ``val_forecasts.csv``,
candidate artifacts, and ``manifest.json``.

``--estimate_only`` probes the same candidate configurations and input
variants without training, writing model artifacts, or preparing test data.
AI4TS validates the split previews against the pooled source CSV.
It writes ``estimate.json`` and prints a table, or emits JSON with ``--json``.
The first page contains up to six candidates. Read the result artifact for
the complete estimate without rerunning selection.
Each row shows its estimated seconds per epoch, projected fair share, number of
epochs that fit the share, and configured cap. Outcomes are ``fits`` when
the share covers the cap, ``likely_budget_stopped`` when it covers at least
one epoch, and ``over_budget`` otherwise. Ineligible candidates and probe
errors have no predicted outcome. The total adds the estimates at the cap
for all successful probes. With tuning enabled, the table and
``estimate_scope`` identify the recommended or overridden anchor
configurations estimated before trial sampling.

Both commands divide the remaining budget by the number of remaining
candidate variants. After input preparation, estimate-only projects this
allocation in order using the measured batch costs, the epoch cap, and
epoch-boundary stopping. It assumes no patience stops. Training uses the
live wall clock, so it can pass on different amounts of unused time.
Loader startup and epoch-level work such as best-checkpoint selection can
still affect measured epochs. A later
``select`` can use the estimate directory. Use ``--input_variants targets`` to run
just the target-only variant and ``--input_variants full`` to run just the full
variant. For a newly declared known-future plan, ``--input_variants scheduled``
uses a versioned per-model schedule: DLinear, TEFN, FITS, SegRNN, FiLM and
MixLinear use ``targets_only``; ModernTCN uses ``full`` and keeps
``apply_nonstationary_norm`` on. Other included models retain both variants. The schedule is bound
to the estimate and selection; reuse it and the same configs on resume.
This scheduled path uses frozen overrides, not tuning. The default
and previously saved selections do not change.

``selection.json`` records each candidate's ``stop_reason`` as ``patience``,
``max_epochs``, ``budget``, ``over_budget``, or ``failed``. A completed
epoch cap counts as ``max_epochs`` when it coincides with the time limit.
``still_improving`` flags a budget stop when the best validation epoch was
the last completed epoch or one of the previous two. The CLI prints those
fields beside the estimated and actual seconds per epoch, completed epochs,
and best epoch. Actual seconds per epoch is wall time in ``fit()`` divided by
completed epochs. ``estimate_ratio`` divides that actual time by the estimate
when both are available. For tuning, the candidate row describes the best
trial's stop and epoch timings.

The top-level ``budget`` records the total wall-clock budget, the sum of fit
times in completed receipts (including trials), the wall-clock time charged
to selection, the remaining wall-clock time, and counts by stop reason.
Older or interrupted attempts may have no recorded fit time.
A budget stop while a variant is still improving makes its comparison
inconclusive. The saved ``selection.json`` field ``next_steps`` can include
retry examples. These are historical suggestions, not the envelope's
``next_steps`` or permission to spend more.

``test`` records access before evaluating the frozen selection and both
baselines. It writes ``test.json`` and ``test_forecasts.csv`` with test
errors, skill and seeded paired moving-block bootstrap intervals. The
selected candidate's ``stop_reason`` and ``still_improving`` are copied
into the test report when available. Use ``--block`` as a duration on a regular
plan or as a positive number of
consecutive forecast origins. Test results for other trained candidates are
listed separately, including prediction failures. Use ``--retry`` after an
attempt failed or was interrupted before its metrics were saved. An interrupted
attempt continues only with the same selection, ``--bootstrap`` and
``--block``. After test use, run
``test --exploratory --reason TEXT`` to score the frozen selection again.
Exploratory results are saved under ``.test-attempts/``. Reports and verification
use the confirmatory result.

``verify`` checks the bound source and run artifact hashes and recomputes the
scores from the raw-unit forecast CSVs and source truth. It exits nonzero at
a mismatch. Keep the original source CSV accessible for test and verification.

``show`` reads the saved result receipts. It works without the source CSV and
does not record test access. ``--section summary`` shows the selection, budget
and guidance. Human output can include retry examples.
``validation`` compares macro MAE and RMSE across baselines and candidate input
variants. Older selections may lack validation RMSE. ``cost`` shows seconds per
epoch, epoch counts and stopping reasons. ``test`` shows macro errors, skill
relative to each baseline, and paired 95% intervals for the selected method's
macro MAE minus each baseline's. ``entities`` shows a preview and exports all
per-entity test metrics to the named temporary CSV. Both test views require a
completed test access receipt. Use ``--offset`` to page through rows and
``--json`` for structured results, not a list of retry commands.

``report`` writes the full validation and cost tables, the test comparison
when available, and the list of inconclusive comparisons. The Markdown
cites the source artifacts by path and SHA-256. Save it outside the run
directory. ``report --check`` compares the file to the current artifact-backed
report and exits nonzero on a difference.

``status`` uses recorded progress and the selection lock to distinguish a
running, finished, or interrupted selection. It shows how many candidate
variants are done and remaining, the active or last interrupted candidate
and epoch, time against the budget, and the last recorded candidate error.

With ``--json``, ``select``, ``test``, and ``verify`` emit a single compact
object on stdout, with diagnostics on stderr. Selection includes up to 18
validation rows, including the winner and both baselines, and a bounded
next-step preview. Estimate-only includes up to six candidate rows. Follow
the artifact paths for the full results, or use ``show`` after selection.

Imputation backtests
~~~~~~~~~~~~~~~~~~~~

A ready AI4TS imputation plan binds the source, split and window layout.
Retrospective runs use LOCF, Mean and Lerp. They fill each series within the evaluated split as one line,
whatever the window. Neural models train on the training windows
and use a fixed validation holdout for checkpoint selection. The protocol
ranks candidates by pooled standardized MAE with training-only scale.
Reports show per-feature MAE and RMSE in original units first.

.. code-block:: bash

   pypots-cli backtest imputation select --input source.csv --plan plan.json \
     --candidates SAITS,DLinear,FITS,FiLM --max_epochs 20 --output_dir impute-run
   pypots-cli backtest imputation test --run impute-run
   pypots-cli backtest imputation verify --run impute-run
   pypots-cli backtest imputation show --run impute-run --section validation --json
   pypots-cli backtest imputation report --run impute-run --output imputation.md

Use ``--holdout_pattern blocks --block_length N`` to withhold contiguous
observed values within each entity and feature. The point rate defaults to
the plan's rate and can be changed with ``--holdout_rate``. Natural gaps and
window padding are counted separately. Use ``--retry`` after a failure before
metrics, or ``--exploratory --reason TEXT`` after test use. Use ``--configs``
with a JSON or YAML mapping from model names to constructor overrides.

Use ``--context causal --delay N`` on selection for imputation at the time of
the gap. For each evaluated row, a query ends at that row. Readings newer
than the row minus the reporting delay and all held-out readings for the
evaluated split are masked. The delay defaults to zero rows. The Mean
baseline uses the training feature means. Causal runs exclude Lerp because
it needs a later anchor. Neural candidates retain their published training
masks. The report counts evaluation queries and records the exclusions.
Test uses the context and delay from the selection receipt.

Use ``--bootstrap N --block B`` on selection to request paired 95% intervals
for normalized MAE per feature and across features. Blocks are drawn across
the common time grid for every candidate and entity. Without ``--block``, the
block is the larger of the window length and the cube root of the test span,
recorded in ``block_rule``. Without timestamps, blocks count rows only after a
chronological or row-order split, and several entities are refused. At least 20
complete blocks must fit in the evaluated span. Test and verification use the recorded selection
settings in both imputation contexts.

Sample classification and clustering backtests
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Supply a JSON source manifest with ``values`` pointing to a NumPy NPY array
of shape ``(sample, time, feature)``. Use NaN for missing measurements.
The manifest accepts ``labels``, ``sample_ids``, ``entities``, and an existing
``split`` containing ``train`` and ``test``. Each supplied column has one
entry per sample. Classification requires labels. The plan preserves
a supplied train/test split and derives validation from train. Without
a supplied split, the plan partitions by entity.

.. code-block:: bash

   pypots-cli backtest classification plan --input samples.json --output sample-plan.json
   pypots-cli backtest classification select --input samples.json --plan sample-plan.json \
     --candidates BRITS,SAITS,TS2Vec-LR --output_dir classification-run
   pypots-cli backtest classification test --run classification-run
   pypots-cli backtest classification verify --run classification-run

Write the values in their own units. Every candidate reads inputs scaled by the
training mean and standard deviation of each feature. The report names each
candidate whose training the budget cut short, and says whether it was still
improving; ``candidate_details`` records it as ``budget_stopped``. Imputation
and anomaly detection reports do the same.

Clustering supports CRLI, VaDER, and TS2Vec-KMeans. For clustering without
labels, give ``--n_clusters`` to ``backtest clustering plan``. The run
reports per-candidate silhouette without selecting a winner. Both tasks
provide ``show`` and ``report``. Stored CSV predictions use plan class
order for classification codes and class probabilities. Verification
recomputes scores from the source and frozen tables.

Classification intervals resample the declared ``entities`` with replacement.
With no entities, declare ``--independent-samples`` on selection only if the
samples are independent. ``--bootstrap N`` sets the replicate count for paired
95% accuracy and macro-F1 intervals. With neither declaration the report gives
point estimates and states that the dependence structure was unspecified. The
same holds when the test has fewer than 20 entities or independent samples.

Python integration
------------------

Use ``pypots.cli.utils.get_model_class(task, name)`` to resolve a model and
``build_training_config(...)`` from the same module to compose the configuration
consumed by ``pypots-cli train``. The integration supplies its own training data,
validation data, model parameters and training limits.

``pypots.data.saving.h5.save_bound_predictions(predictions, output_path, input_path)``
writes the model outputs and carries the input fingerprint and binding metadata.
``validate_bound_predictions(prediction_path, input_path)`` checks those fields
and validates the recorded HDF5 metadata. Legacy HDF5 files without provenance
are supported. Use a task evaluator for numerical scoring.

Anomaly detection backtests
---------------------------

Provide an AI4TS anomaly source manifest with per-entity training and scoring
arrays and a SHA-256 for each file. Point labels use chronological validation
and test segments. Single-anomaly data split by series. Unlabelled sources
produce per-entity ranks and optional expected-rate flags.

Each candidate trains one detector on the windows of all entities that have the
same number of features, with values scaled by each entity's own training rows.
Give these features the same meaning and order in every entity. Use
``--detector-per-entity`` when the entities behave differently and each has
enough training rows for a detector of its own. For single-anomaly data, each
series always trains its own detector.

.. code-block:: bash

   pypots-cli backtest anomaly select --input source.json --output_dir detect-run \
       --candidates DLinear,SAITS --max_epochs 10
   pypots-cli backtest anomaly test --run detect-run
   pypots-cli backtest anomaly verify --run detect-run
   pypots-cli backtest anomaly show --run detect-run --section validation --json
   pypots-cli backtest anomaly report --run detect-run --output anomaly.md

Use ``--threshold_quantile`` to calibrate point flags on validation scores, or
use the default threshold that maximizes validation point F1. Point-labelled
reports include composite F1, which combines point precision with event recall.
Validation point PR-AUC still drives selection. For unlabelled data,
``--anomaly_rate`` flags the stated fraction per entity. Run the
AgenticTSA ``detect`` workflow to include both robust baselines and optional
statistical detectors.

For point-labelled intervals, add a ``time_grid`` to every entity in the source
manifest. Use either ``{"timestamps": [...]}`` in train, validation and test row
order or ``{"cadence_seconds": 3600, "start": "2024-01-01T00:00:00Z"}`` starting at
the first training row. Optional ``train_truth`` uses the same array reference
format as ``val_truth``. With independent entities and no shared clock, declare
``--independent-entities`` on selection. Use ``--bootstrap N`` for the replicate
count and ``--block B`` for duration or steps. Without ``--block``, the block is
the larger of the longest labelled pretest event and the cube root of the test
span. Planning requires 20 complete blocks and a declared block at least as long
as the longest labelled pretest event. Single-anomaly evaluation resamples entire test
series, and gives no interval for fewer than 20. Point-labelled runs without either declaration give point estimates.

Other commands
--------------

* ``data load`` prepares a named benchmark dataset. ``data convert`` and
  ``data split`` handle supported file formats and H5 partitions. Inspect their
  options with ``pypots-cli data --help``. In ``data list --json``, each
  ``data.datasets`` row names a dataset and indicates callable loader
  availability with ``h5_loader``. Loading can still fail. For load and split,
  use ``data.output_dir`` and the actual H5 artifacts with split roles and
  sample counts when known. Split reports its shuffle seed. Only standard-v1
  load reports its masking seed and writes scaler and reference files.
  Convert reports the destination ``data.format`` and actual written path,
  including any NumPy suffix. Use trusted pickle inputs only. Conversion
  does not establish source lineage.
* ``benchmark --config comparison.yaml`` compares several configured models.
  For model selection, point its ``data.test_set`` at the comparison
  validation set and evaluate the selected model separately on the test set.
* ``tune --config tuning.yaml`` searches a configured hyperparameter space
  with Optuna and a validation set.
* ``env``, ``dev``, and ``doc`` cover environment setup and project
  maintenance. Use the corresponding ``--help`` for available operations.
