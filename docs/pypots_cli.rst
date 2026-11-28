pypots-cli Guidance
===================

This guide uses local time-series imputation to show how to prepare model
inputs, generate a config, train, predict, and score saved predictions.
Start with an installed PyPOTS environment. See :doc:`install` for setup.

Check the installation
----------------------

Use ``info`` to see the installed PyPOTS version and available devices.
Each command and subgroup has its own ``--help``.

.. code-block:: bash

   pypots-cli info
   pypots-cli --help
   pypots-cli data prepare --help

Choose and inspect a model
--------------------------

``model list`` lists available model classes. ``model describe`` shows the
constructor arguments and defaults. ``model profile`` reads the packaged
capability record for a covered task and model, including data assumptions.
Use ``model inspect --path CHECKPOINT.pypots`` for a saved checkpoint.

.. code-block:: bash

   pypots-cli model list --task imputation
   pypots-cli model describe --task imputation --name SAITS

.. _pypots-cli-model-profiles:

Model capability profiles
~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``model profile`` to list the covered imputation models or query the
declared capabilities of SAITS. Both queries read packaged metadata without
loading the model. Omit ``--json`` for indented output.

.. code-block:: bash

   pypots-cli model profile --task imputation --json
   pypots-cli model profile --task imputation --name SAITS --json

The Python API exposes the same records.

.. code-block:: python

   from pypots.model_profiles import get_model_profile, list_profiles

   coverage = list_profiles(task="imputation")
   saits = get_model_profile("imputation", "SAITS")

The SAITS profile describes an input tensor of shape
``[samples, steps, features]`` with a configured ``n_steps`` and NaN support.
SAITS uses the order of observations as time and retains observed values in
the imputed output. For irregular data, using record order means that unequal
physical intervals are treated as equal steps. Check the time basis,
missingness, and limitations fields before selecting a model. The SAITS
record marks padding and entirely empty windows as ``unknown``.

Profile coverage is partial and specific to a task and model.
``not_profiled`` signals missing coverage. Individual claims can be
``supported``, ``unsupported``, or ``unknown``. Each claim carries an evidence
level and source references. For reproducibility, retain the task, model,
package version, profile hash, and evidence state with the run. A
``current`` evidence state confirms matching source bytes. Queries report the
runtime environment as ``installed_not_probed``.

The profile command returns exit code 0 for current evidence, 2 for missing,
stale, or unavailable evidence, and 1 for invalid input or malformed data.
JSON mode emits one object, including ordinary errors.

For saved weights, check feature identity and order, frequency or observation
basis, preprocessing, and the distribution assumption on the new data.
The packaged profile supports that assessment. Runtime behavior and model
quality are verified on the actual task.

Profiles are versioned JSON files shipped with PyPOTS. For example, the SAITS
record lives at ``pypots/model_profiles/imputation/SAITS.json``. Records include
inputs, time semantics, missingness, outputs, limitations, and claims linked to
source evidence. When a cited implementation changes, review each affected
claim before refreshing its source hash.

Composable neural network blocks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``block list`` for block names and applicable tasks and ``block describe``
for a block's constructor parameters, input order, output shape, and mask
requirements. These queries load only catalog metadata. A task filter with
no matches returns an empty list in JSON mode. An unknown block name exits
with code 1 and includes suggested names in the error.

.. code-block:: bash

   pypots-cli block list --task forecasting --json
   pypots-cli block describe saits_embedding --json

The Python API can infer a block's output shape before building it. For
example, the SAITS embedding projects values and an observation mask of
shape ``[3, 7, 5]`` to shape ``[3, 7, 8]``.

.. code-block:: python

   from pypots.nn.blocks import infer_output_shape

   shape = infer_output_shape("saits_embedding", {"B": 3, "T": 7, "F": 5, "D": 8}, {})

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

You can also pass a ready AI4TS ingestion plan. Use the exact CSV that the plan
describes and select its split explicitly. PyPOTS checks any model profile
named by the plan before writing the H5 data.

.. code-block:: bash

   pypots-cli data prepare --input source.csv --plan intake/plan.json \
     --set_type train --output train.h5

For transformed inputs, pass the resulting ``data.csv`` and the matching
``--reshape-result`` or ``--temporal-result`` to the AI4TS plan creator.
See the AI4TS guides for
`long-to-wide ingestion <https://github.com/WenjieDu/ai4ts/blob/main/docs/long-format-ingestion.md>`_
and
`temporal preprocessing <https://github.com/WenjieDu/ai4ts/blob/main/docs/temporal-preprocessing.md>`_.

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

For a short CPU run, edit these two fields inside the existing ``training``
section in ``config.yaml``. Keep the other generated fields. For SAITS,
``patience`` must be smaller than ``epochs``.

.. code-block:: yaml

   training:
     epochs: 2
     patience: 1

Run training with the edited config. This example saves a checkpoint under
``artifacts``.

.. code-block:: bash

   pypots-cli train --config config.yaml --device cpu --saving_path artifacts

Predict and export
------------------

Set ``CHECKPOINT`` to the saved ``.pypots`` file reported during training.
Use the same model configuration to load it. ``--output`` saves task results
as H5.

.. code-block:: bash

   CHECKPOINT="path/to/saved-model.pypots"
   pypots-cli predict --config config.yaml --model_path "$CHECKPOINT" \
     --test_set prepared/test.h5 --device cpu --output predictions.h5

Keep predictions paired with their prepared input. For imputation CSV export,
predict on the complete matching source prepared with ``--set_type full``.
Pass those predictions, the full-source window registry, and the original CSV
to ``data reconstruct --source_csv``. The export fills natural gaps while
preserving observed values and source order.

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

Other commands
--------------

* ``data load`` prepares a named benchmark dataset. ``data convert`` and
  ``data split`` handle supported file formats and H5 partitions. Inspect their
  options with ``pypots-cli data --help``.
* ``benchmark --config comparison.yaml`` compares several configured models.
  For model selection, point its ``data.test_set`` at the comparison
  validation set and evaluate the selected model separately on the test set.
* ``tune --config tuning.yaml`` searches a configured hyperparameter space
  with Optuna and a validation set.
* ``env``, ``dev``, and ``doc`` cover environment setup and project
  maintenance. Use the corresponding ``--help`` for available operations.
