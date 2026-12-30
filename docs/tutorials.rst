Quick-Start Tutorials
=====================

.. image:: https://pypots.com/figs/pypots_logos/BrewPOTS/logo_FFBG.svg
   :width: 160
   :alt: BrewPOTS logo
   :align: right
   :target: https://github.com/WenjieDu/BrewPOTS

Explore `BrewPOTS <https://github.com/WenjieDu/BrewPOTS>`__ for detailed PyPOTS
tutorials and notebooks, or start with the
`Google Colab tutorial <https://colab.research.google.com/drive/1HEFjylEy05-r47jRy0H9jiS_WhD0UWmQ>`__.

For a comprehensive hands-on introduction, explore our
`KDD 2026 Tutorial: End-to-End Learning for Partially-Observed Time Series with PyPOTS <https://pypots.com/events/KDD2026Tutorial/>`__.

Quick start with synthetic data
-------------------------------

This self-contained SAITS imputation example uses synthetic data and requires no dataset download.
Inputs have shape ``(n_samples, n_steps, n_features)``, with missing values represented by NaN.

.. code-block:: python

   import numpy as np
   from pypots.imputation import SAITS

   # Generate synthetic time series with missing values
   rng = np.random.default_rng(42)
   X = rng.normal(size=(16, 24, 8)).astype(np.float32)
   X[rng.random(X.shape) < 0.1] = np.nan
   train_X, test_X = X[:12], X[12:]

   # Initialize a SAITS imputation model
   model = SAITS(
       n_steps=24, n_features=8,
       n_layers=2, d_model=64, n_heads=4,
       d_k=16, d_v=16, d_ffn=128,
       epochs=2, device="cpu",
   )
   # Train the model
   model.fit({"X": train_X})

   # Impute the test set
   imputed_X = model.impute({"X": test_X})
   print(imputed_X.shape)  # (4, 24, 8)

Hyperparameter optimization from Python
---------------------------------------

``pypots.hpo.optimize()`` accepts the same in-memory dictionaries and HDF5 paths
as the model's ``fit()`` method. Use the ``pypots-cli hpo`` command's
``search_space`` schema to define integer, float, and categorical parameters.
The ``HPOResult`` includes the best validation metric, sampled parameters, and
each trial's status and duration. See :ref:`hyperparameter-tuning` for
suggested ranges, model constraints, and a YAML example. See
`issue #1004 <https://github.com/WenjieDu/PyPOTS/issues/1004>`__.

.. code-block:: python

   import numpy as np
   from pypots import hpo

   rng = np.random.default_rng(7)
   X_ori = rng.normal(size=(16, 8, 3)).astype(np.float32)
   X = X_ori.copy()
   X[:, 0, 0] = np.nan

   result = hpo.optimize(
       "SAITS",
       task="imputation",
       train_set={"X": X[:12]},
       val_set={"X": X[12:], "X_ori": X_ori[12:]},
       search_space={
           "n_layers": {"type": "categorical", "choices": [1, 2]},
           "lr": {"type": "float", "low": 1e-4, "high": 1e-2, "log": True},
       },
       fixed_params={
           "n_steps": 8, "n_features": 3, "d_model": 8, "n_heads": 1,
           "d_k": 8, "d_v": 8, "d_ffn": 16, "batch_size": 12,
       },
       n_trials=2,
       timeout=30,
       max_epochs=1,
       seed=7,
       refit=True,
   )
   print(result.best_params, result.best_metric)

``max_epochs`` caps the epochs for each trial and refit. For models that accept
``training_time_limit``, set it in ``fixed_params`` to cap each fit in seconds.
``timeout`` sets the total wall-clock budget, including refit. When time runs
out, the result retains completed trials and
``result.model`` is ``None`` if the refit did not finish. The POSIX main thread
can interrupt active Python training with an available interval timer.
Elsewhere the deadline is checked at fit boundaries, with model training
time limits applied where supported. Model imports and native operations can
delay deadline checks.

To use Optuna's percentile pruning rule, pass
``pruner={"name": "PercentilePruner", "percentile": 25.0}`` to
``hpo.optimize()``. The percentile is required and ranges from 0 to 100
inclusive. The equivalent YAML configuration for ``pypots-cli hpo`` is

.. code-block:: yaml

   tuner:
     pruner:
       name: PercentilePruner
       percentile: 25.0

The former ``pypots-cli tune`` command remains available as a deprecated alias.
In generation 1 JSON check the full envelope outcome or verified detail.
There is no training stage. Match ``data.best_trial_number`` to the completed
trial by number, combine its parameters with the fixed config and train again.
Look for usable written model artifacts before predicting.

Probe fixed TS2Vec representations
----------------------------------

``pypots.utils.probe.fit_linear_probe`` selects the regularization strength
of an L2 logistic regression. Median imputation and standardization are fit
on the training features, or within each training fold when using ``cv=``.
The default grid has 15 values from ``1e-6`` to ``1e3``. A warning suggests
extending the grid when the selected value lies at either endpoint.

.. code-block:: python

   import numpy as np
   from pypots.representation import TS2Vec
   from pypots.utils.probe import fit_linear_probe
   from pypots.utils.random import set_random_seed

   set_random_seed(7)
   rng = np.random.default_rng(7)
   y = np.tile([0, 1], 18)
   X = rng.normal(size=(len(y), 8, 3)).astype(np.float32)
   X[:, :, 0] += 2 * y[:, None]
   X[:, 0, 1] = np.nan

   encoder = TS2Vec(
       n_steps=8, n_features=3, n_output_dims=8, d_hidden=8,
       n_layers=1, batch_size=12, epochs=1, device="cpu",
   )
   encoder.fit({"X": X[:24]})
   z_train = encoder.represent({"X": X[:24]}, encoding_window="full_series")
   z_val = encoder.represent({"X": X[24:30]}, encoding_window="full_series")
   z_test = encoder.represent({"X": X[30:]}, encoding_window="full_series")
   probe, receipt = fit_linear_probe(
       z_train, y[:24], z_val, y[24:30], X_test=z_test, y_test=y[30:],
   )
   print(receipt.selected_c, receipt.metric, receipt.test_score)

The default selection metric is AUROC for binary labels and balanced accuracy
for multiclass labels. Pass ``cv=3`` to select on stratified training folds.
Any supplied test data are scored once after selection.

Real-world example: PhysioNet2012
---------------------------------

This example demonstrates training, validation, testing, and imputation evaluation.
The ecosystem libraries automatically download and preprocess the dataset.

.. code-block:: python

   import numpy as np
   from pygrinder import calc_missing_rate
   from benchpots.datasets import preprocess_physionet2012
   data = preprocess_physionet2012(subset='set-a',rate=0.1) # Our ecosystem libs will automatically download and extract it
   train_X, val_X, test_X = data["train_X"], data["val_X"], data["test_X"]
   print(train_X.shape)  # (n_samples, n_steps, n_features)
   print(val_X.shape)  # samples (n_samples) in train set and val set are different, but they have the same sequence len (n_steps) and feature dim (n_features)
   print(f"We have {calc_missing_rate(train_X):.1%} values missing in train_X")
   train_set = {"X": train_X}  # in training set, simply put the incomplete time series into it
   val_set = {
       "X": val_X,
       "X_ori": data["val_X_ori"],  # in validation set, we need ground truth for evaluation and picking the best model checkpoint
   }
   test_set = {"X": test_X}  # in test set, only give the testing incomplete time series for model to impute
   test_X_ori = data["test_X_ori"]  # test_X_ori bears ground truth for evaluation
   indicating_mask = np.isnan(test_X) ^ np.isnan(test_X_ori)  # mask indicates the values that are missing in X but not in X_ori, i.e. where the gt values are

   from pypots.imputation import SAITS  # import the model you want to use
   from pypots.nn.functional import calc_mae
   saits = SAITS(n_steps=train_X.shape[1], n_features=train_X.shape[2], n_layers=2, d_model=256, n_heads=4, d_k=64, d_v=64, d_ffn=128, dropout=0.1, epochs=5)
   saits.fit(train_set, val_set)  # train the model on the dataset
   imputation = saits.impute(test_set)  # impute the originally-missing values and artificially-missing values
   mae = calc_mae(imputation, np.nan_to_num(test_X_ori), indicating_mask)  # calculate mean absolute error on the ground truth (artificially-missing values)
   saits.save("save_it_here/saits_physionet2012.pypots")  # save the model for future use
   saits.load("save_it_here/saits_physionet2012.pypots")  # reload the serialized model file for following imputation or training

Checkpoint security and migration
---------------------------------

New ``.pypots`` files use safetensors with JSON metadata. Use
``model.save(path)`` and ``model.load(path)`` with an existing model, or
``pypots.load_model(path, device="cpu")`` to restore a supported model
from its artifact. The :doc:`model_artifact` guide covers inspection,
compatibility information, CLI prediction, and pretrained requirements.

PyPOTS refuses legacy PyTorch checkpoints by default. After verifying a
legacy file's provenance, migrate it to a new path.

.. code-block:: python

   model.load("trusted_old_checkpoint.pypots", trusted_legacy=True)
   model.save("new_checkpoint.pypots")
   model.load("new_checkpoint.pypots")

The legacy opt-in can execute code; never enable it for an untrusted file.
CLI inspection and prediction provide an equivalent ``--trusted-legacy``
flag for their legacy-file paths. Keep a copy of the legacy file if you
need compatibility with an older PyPOTS release. Portable artifacts store
weights and descriptive metadata for inference or fresh training.

Explore PyPOTS by Task
----------------------

.. list-table::
   :widths: 20 35 45
   :header-rows: 1

   * - Task
     - What it does
     - Resources
   * - Imputation
     - Estimate missing observations
     - `Examples <https://github.com/WenjieDu/PyPOTS/tree/main/examples/imputation>`__ · :doc:`API <pypots.imputation>`
   * - Forecasting
     - Predict future values
     - `Examples <https://github.com/WenjieDu/PyPOTS/tree/main/examples/forecasting>`__ · :doc:`API <pypots.forecasting>`
   * - Classification
     - Assign labels to time series
     - `Examples <https://github.com/WenjieDu/PyPOTS/tree/main/examples/classification>`__ · :doc:`API <pypots.classification>`
   * - Clustering
     - Discover groups of similar time series
     - `Examples <https://github.com/WenjieDu/PyPOTS/tree/main/examples/clustering>`__ · :doc:`API <pypots.clustering>`
   * - Anomaly detection
     - Identify abnormal observations or patterns
     - `Examples <https://github.com/WenjieDu/PyPOTS/tree/main/examples/anomaly_detection>`__ · :doc:`API <pypots.anomaly_detection>`
   * - Representation learning
     - Learn latent representations of time series
     - `Examples <https://github.com/WenjieDu/PyPOTS/tree/main/examples/representation>`__ · :doc:`API <pypots.representation>`

See :doc:`install` for setup and :doc:`distributed` for distributed training.
