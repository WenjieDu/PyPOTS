.. _hyperparameter-tuning:

Hyperparameter tuning
=====================

Choose a search space for the model, task, and training budget. The ranges
below are general starting points. Use the model's parameter documentation
and the input dimensions to decide which values to try.

Common parameters
-----------------

.. list-table::
   :header-rows: 1
   :widths: 17 19 17 47

   * - Parameter
     - Suggested range
     - Scale and type
     - Effect
   * - ``lr``
     - ``1e-4`` to ``1e-2``
     - Log, float
     - A larger learning rate takes bigger optimizer steps and can make training unstable.
   * - ``dropout``
     - ``0.0`` to ``0.3``
     - Linear, float
     - Higher dropout masks more activations during training and can reduce overfitting.
   * - ``d_model``
     - ``32`` to ``256`` (32, 64, 128, 256)
     - Log-spaced, categorical
     - A wider hidden representation increases capacity and compute.
   * - ``d_ffn``
     - ``64`` to ``1024`` (64, 128, 256, 512, 1024)
     - Log-spaced, categorical
     - A wider feed-forward layer can learn more complex transformations at greater cost.
   * - ``n_layers``
     - ``1`` to ``4``
     - Linear, int
     - More layers add depth and increase the cost of each update.
   * - ``n_heads``
     - ``1`` to ``8`` (1, 2, 4, 8)
     - Log-spaced, categorical
     - More attention heads let the model learn more attention patterns and may narrow each head at a fixed width.
   * - ``batch_size``
     - ``8`` to ``128`` (8, 16, 32, 64, 128)
     - Log-spaced, categorical
     - A larger batch uses more memory and averages gradients over more samples per update.
   * - ``epochs``
     - ``10`` to ``100``
     - Linear, int
     - More epochs allow more passes over the training set, with more training cost and potential overfitting.
   * - ``patience``
     - ``3`` to ``15``
     - Linear, int
     - Higher patience allows more epochs without improvement before early stopping.

Several models expose separate attention dropout through ``attn_dropout``.
Start with 0.0 to 0.3 (linear, float) to vary regularization of attention
weights. For models with ``ORT_weight`` and ``MIT_weight``, start with both
at 1 and vary one from 0.1 to 2 (log, float) to shift the balance between
observed-value reconstruction and masked-value imputation.

Compatibility checks
--------------------

Each trial must satisfy the model's constraints. When the ranges of two
parameters depend on each other, fix one and filter the other's choices
before running the search.

* **Attention widths.** In LIFTS, ETSformer, and FEDformer's Fourier attention,
  ``d_model`` must be divisible by ``n_heads``. LIFTS also requires an even
  width per head. For models with explicit ``d_k`` and ``d_v``, start
  with positive widths of ``d_model // n_heads`` when the dimensions divide
  evenly and check the model's constructor before varying them.
* **Patches.** PatchTST extracts patches from the input after adding one
  stride of right padding. The stride must be positive and the window
  must fit the padded sequence. For an initial search, cap the patch
  size at the unpadded input length and keep the stride at or below
  the patch size to avoid gaps.
* **Segments and horizon.** In SegRNN, use a positive ``seg_len`` that
  divides the history length exactly. For forecasting it must also divide
  ``n_pred_steps``. Select divisors common to both lengths before sampling.
  Keep ``d_model`` even for the two equal-width embedding components.
* **Spectral choices.** TimesNet's ``top_k`` cannot exceed the number of
  non-DC bins, which is half the length of the sequence passed to its FFT
  rounded down. In forecasting, this sequence includes the prediction horizon.
* **Training limits.** When early stopping is enabled, ``patience`` must
  be at most the training epochs. If using ``max_epochs`` in Python, keep
  patience within that cap.

Define a search space
---------------------

Use ``type: int`` or ``type: float`` with ``low`` and ``high``. Set
``log: true`` for positive log-scaled numeric intervals. Use
``type: categorical`` with an explicit ``choices`` list for discrete
settings, including the log-spaced choices above.

The example searches learning rate, dropout, width, and depth on an
imputation task. The datasets have 24 time steps and 8 features. Adjust the fixed
constructor arguments and data fields for the model and task you use.

.. code-block:: python

   from pypots.hpo import optimize

   result = optimize(
       "SAITS",
       task="imputation",
       train_set="train.h5",
       val_set="validation.h5",
       fixed_params={
           "n_steps": 24, "n_features": 8, "d_model": 64, "n_heads": 4,
           "d_k": 16, "d_v": 16, "batch_size": 32,
           "epochs": 30, "patience": 5,
       },
       search_space={
           "lr": {"type": "float", "low": 1e-4, "high": 1e-2, "log": True},
           "dropout": {"type": "float", "low": 0.0, "high": 0.3},
           "d_ffn": {"type": "categorical", "choices": [64, 128, 256]},
           "n_layers": {"type": "int", "low": 1, "high": 4},
       },
       n_trials=20,
   )

Put the equivalent configuration in ``tuning.yaml`` for
``pypots-cli hpo --config tuning.yaml``.

.. code-block:: yaml

   task: imputation
   model:
     name: SAITS
     n_steps: 24
     n_features: 8
     d_model: 64
     n_heads: 4
     d_k: 16
     d_v: 16
   training:
     batch_size: 32
     epochs: 30
     patience: 5
   search_space:
     lr: {type: float, low: 1.0e-4, high: 1.0e-2, log: true}
     dropout: {type: float, low: 0.0, high: 0.3}
     d_ffn: {type: categorical, choices: [64, 128, 256]}
     n_layers: {type: int, low: 1, high: 4}
   data:
     train_set: train.h5
     val_set: validation.h5
   tuner:
     n_trials: 20

Supply the training and validation fields required by the model. In this
example, training uses ``X``, and validation uses artificially masked
``X`` and its ground truth ``X_ori``. Fit trials on training data, select
hyperparameters using validation data only, and reserve the test data
for the final evaluation. For the Python API, see the
:doc:`quick-start tutorial <tutorials>`.
