.. _hyperparameter-tuning:

Hyperparameter tuning
=====================

Choose a search space for the model, task, and training budget. The ranges
below are general starting points. Use the model's parameter documentation
and the input dimensions to decide which values to try.

Tuning and decision parameters
------------------------------

A parameter belongs in the search space when all three criteria hold.

#. Every candidate produces a valid model with the same data, task, and
   output contract.
#. The parameter mainly changes capacity, regularization, or optimization
   within the chosen design. Validation data can show which value works best.
#. Data properties, task requirements, deployment limits, and reproduction
   goals leave the value open.

Fix decision parameters before searching. These include architecture
variants such as the covariance kernel, task and output choices such as the
point estimator, data-dependent choices such as channel independence or
normalization, and training or inference modes such as fine-tuning strategy.
The model's parameter descriptions identify these decisions and give the
conditions for choosing them. Put the selected settings in Python's
``fixed_params`` or in the CLI configuration's ``model`` or ``training`` section.

When a data property is uncertain, compare a small set of deliberately
chosen alternatives on the same validation split and metric. Then hold
the chosen decision fixed during the hyperparameter search. Time-scale
settings such as patch sizes, segment lengths, and moving-average windows
are the most common case: choose them from the series' periodicity when it
is known, and otherwise compare a few candidates on validation data.

These labels are guidance, not restrictions. PyPOTS accepts any constructor
parameter in a search space, including decision parameters, so a decision
can be searched when that is the intended experiment. Keep each candidate
within the constraints below, and report the decision as part of the
selected configuration.

Common parameters
-----------------

Use the suggested ranges for parameters that are active in the fixed
model and remain open after applying the criteria above.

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

.. _window-normalization:

Window normalization
--------------------

``apply_nonstationary_norm=True`` removes the mean and standard deviation of
each feature in each input window before the network, and restores them in the
output. The statistics come from the values the model may see. This is a general
technique (RevIN :cite:`kim2022revin`, Non-stationary Transformer
:cite:`liu2022nonstationary`), not part of the models that adopt it. It helps
most when the samples have different levels or scales. It can hurt when the level
itself is informative, for example when an anomaly shifts a whole window.

The neural network models for imputation, forecasting and anomaly detection have
the option, except the seven below, and it is ``False`` by default in all of
them. For a fair comparison, turn it on for all models or for none. Otherwise the
result partly compares which model normalizes. These models do not have it:

* NonstationaryTransformer, RevIN_SCINet, MOMENT, TimeLLM, GPT4TS and TS-ICL
  always normalize, because it is part of the method or of its pretraining.
* LIFTS never normalizes. Its training hides values inside the network and
  predicts each step from the earlier ones, so statistics of the whole window
  would reveal what it must predict.

Compare models by the error of their predictions, not by the training loss or the
validation metric in their logs. With the option on, some models compute these on
the normalized scale and others on the original scale, while TSLANet pretraining
measures error in patch embedding space.

``recommend`` and the backtests follow the authors of each model instead. They
turn the option on for FITS, FiLM, Koopa, ModernTCN, PatchTST, TEFN, TimeMixer,
TimeMixerPP, TimesNet and TSLANet, and leave it off for the others. Override it
in the model configuration to compare the architectures alone.

Classification and clustering models do not have the option, since the level of
a series can distinguish its class.

Compatibility checks
--------------------

Each trial must satisfy the model's constraints. Use the fixed decisions
to restrict every tunable parameter to valid candidates. When two tunable
parameters depend on each other, fix one and filter the other's choices
or evaluate feasible pairs as separate fixed configurations.

* **Attention widths.** In LIFTS, ETSformer, and FEDformer's Fourier attention,
  ``d_model`` must be divisible by ``n_heads``. LIFTS also requires an even
  width per head. For models with explicit ``d_k`` and ``d_v``, start
  with positive widths of ``d_model // n_heads`` when the dimensions divide
  evenly and check the model's constructor before varying them.
* **StemGNN graph.** Each variable is a node. A shared affine map combines
  its value and observation mask. The last GRU state of each series supplies
  the query and key for one graph per batch (Section 4.2). Set ``d_model``
  for the hidden width. A single series has no edges and keeps its temporal
  signal. Retrain checkpoints that used hidden channels as nodes.
* **FEDformer decomposition.** Set ``moving_avg_window_size`` to a positive
  integer for one moving average or to ``[7, 12, 14, 24, 48]`` for the mixture
  in Appendix E.5. For imputation and anomaly detection, ``recommend``
  keeps every listed size up to the input length. Below seven steps it
  falls back to a single odd window.
  Each decomposition learns its own softmax weights for
  each input value (Eq. 8). The averages repeat the endpoints, with one extra
  step on the right for even windows. Restore a checkpoint with the same
  window sizes in the same order.
* **Patches.** PatchTST extracts patches from the input after adding one
  stride of right padding. The stride must be positive and the window
  must fit the padded sequence. Set the patch size for the temporal scale
  to represent and keep the stride at or below the patch size to avoid gaps.
* **Segments and horizon.** In SegRNN, use a positive ``seg_len`` that
  divides the history length exactly. For forecasting it must also divide
  ``n_pred_steps``. Fix a segment length that satisfies both lengths.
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

The example fixes SAITS's diagonal attention mask so a step cannot attend
to itself. It searches learning rate, dropout, width, and depth. The data
have 24 time steps and 8 features. Adjust the fixed settings and data fields
for the model and task you use.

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
           "epochs": 30, "patience": 5, "diagonal_attention_mask": True,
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
``pypots-cli hpo --config tuning.yaml``. The alias ``tune`` is deprecated.

With ``--json`` and ``payloads: 1``, check the full envelope outcome or
verified detail. There is no stage. Keep every row in ``data.trials``,
including its status, metric and duration in seconds when available.
Use ``data.direction`` and match ``data.best_trial_number`` by trial number
to a ``COMPLETE`` row. Join its sampled parameters to the fixed config.
By kind, read ``integer`` for int, ``number`` for float or decode
``value_json`` once for a categorical choice. Preserve the value's type.
Retrain explicitly for a checkpoint. A search with no completed trial fails.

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
     diagonal_attention_mask: true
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
