Visualization
=============

PyPOTS plotting utilities return a Matplotlib figure. For utilities that
draw one panel, pass an existing ``ax`` to compose it in a larger figure.
For a group of panels, pass ``axes`` as an axes array or sequence in the
documented order. These utilities do not display figures or change global
plotting settings. Use ``matplotlib.pyplot.show()`` to display a figure
interactively.

Plotting style
--------------

Plots use ``style="pypots"`` by default. The style follows one color rule:
real data is drawn in ink, model output in blue, and uncertainty as a light
wash of the estimate's own color.

* **Ink and chrome.** Near-black lines for observed values and ground truth;
  ground truth that continues past the history is dashed. Axes keep only the
  baseline, with hairline horizontal grid lines, left-aligned titles and muted
  tick labels. Legends are frameless and sit below the panels, one entry per
  label.
* **Model output.** Forecasts, imputations and anomaly scores use blue
  (``#2a78d6``). Prediction and sample-quantile intervals use the same blue at
  low opacity.
* **Categorical slots.** Comparisons of several imputers and cluster colors use
  a fixed eight-slot order (blue, orange, aqua, yellow, magenta, green, violet,
  red). The order was checked so neighbouring slots stay distinguishable under
  the common color-vision deficiencies. A cluster keeps its color across
  panels.
* **Anomalies.** True anomalies shade the whole panel in a light red wash.
  Predicted anomalies are an opaque amber strip along the baseline, so the
  two stay distinguishable where they overlap.
* **Heatmaps.** Attention and missing-rate heatmaps use one blue ramp from
  near-white to dark blue, without grid lines or frames. Small co-missingness
  matrices print their values in the cells.
* **Density.** Point markers appear only on series of 16 steps or fewer. A
  forecast starts from the last history step, and a light band marks the
  forecast horizon.

Typography uses the first installed family among Inter, Helvetica Neue,
Helvetica, Arial and Liberation Sans, and falls back to DejaVu Sans.

Pass ``style=None`` to inherit the current Matplotlib rc settings. Semantic
colors stay fixed in both modes, so the meaning of a color does not change
between figures. Neither mode changes global rc settings.

Existing data and model plots
-----------------------------

``plot_missingness`` takes a 2D or 3D observation mask, with 1 for observed
values. The arrival panel uses zero-based step indices by default.
``min_step`` and ``max_step`` bound the observed-length histogram, which
defaults to a range of zero to the number of steps. To supply custom arrival
coordinates, pass ``time`` independently.

``plot_clusters`` combines the member traces into one figure with one panel
per cluster and variable pair. ``plot_cluster_means`` uses one panel per
variable and overlays cluster means with their 95% confidence intervals as bands.
``plot_attention`` labels about a dozen time steps per axis and adds a colorbar.

The legacy ``pypots.utils.visual.data.plot_data`` helper creates its own
figure and returns ``None``.

Classification
--------------

Pass class labels or the result of a classifier's ``predict()`` call to
``plot_confusion_matrix``. Rows are true classes and columns are predicted
classes. By default the cells show counts. Use ``normalize="true"`` to
compare error rates across classes of different sizes, ``"pred"`` to
normalize each column, or ``"all"`` to divide by the total sample count.

.. code-block:: python

   from pypots.utils.visual import plot_confusion_matrix

   truth = [0, 0, 0, 1, 1]
   result = {"classification": [0, 0, 1, 1, 1]}
   fig = plot_confusion_matrix(truth, result, labels=[0, 1, 2], normalize="true")

Here one of the three class 0 samples was predicted as class 1. Passing
``labels`` keeps the same class order across folds, even when a class
such as 2 is absent from a fold.

For binary classification, compare thresholds with a receiver operating
characteristic (ROC) curve and a precision-recall curve. Pass a classifier's
``predict()`` result, its two-column probability matrix or a vector of scores
for the positive class. Both classes must occur in the true labels. The
curves use ``classification_proba`` because predicted class labels alone lose
the ranking of the samples.

.. code-block:: python

   import matplotlib.pyplot as plt
   from pypots.utils.visual import plot_precision_recall_curve, plot_roc_curve

   truth = [0, 0, 0, 1, 1]
   result = {"classification_proba": [[0.9, 0.1], [0.7, 0.3], [0.4, 0.6],
                                     [0.6, 0.4], [0.2, 0.8]]}
   fig, (roc, pr) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
   plot_roc_curve(truth, result, ax=roc)
   plot_precision_recall_curve(truth, result, ax=pr)

With two probability columns, ``pos_label=1`` selects the second column.
Set ``pos_label=0`` to evaluate the first class. With a single score vector,
higher scores must indicate stronger evidence for the chosen positive class.
The dashed lines show chance performance on the ROC plot and the fraction
of positive samples on the precision-recall plot. Both titles report
trapezoidal areas, matching ``calc_roc_auc`` and ``calc_pr_auc`` in PyPOTS.

Learned representations
-----------------------

``plot_representation`` draws one point per time series. Pass a matrix with
one row per sample or a prediction dictionary with a ``representation`` key.
For a fitted TS2Vec model, request one vector per series with
``encoding_window="full_series"``. The default output has a vector at each
time step.

.. code-block:: python

   from pypots.utils.visual import plot_representation

   result = model.predict(test_set, encoding_window="full_series")
   fig = plot_representation(result, labels=test_set["y"])

Omit ``labels`` to plot all points in one color. With two features, the
coordinates are used directly. With more features, the function fits PCA
once across all samples and labels each axis with its share of explained
variance. The vectors must be finite, and PCA requires at least two distinct
vectors. To compare groups in the same coordinate system, pass them together
with their class labels or supply two-dimensional coordinates from a shared
projection.

New axes use the same scale in both directions to preserve distances. Pass
an existing ``ax`` to keep its aspect ratio. The plot draws labeled points
in a reproducibly shuffled order so no class always appears on top. Larger
datasets use smaller, more transparent markers.

Forecasting
-----------

Pass historical data and a forecast to ``plot_forecast``. Step zero is the
first forecast step. Forecast and history arrays must use the same feature
order. Pass several sample indices to facet entities across rows and features
across columns.

The example uses the LIFT-S output layout. CSDI puts the four-dimensional
draw array directly under ``forecasting``. A deterministic forecast can be
passed as an array or under ``forecasting``. TS-ICL returns point forecasts
through its public API. Quantiles obtained separately can be passed as a
mapping such as ``quantiles={0.1: lower, 0.5: median, 0.9: upper}``.

.. code-block:: python

   import numpy as np
   from pypots.utils.visual import plot_forecast

   history = np.array([[[1.0], [2.0], [3.0]]])
   samples = np.array([[[[3.0], [4.0]], [[4.0], [5.0]], [[5.0], [6.0]]]])
   result = {"forecasting": samples.mean(axis=1), "forecasting_samples": samples}
   figure = plot_forecast(history, result, ground_truth=[4.0, 5.0])

Dataset missingness
-------------------

Dataset-level missingness uses NaNs in arrays of shape
``(samples, steps, features)``. The array statistics can be used independently
of the plots. Gap counts include runs at either end of a series and keep
sample boundaries. Co-missingness is a joint fraction over all sample-step
pairs, including pairs with neither feature missing.

.. code-block:: python

   import numpy as np
   from pypots.utils.visual import (
       co_missingness,
       gap_length_counts,
       missing_rate_by_time,
       plot_co_missingness,
       plot_gap_lengths,
       plot_missing_rate,
   )

   X = np.array([[[1, np.nan], [np.nan, np.nan], [2, 3]],
                 [[np.nan, 4], [5, 6], [7, np.nan]]])
   rates = missing_rate_by_time(X)
   rate_figure = plot_missing_rate(X)
   counts = gap_length_counts(X)
   gap_figure = plot_gap_lengths(X)
   joint_rates = co_missingness(X)
   joint_figure = plot_co_missingness(X)

Imputation diagnostics
----------------------

``plot_imputation_uncertainty`` accepts draws such as the four-dimensional
array returned by CSDI with ``n_sampling_times``. The sample median is used
when only draws are available.

.. code-block:: python

   import numpy as np
   from pypots.utils.visual import plot_imputation_uncertainty

   observed = [1.0, np.nan, 4.0]
   draws = np.array([[[[1.0], [2.0], [4.0]],
                      [[1.0], [3.0], [4.0]],
                      [[1.0], [3.5], [4.0]]]])
   uncertainty_figure = plot_imputation_uncertainty(observed, {"imputation": draws})

``plot_imputation_error_by_gap`` evaluates entries where the artificial mask
is one. Each bar is the MAE of the individual evaluated points in runs of
that exact length.

.. code-block:: python

   from pypots.utils.visual import plot_imputation_error_by_gap

   error_figure = plot_imputation_error_by_gap(
       ground_truth=[1.0, 2.0, 3.0, 4.0, 5.0],
       imputed=[1.0, 1.5, 2.5, 4.0, 4.0],
       indicating_mask=[0, 1, 1, 0, 1],
   )

``plot_imputer_comparison`` overlays named point estimates and optionally
shows ground truth for the selected sample and feature.

.. code-block:: python

   import numpy as np
   from pypots.utils.visual import plot_imputer_comparison

   comparison_figure = plot_imputer_comparison(
       [1.0, np.nan, 3.0],
       {"LOCF": [1.0, 1.0, 3.0], "Interpolation": [1.0, 2.0, 3.0]},
       ground_truth=[1.0, 2.2, 3.0],
   )

Anomaly detection
-----------------

``plot_anomalies`` accepts the flattened binary labels in PyPOTS'
``anomaly_detection`` result. Pass scores and a threshold separately to
add the score panel. If labels are omitted and a threshold is given,
scores strictly above it define the predicted anomaly segments.
True anomalies occupy the top band of each panel and predictions occupy
the bottom band, so both remain visible when their time spans coincide.

.. code-block:: python

   import numpy as np
   from pypots.utils.visual import plot_anomalies

   result = {"anomaly_detection": np.array([0, 1, 1, 0])}
   anomaly_figure = plot_anomalies(
       [0.1, 2.0, 2.5, 0.3],
       scores=[0.1, 0.7, 0.9, 0.2],
       threshold=0.5,
       true_anomalies=[0, 0, 1, 0],
       predicted_anomalies=result,
   )

Training curves
---------------

Neural-network models keep the values of each epoch of their latest training
in ``training_history``. ``plot_training_curves`` accepts the model or this
dictionary. The training loss and the validation metric share one panel if
they have the same name, and get a panel each otherwise. The dashed line marks
the epoch of the selected model.

.. code-block:: python

   import numpy as np
   from pypots.imputation import SAITS
   from pypots.utils.visual import plot_training_curves

   X_ori = np.random.default_rng(0).normal(size=(32, 8, 2))
   X = X_ori.copy()
   X[:, 2:4, 0] = np.nan
   saits = SAITS(n_steps=8, n_features=2, n_layers=1, d_model=8, n_heads=2,
                 d_k=4, d_v=4, d_ffn=8, epochs=5)
   saits.fit({"X": X[:24]}, {"X": X[24:], "X_ori": X_ori[24:]})
   training_figure = plot_training_curves(saits)

The history is not part of a saved model. Keep the dictionary if you want to
plot the curves later.

Hyperparameter optimization
---------------------------

Pass the result of ``pypots.hpo.optimize()`` or a single-objective Optuna
study to either function. For example, with ``result`` from the
:doc:`Python HPO tutorial <tutorials>`, draw the two panels side by side.

.. code-block:: python

   import matplotlib.pyplot as plt
   from pypots.utils.visual import plot_hpo_history, plot_hpo_param_importances

   fig, (history, importance) = plt.subplots(1, 2, figsize=(9, 3))
   plot_hpo_history(result, ax=history)
   plot_hpo_param_importances(result, ax=importance)

When you pass a result, both plots read the live Optuna study from
``result.study``. After unpickling a result, ``result.study`` is ``None``.
Pass the original Optuna study directly if you saved it separately.

Only completed trials with finite objective values contribute to either
plot. ``plot_hpo_history`` preserves gaps in the original trial numbers.
The step line tracks the best finite value so far in the study's direction.

``plot_hpo_param_importances`` uses Optuna's fANOVA evaluator with a fixed
random seed by default. The bars show relative importance for parameters
shared across those trials. The evaluator needs at least two distinct
finite objective values. Run more trials across the search space before
interpreting the ranking, especially if the first few trials cover only a
small range of parameter values.
