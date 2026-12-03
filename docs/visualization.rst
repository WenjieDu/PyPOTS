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

Plots use ``style="pypots"`` by default. It sets DejaVu Sans typography,
line widths, horizontal grid lines, frameless legends and a figure DPI of
110. The categorical cycle uses the Okabe–Ito palette. Attention uses
viridis, and missing fractions use cividis.

Pass ``style=None`` to inherit the current Matplotlib rc settings. Semantic
colors stay fixed across styles so that observed values, reference values,
estimates, uncertainty intervals and anomaly marks remain recognizable
across figures. Heatmaps suppress grid lines to keep their cells readable.
When a plot needs a legend, a single legend below the panels lists each
label once.

Existing data and model plots
-----------------------------

``plot_missingness`` takes a 2D or 3D observation mask, with 1 for observed
values. The arrival panel uses zero-based step indices by default.
``min_step`` and ``max_step`` bound the observed-length histogram, which
defaults to a range of zero to the number of steps. To supply custom arrival
coordinates, pass ``time`` independently.

``plot_clusters`` combines the member traces into one figure with one panel
per cluster and variable pair. ``plot_cluster_means`` uses one panel per
variable and overlays cluster means and their 95% confidence intervals.
``plot_attention`` uses alternating time labels and a colorbar.

The legacy ``pypots.utils.visual.data.plot_data`` helper creates its own
figure, returns ``None``, and sets Matplotlib's global font size.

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
