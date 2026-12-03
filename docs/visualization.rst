Visualization
=============

PyPOTS plotting utilities return a Matplotlib figure. For utilities that
draw one panel, pass an existing ``ax`` to compose it in a larger figure.
For a group of panels, pass ``axes`` as an axes array or sequence in the
documented order. These utilities do not display figures or change global
plotting settings. Use ``matplotlib.pyplot.show()`` to display a figure
interactively.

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
