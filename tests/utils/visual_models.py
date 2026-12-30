"""Generate small real-model outputs for the visualization tests."""

# License: BSD-3-Clause

import numpy as np

from pypots.utils import visual


def _training_series():
    rng = np.random.default_rng(711)
    series = rng.normal(0, 0.15, size=(8, 6, 2)).astype(np.float32)
    series += np.linspace(-1, 1, 6, dtype=np.float32)[None, :, None]
    series[4:] += 2
    return series


def csdi_imputation():
    from pypots.imputation.csdi import CSDI

    reference = _training_series()
    observed = reference.copy()
    observed[:, 2:4, 0] = np.nan
    model = CSDI(
        n_steps=6,
        n_features=2,
        n_layers=1,
        n_channels=8,
        d_time_embedding=8,
        d_feature_embedding=4,
        d_diffusion_embedding=8,
        n_diffusion_steps=2,
        n_heads=1,
        epochs=1,
        batch_size=4,
        device="cpu",
        verbose=False,
    )
    model.fit({"X": observed})
    result = model.predict({"X": observed[:2]}, n_sampling_times=3)
    draws = result["imputation"]
    assert draws.shape == (2, 3, 6, 2)
    assert np.isfinite(draws).all()
    fig = visual.plot_imputation_uncertainty(observed[:2], result)
    np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(), np.median(draws[0, :, :, 0], axis=0))
    assert len(fig.axes[0].collections) == 1
    return {"plot_imputation_uncertainty__csdi_draws": fig}


def csdi_forecast():
    from pypots.forecasting.csdi import CSDI

    series = _training_series()
    history, truth = series[:, :4], series[:, 4:]
    model = CSDI(
        n_steps=4,
        n_features=2,
        n_pred_steps=2,
        n_pred_features=2,
        n_layers=1,
        n_channels=8,
        d_time_embedding=8,
        d_feature_embedding=4,
        d_diffusion_embedding=8,
        n_diffusion_steps=2,
        n_heads=1,
        epochs=1,
        batch_size=4,
        device="cpu",
        verbose=False,
    )
    model.fit({"X": history, "X_pred": truth})
    result = model.predict({"X": history[:2], "X_pred": truth[:2]}, n_sampling_times=3)
    draws = result["forecasting"]
    assert draws.shape == (2, 3, 2, 2)
    assert np.isfinite(draws).all()
    fig = visual.plot_forecast(history[:2], result, truth[:2])
    assert len(fig.axes) == 2
    for feature, ax in enumerate(fig.axes):
        np.testing.assert_allclose(ax.lines[1].get_ydata()[1:], np.median(draws[0, :, :, feature], axis=0))
        assert len(ax.collections) == 1
    return {"plot_forecast__csdi_draws": fig}


def dlinear_anomalies():
    from pypots.anomaly_detection.dlinear import DLinear

    series = _training_series()
    model = DLinear(
        n_steps=6,
        n_features=2,
        anomaly_rate=0.25,
        moving_avg_window_size=3,
        epochs=1,
        batch_size=4,
        device="cpu",
        verbose=False,
    )
    model.fit({"X": series})
    test = series[:2].copy()
    test[0, 2:4] += 15
    result = model.predict({"X": test})
    labels = result["anomaly_detection"]
    assert labels.shape == (12,)
    assert labels[2:4].all()
    fig = visual.plot_anomalies(test, predicted_anomalies=result, true_anomalies=[0, 0, 1, 1, 0, 0])
    assert len(fig.axes) == 1
    np.testing.assert_array_equal(fig.axes[0].lines[0].get_ydata(), test[0, :, 0])
    assert [p.get_label() for p in fig.axes[0].patches if not p.get_label().startswith("_")] == [
        "True anomaly",
        "Predicted anomaly",
    ]
    return {"plot_anomalies__dlinear_predictions": fig}


def crli_clusters():
    from pypots.clustering.crli import CRLI

    series = _training_series()
    series[0, 2, 0] = np.nan
    model = CRLI(
        n_steps=6,
        n_features=2,
        n_clusters=2,
        n_generator_layers=1,
        rnn_hidden_size=4,
        epochs=1,
        batch_size=4,
        device="cpu",
        verbose=False,
    )
    model.fit({"X": series})
    result = model.predict({"X": series})
    labels = result["clustering"]
    assert labels.shape == (8,)
    assert len(np.unique(labels)) == 2
    members = visual.clustering.get_cluster_members(series, labels)
    grouped = visual.clustering.clusters_for_plotting(members)
    means = visual.clustering.get_cluster_means(grouped)
    traces = visual.plot_clusters(grouped)
    summaries = visual.plot_cluster_means(means)
    assert len(traces.axes) == 4
    assert sum(len(ax.lines) for ax in traces.axes) == 16
    assert len(summaries.axes) == 2
    # One mean line and one confidence band per cluster.
    assert [len(ax.lines) for ax in summaries.axes] == [2, 2]
    assert [len(ax.collections) for ax in summaries.axes] == [2, 2]
    return {"plot_clusters__crli_predictions": traces, "plot_cluster_means__crli_predictions": summaries}


def ts2vec_representations():
    from pypots.representation import TS2Vec

    series = _training_series()
    series[0, 2, 0] = np.nan
    model = TS2Vec(
        n_steps=6, n_features=2, n_output_dims=2, d_hidden=4, n_layers=1, epochs=1, device="cpu", verbose=False
    )
    model.fit({"X": series})
    result = model.predict({"X": series}, encoding_window="full_series")
    fig = visual.plot_representation(result)
    np.testing.assert_allclose(fig.axes[0].collections[0].get_offsets(), result["representation"])
    return {"plot_representation__ts2vec": fig}


def saits_training():
    from pypots.imputation import SAITS

    reference = _training_series()
    observed = reference.copy()
    observed[:, 2:4, 0] = np.nan
    model = SAITS(
        n_steps=6,
        n_features=2,
        n_layers=1,
        d_model=8,
        n_heads=2,
        d_k=4,
        d_v=4,
        d_ffn=8,
        epochs=4,
        device="cpu",
        verbose=False,
    )
    model.fit({"X": observed}, {"X": observed, "X_ori": reference})
    fig = visual.plot_training_curves(model)
    lines = [line for ax in fig.axes for line in ax.lines if line.get_label() == "Validation"]
    assert min(lines[0].get_ydata()) == model.best_loss
    return {"plot_training_curves__saits": fig}


MODEL_PLOTS = {
    "saits_training": saits_training,
    "csdi_imputation": csdi_imputation,
    "csdi_forecast": csdi_forecast,
    "dlinear_anomalies": dlinear_anomalies,
    "crli_clusters": crli_clusters,
    "ts2vec_representations": ts2vec_representations,
}
