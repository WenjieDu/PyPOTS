"""Score cluster assignments against labels."""

from pypots.utils.refusals import refusal

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause


def evaluate_clustering(pred_data, gt_data, metrics_to_compute):
    """Score sample partitions; internal metrics require explicitly supplied 2D geometry."""
    import numpy as np
    from sklearn import metrics

    from ....nn.functional import calc_external_cluster_validation_metrics

    labels = np.asarray(pred_data.get("clustering", []))
    if (
        labels.ndim != 1
        or not len(labels)
        or not np.isfinite(labels).all()
        or not np.equal(labels, np.floor(labels)).all()
        or (labels < 0).any()
    ):
        raise refusal(
            ValueError("Clustering requires nonempty sample-level integer predictions"),
            "DATASET_INVALID",
            variant="matching_dataset",
            details={"check": "sample_predictions", "field": "clustering"},
        )
    labels = labels.astype(int)
    external = {"rand_index", "adjusted_rand_index", "nmi", "cluster_purity"}
    internal = {
        "silhouette": metrics.silhouette_score,
        "chs": metrics.calinski_harabasz_score,
        "dbs": metrics.davies_bouldin_score,
    }
    result = {
        "scored_samples": len(labels),
        "predicted_clusters": len(np.unique(labels)),
        "external_status": "not_requested",
    }
    reasons = {}
    requested_external = external.intersection(metrics_to_compute)
    if requested_external:
        if "y" not in gt_data:
            result["external_status"] = "not_evaluated"
            for name in requested_external:
                result[name] = None
                reasons[name] = "No sample-level reference labels"
        else:
            truth = np.asarray(gt_data["y"])
            if truth.ndim == 2 and truth.shape[1] == 1:
                truth = truth[:, 0]
            if truth.shape != labels.shape or (truth.dtype.kind in "fc" and not np.isfinite(truth).all()):
                raise refusal(
                    ValueError("Cluster reference labels must match sample predictions"),
                    "DATASET_INVALID",
                    variant="matching_dataset",
                    details={"check": "label_alignment", "field": "clustering"},
                )
            if truth.dtype.kind == "S":
                truth = np.char.decode(truth, "utf-8")
            if truth.dtype.kind in "UO" and any(not str(v).strip() for v in truth):
                raise refusal(
                    ValueError("Cluster reference labels cannot be missing"),
                    "DATASET_INVALID",
                    variant="matching_dataset",
                    details={"check": "missing_labels", "field": "clustering"},
                )
            values = calc_external_cluster_validation_metrics(labels, truth)
            result.update({k: float(values[k]) for k in requested_external})
            result["external_status"] = "evaluated"
    requested_internal = set(internal).intersection(metrics_to_compute)
    if requested_internal:
        geometry_key = "z" if "z" in pred_data else "X"
        geometry = np.asarray(pred_data.get(geometry_key, []), dtype=float)
        if (
            geometry.ndim != 2
            or geometry.shape[0] != len(labels)
            or geometry.shape[1] < 1
            or not np.isfinite(geometry).all()
        ):
            raise refusal(
                ValueError(
                    "Internal clustering metrics require explicit finite 2D z geometry. "
                    "Set --predictions to an H5 with one finite z vector per prediction."
                ),
                "DATASET_INVALID",
                variant="matching_dataset",
                details={"check": "embedding_geometry", "field": "clustering"},
            )
        result["internal_geometry"] = geometry_key
        for name in requested_internal:
            reason = None
            if not 1 < len(np.unique(labels)) < len(labels):
                reason = "Requires 2..n_samples-1 predicted clusters"
            else:
                try:
                    value = float(internal[name](geometry, labels))
                    if np.isfinite(value):
                        result[name] = value
                    else:
                        reason = "Non-finite metric for degenerate geometry"
                except ValueError as error:
                    reason = str(error)
            if reason:
                result[name] = None
                reasons[name] = reason
    if reasons:
        result["undefined_metrics"] = reasons
    return result
