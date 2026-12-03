"""Resolve PyPOTS model classes by task and name."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from importlib import import_module


def get_logger():
    """Lazy-load the PyPOTS logger to avoid triggering heavy imports at module level."""
    from .utils.logging import logger

    return logger


SUPPORTED_TASKS = [
    "imputation",
    "classification",
    "forecasting",
    "anomaly_detection",
    "clustering",
    "representation",
]


TASK_MODULES = {
    "imputation": "pypots.imputation",
    "classification": "pypots.classification",
    "forecasting": "pypots.forecasting",
    "anomaly_detection": "pypots.anomaly_detection",
    "clustering": "pypots.clustering",
    "representation": "pypots.representation",
}


def get_model_class(task: str, model_name: str):
    """Lazily resolve a model class from a task name and model name.

    Parameters
    ----------
    task : str
        The task type, e.g. "imputation", "classification".
    model_name : str
        The model class name, e.g. "SAITS", "BRITS".

    Returns
    -------
    model_class : type
        The resolved model class.
    """
    assert task in SUPPORTED_TASKS, f"Unknown task '{task}'. Supported tasks: {SUPPORTED_TASKS}"
    module_path = TASK_MODULES[task]
    try:
        module = import_module(module_path)
    except ImportError as e:
        raise ImportError(f"Failed to import module '{module_path}'. Ensure PyPOTS is properly installed. Error: {e}")

    if not hasattr(module, model_name):
        available = list_available_models(task)
        raise ValueError(f"Model '{model_name}' not found in task '{task}'. Available models: {available}")
    return getattr(module, model_name)


def list_available_models(task: str | None = None) -> dict:
    """List available model names, optionally filtered by task.

    Parameters
    ----------
    task : str or None
        If provided, list only models for this task. Otherwise list all.

    Returns
    -------
    models : dict
        A dict mapping task names to lists of model names.
    """
    tasks_to_list = [task] if task else SUPPORTED_TASKS
    result = {}
    for t in tasks_to_list:
        assert t in SUPPORTED_TASKS, f"Unknown task '{t}'. Supported tasks: {SUPPORTED_TASKS}"
        module_path = TASK_MODULES[t]
        try:
            module = import_module(module_path)
            result[t] = list(getattr(module, "__all__", []))
        except ImportError:
            get_logger().warning(f"Could not import module for task '{t}', skipping.")
            result[t] = []
    return result
