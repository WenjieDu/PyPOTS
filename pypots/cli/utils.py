"""Compatibility imports for existing CLI utility callers."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from .configuration import (
    build_training_config,
    generate_model_config_template,
    load_config,
    merge_config_with_overrides,
)
from .model_registry import (
    _TASK_BASES,
    OPTIMIZER_REGISTRY,
    SUPPORTED_TASKS,
    TASK_MODULES,
    _get_logger,
    filter_model_kwargs,
    get_model_class,
    get_model_init_params,
    get_optimizer_class,
    instantiate_candidate,
    list_available_models,
    load_package_from_path,
    load_user_model_class,
    resolve_criterion_params,
)

__all__ = [
    "OPTIMIZER_REGISTRY",
    "SUPPORTED_TASKS",
    "TASK_MODULES",
    "_TASK_BASES",
    "_get_logger",
    "build_training_config",
    "filter_model_kwargs",
    "generate_model_config_template",
    "get_model_class",
    "get_model_init_params",
    "get_optimizer_class",
    "instantiate_candidate",
    "list_available_models",
    "load_config",
    "load_package_from_path",
    "load_user_model_class",
    "merge_config_with_overrides",
    "resolve_criterion_params",
]
