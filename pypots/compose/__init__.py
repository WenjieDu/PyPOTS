"""Validate and build declarative PyPOTS forecasters."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from typing import TYPE_CHECKING

from .profile import derive_profile
from .spec import spec_json_schema, validate_spec

if TYPE_CHECKING:
    from .model import ComposedForecaster, ComposedImputer, load_composed

__all__ = [
    "ComposedForecaster",
    "ComposedImputer",
    "derive_profile",
    "load_composed",
    "spec_json_schema",
    "validate_spec",
]


def __getattr__(name):
    if name in {"ComposedForecaster", "ComposedImputer", "load_composed"}:
        from . import model

        value = getattr(model, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
