"""
The package of the partially-observed time-series imputation model PMSI.

Refer to the paper "Missing data imputation for wearable time series" (Scientific Reports, 2026).
"""

# Created by Edan Shahmoon and PMSI Contributors
# License: BSD-3-Clause

from .model import PMSI

__all__ = [
    "PMSI",
]
