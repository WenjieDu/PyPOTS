"""
The package including the modules of MOMENT.

Refer to the paper
`Mononito Goswami, Konrad Szafer, Arjun Choudhry, Yifu Cai, Shuo Li, and Artur Dubrawski.
"MOMENT: A Family of Open Time-series Foundation Models".
In ICML, 2024.
<https://proceedings.mlr.press/v235/goswami24a.html>`_

Notes
-----
This implementation is inspired by the official one
https://github.com/moment-timeseries-foundation-model/moment-research

"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from .backbone import SUPPORTED_HUGGINGFACE_MODELS, BackboneMOMENT
from .checkpoint import MOMENT_SMALL_CHECKPOINT, CheckpointMOMENT

__all__ = [
    "MOMENT_SMALL_CHECKPOINT",
    "SUPPORTED_HUGGINGFACE_MODELS",
    "BackboneMOMENT",
    "CheckpointMOMENT",
]
