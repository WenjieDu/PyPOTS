"""
The package including the modules of S-Mamba.

Refer to the paper
`Zihan Wang, Fanheng Kong, Shi Feng, Ming Wang, Xiaocui Yang, Han Zhao, Daling Wang, and Yifei Zhang.
Is Mamba Effective for Time Series Forecasting?
arXiv preprint arXiv:2403.11144, 2024.
<https://arxiv.org/abs/2403.11144>`_

Notes
-----
This implementation is inspired by the official one https://github.com/wzhwzhwzh0921/S-D-Mamba

"""

# Created by smellslikeml <smellslikeml@users.noreply.github.com>
# License: BSD-3-Clause

from .autoencoder import SMambaAutoEncoder
from .backbone import BackboneSMamba, MambaBlock, SMambaEncoderLayer, selective_scan

__all__ = [
    "BackboneSMamba",
    "MambaBlock",
    "SMambaAutoEncoder",
    "SMambaEncoderLayer",
    "selective_scan",
]
