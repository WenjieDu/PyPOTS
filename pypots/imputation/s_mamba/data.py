"""
Dataset class for the imputation model S-Mamba.
"""

# Created by smellslikeml <smellslikeml@users.noreply.github.com>
# License: BSD-3-Clause

from ..saits.data import DatasetForSAITS


class DatasetForSMamba(DatasetForSAITS):
    """Dataset for the S-Mamba imputation model.

    S-Mamba is trained with the SAITS-style masked-reconstruction loss, i.e. the observed-reconstruction
    task (ORT) on observed values and the masked imputation task (MIT) on artificially-masked values.
    The data pipeline (artificial masking with rate ``rate``, missingness masks, and the indicating mask
    for MIT) is therefore identical to the SAITS one, and this class reuses it via
    :class:`DatasetForSAITS`.

    For more information about MIT, please refer to :cite:`du2023SAITS`.

    Parameters
    ----------
    data :
        The dataset for model input, should be a dictionary including keys as 'X' and 'y',
        or a path string locating a data file.
        If it is a dict, X should be array-like with shape [n_samples, n_steps, n_features],
        which is time-series data for input, can contain missing values, and y should be array-like of shape
        [n_samples], which is classification labels of X.
        If it is a path string, the path should point to a data file, e.g. a h5 file, which contains
        key-value pairs like a dict, and it has to include keys as 'X' and 'y'.

    return_X_ori :
        Whether to return the original time series with artificial missing values in function __getitem__().

    return_y :
        Whether to return labels in function __getitem__() if they exist in the given data.

    file_type :
        The type of the given file if the given data is a path string.

    rate : float, in (0,1),
        Artificially missing rate, rate of the observed values which will be artificially masked as missing.
        Note that, `rate` = (number of artificially missing values) / np.sum(~np.isnan(self.data)),
        not (number of artificially missing values) / np.product(self.data.shape),
        considering that the given data may already contain missing values,
        the latter way may be confusing because if the original missing rate >= `rate`,
        the function will do nothing, i.e. it won't play the role it has to be.
    """
