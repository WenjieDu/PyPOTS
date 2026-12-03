"""Deprecated CLI alias for hyperparameter optimization."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import warnings

import click

from pypots.cli.hpo import hpo

_DEPRECATION = (
    "'pypots-cli tune' is deprecated and will be removed in a future release. "
    "Use 'pypots-cli hpo' instead. PyPOTS names hyperparameter optimization 'hpo' "
    "because 'tune' and 'tuning' can be read as fine-tuning a pretrained model (see #592)."
)


class _DeprecatedTune(click.Command):
    def make_context(self, info_name, args, parent=None, **extra):
        if not extra.get("resilient_parsing", False):
            click.echo(_DEPRECATION, err=True)
        return super().make_context(info_name, args, parent, **extra)


def _run_tune(*args, **kwargs):
    warnings.warn(_DEPRECATION, FutureWarning, stacklevel=2)
    return hpo.callback(*args, **kwargs)


tune = _DeprecatedTune("tune", callback=_run_tune, params=hpo.params, help=hpo.help, hidden=True)
