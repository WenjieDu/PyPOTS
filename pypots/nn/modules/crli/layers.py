"""Implementation of pypots.nn.modules.crli.layers."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import torch
from torch import nn

RNN_CELL = {
    "LSTM": nn.LSTMCell,
    "GRU": nn.GRUCell,
}


def reverse_tensor(tensor_: torch.Tensor) -> torch.Tensor:
    if tensor_.dim() <= 1:
        return tensor_
    indices = range(tensor_.size()[1])[::-1]
    indices = torch.tensor(indices, dtype=torch.long, device=tensor_.device, requires_grad=False)
    return tensor_.index_select(1, indices)


class MultiRNNCell(nn.Module):
    def __init__(
        self,
        cell_type: str,
        n_layer: int,
        d_input: int,
        d_hidden: int,
    ):
        super().__init__()
        self.cell_type = cell_type
        self.n_layer = n_layer
        self.d_input = d_input
        self.d_hidden = d_hidden

        self.model = nn.ModuleList()
        if cell_type in ["LSTM", "GRU"]:
            for i in range(n_layer):
                if i == 0:
                    self.model.append(RNN_CELL[cell_type](d_input, d_hidden))
                else:
                    self.model.append(RNN_CELL[cell_type](d_hidden, d_hidden))

        self.output_layer = nn.Linear(d_hidden, d_input)

    def forward(
        self, X: torch.Tensor, missing_mask: torch.Tensor, start: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Estimate every step from the steps before it, beginning with the starting signal (Equations 2 to 5)."""
        states = [None] * self.n_layer  # each layer keeps its own state; None stands for zeros

        def step(x):
            for i, cell in enumerate(self.model):
                states[i] = cell(x, states[i])
                x = states[i][0] if self.cell_type == "LSTM" else states[i]
            return x

        hidden_state = step(start)
        estimations = []
        for t in range(X.shape[1]):
            estimation = self.output_layer(hidden_state)  # made before X[:, t] is read
            estimations.append(estimation)
            hidden_state = step(missing_mask[:, t] * X[:, t] + (1 - missing_mask[:, t]) * estimation)

        final_states = [state[0] if self.cell_type == "LSTM" else state for state in states]
        return torch.stack(estimations, dim=1), torch.concat(final_states, dim=-1)


class CrliGenerator(nn.Module):
    def __init__(
        self,
        n_layers: int,
        n_features: int,
        d_hidden: int,
        cell_type: str,
    ):
        super().__init__()
        self.f_rnn = MultiRNNCell(cell_type, n_layers, n_features, d_hidden)
        self.b_rnn = MultiRNNCell(cell_type, n_layers, n_features, d_hidden)
        # the identifiers that start the two directions, learned from the constants of the official code
        self.f_identifier = nn.Linear(1, n_features)
        self.b_identifier = nn.Linear(1, n_features)

    def forward(self, X: torch.Tensor, missing_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f_start = self.f_identifier(X.new_full((X.shape[0], 1), -128))
        b_start = self.b_identifier(X.new_full((X.shape[0], 1), 128))
        f_outputs, f_final_hidden_state = self.f_rnn(X, missing_mask, f_start)
        # the backward RNN reads the reversed series; its estimates are put back in the order of time
        b_outputs, b_final_hidden_state = self.b_rnn(reverse_tensor(X), reverse_tensor(missing_mask), b_start)
        imputation_latent = (f_outputs + reverse_tensor(b_outputs)) / 2
        fb_final_hidden_states = torch.concat([f_final_hidden_state, b_final_hidden_state], dim=-1)
        return imputation_latent, fb_final_hidden_states, f_start


class CrliDiscriminator(nn.Module):
    def __init__(
        self,
        cell_type: str,
        d_input: int,
    ):
        super().__init__()
        self.cell_type = cell_type
        # this setting is the same with the official implementation
        self.rnn_cell_module_list = nn.ModuleList(
            [
                RNN_CELL[cell_type](d_input, 32),
                RNN_CELL[cell_type](32, 16),
                RNN_CELL[cell_type](16, 8),
                RNN_CELL[cell_type](8, 16),
                RNN_CELL[cell_type](16, 32),
            ]
        )
        self.output_layer = nn.Linear(32, d_input)

    def forward(
        self,
        X: torch.Tensor,
        missing_mask: torch.Tensor,
        imputation_latent: torch.Tensor,
    ) -> torch.Tensor:
        imputed_X = (X * missing_mask) + (imputation_latent * (1 - missing_mask))

        bz, n_steps, _ = imputed_X.shape
        device = imputed_X.device
        hidden_states = [
            torch.zeros((bz, 32), device=device),
            torch.zeros((bz, 16), device=device),
            torch.zeros((bz, 8), device=device),
            torch.zeros((bz, 16), device=device),
            torch.zeros((bz, 32), device=device),
        ]
        hidden_state_collector = torch.empty((bz, n_steps, 32), device=device)
        if self.cell_type == "LSTM":
            cell_states = [
                torch.zeros((bz, 32), device=device),
                torch.zeros((bz, 16), device=device),
                torch.zeros((bz, 8), device=device),
                torch.zeros((bz, 16), device=device),
                torch.zeros((bz, 32), device=device),
            ]
            for step in range(n_steps):
                x = imputed_X[:, step, :]
                for i, rnn_cell in enumerate(self.rnn_cell_module_list):
                    if i == 0:
                        hidden_state, cell_state = rnn_cell(x, (hidden_states[i], cell_states[i]))
                    else:
                        hidden_state, cell_state = rnn_cell(hidden_states[i - 1], (hidden_states[i], cell_states[i]))
                    cell_states[i] = cell_state
                    hidden_states[i] = hidden_state

                hidden_state_collector[:, step, :] = hidden_state

        elif self.cell_type == "GRU":
            for step in range(n_steps):
                x = imputed_X[:, step, :]
                for i, rnn_cell in enumerate(self.rnn_cell_module_list):
                    if i == 0:
                        hidden_state = rnn_cell(x, hidden_states[i])
                    else:
                        hidden_state = rnn_cell(hidden_states[i - 1], hidden_states[i])
                    hidden_states[i] = hidden_state
                hidden_state_collector[:, step, :] = hidden_state

        output_collector = self.output_layer(hidden_state_collector)
        return output_collector


class CrliDecoder(nn.Module):
    def __init__(
        self,
        n_steps: int,
        d_input: int,
        d_output: int,
        fcn_output_dims: list | None = None,
    ):
        super().__init__()
        self.n_steps = n_steps
        self.d_output = d_output

        if fcn_output_dims is None:
            fcn_output_dims = [d_input]
        self.fcn_output_dims = fcn_output_dims

        self.fcn = nn.ModuleList()
        for output_dim in fcn_output_dims:
            self.fcn.append(nn.Linear(d_input, output_dim))
            d_input = output_dim

        self.rnn_cell = nn.GRUCell(d_output, fcn_output_dims[-1])
        self.output_layer = nn.Linear(fcn_output_dims[-1], d_output)

    def forward(
        self, generator_fb_hidden_states: torch.Tensor, start: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fcn_latent = generator_fb_hidden_states
        for layer in self.fcn:
            fcn_latent = layer(fcn_latent)

        # the representation is the first state, the forward identifier the first input, then each output the next input
        hidden_state, output = fcn_latent, start
        reconstruction = []
        for _ in range(self.n_steps):
            hidden_state = self.rnn_cell(output, hidden_state)
            output = self.output_layer(hidden_state)
            reconstruction.append(output)
        return torch.stack(reconstruction, dim=1), fcn_latent
