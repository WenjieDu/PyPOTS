"""
Test cases for the functions and classes in module `pypots.utils.distributed`.
"""

# Created by Jun Wang <jwangfx@connect.ust.hk>
# License: BSD-3-Clause

import contextlib
import json
import os
import socket
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from pypots.imputation import SAITS
from pypots.utils.devices import npu_is_available
from pypots.utils.distributed import (
    ddp_is_initialized,
    ddp_rank,
    ddp_world_size,
    init_distributed,
    rank_local_device,
    run_ddp_fit,
)
from pypots.utils.random import set_random_seed

NPU_AVAILABLE = npu_is_available()

N_AUDIT_SAMPLES = 32  # samples in the sharding-audit dataset below


class _IndexAuditingDataset(torch.utils.data.Dataset):
    """Wraps the SAITS dataset and records which sample indices each epoch's
    loader actually pulled — the ground truth for the sharding audit test.
    The current epoch is driven by the sampler hook (see _shard_audit_worker):
    each sampler iteration increments it before any item is fetched.
    """

    def __init__(self, inner):
        self.inner = inner
        self.epoch_orders = []  # list of per-epoch lists of consumed indices
        self._current_epoch = None

    def on_sampler_epoch(self, epoch: int):
        # append a fresh bucket per iteration; the sampler's numeric epoch
        # (1-based, first call already 1) maps to bucket epoch-1
        while len(self.epoch_orders) < epoch:
            self.epoch_orders.append([])
        self._current_epoch = epoch - 1

    def __len__(self):
        return len(self.inner)

    def __getitem__(self, idx):
        if self._current_epoch is not None and idx not in self.epoch_orders[self._current_epoch]:
            self.epoch_orders[self._current_epoch].append(idx)
        return self.inner[idx]


def _make_tiny_imputation_set(rng: np.random.Generator, n_samples: int = 64):
    X = rng.normal(0, 1, (n_samples, 24, 8)).astype("float32")
    X[rng.random((n_samples, 24, 8)) < 0.2] = np.nan
    X_ori = rng.normal(0, 1, (n_samples, 24, 8)).astype("float32")
    return {"X": X}, {"X": X, "X_ori": X_ori}


class TestDistributedHelpers(unittest.TestCase):
    """Single-process behavior: every helper must degrade gracefully without torchrun."""

    def setUp(self):
        set_random_seed()

    def test_0_helpers_default_to_single_process(self):
        assert ddp_is_initialized() is False
        assert ddp_rank() == 0
        assert ddp_world_size() == 1
        # no WORLD_SIZE in the environment -> no process group gets created
        assert init_distributed() is False
        assert ddp_is_initialized() is False

    def test_1_rank_local_device_passthrough(self):
        # without a process group, the model's own device comes back unchanged
        assert rank_local_device(torch.device("cpu")) == torch.device("cpu")

    def test_2_backend_reduce_device_matches_backend(self):
        # without a process group the reduction stays on CPU; with a group it
        # must match the backend: NCCL/HCCL cannot reduce CPU tensors at all,
        # gloo cannot be assumed to bind accelerator devices
        from pypots.utils.distributed import _backend_reduce_device

        assert _backend_reduce_device() == torch.device("cpu")

        cases = [("nccl", "cuda:0"), ("gloo", "cpu")]
        # torch.device("npu:0") raises on builds without torch_npu (the "npu"
        # type is registered by torch_npu), and hccl only ever becomes the
        # active backend when torch_npu is importable — so pin that mapping
        # only where it can actually occur
        try:
            import torch_npu  # noqa: F401

            cases.append(("hccl", "npu:0"))
        except ImportError:
            pass
        for backend, expected in cases:
            with contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch("pypots.utils.distributed.ddp_is_initialized", return_value=True))
                stack.enter_context(mock.patch("pypots.utils.distributed.ddp_rank", return_value=0))
                stack.enter_context(mock.patch("pypots.utils.distributed.dist.get_backend", return_value=backend))
                stack.enter_context(mock.patch.dict(os.environ, {"LOCAL_RANK": "0"}))
                assert _backend_reduce_device() == torch.device(expected), (
                    f"backend {backend} must reduce on {expected}"
                )

    def test_3_all_reduce_mean_uses_backend_compatible_device_and_dtype(self):
        # the reduction tensor must carry the backend-compatible device and
        # float32 dtype (NCCL rejects CPU tensors; HCCL on 910B has no fp64
        # reduction support) — mock only the collective itself, then check
        # exactly what was handed to it
        from pypots.utils.distributed import all_reduce_mean

        reduced = {}

        def fake_all_reduce(t, op):
            reduced["device"] = t.device.type
            reduced["dtype"] = t.dtype
            t += 3.0

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch("pypots.utils.distributed.ddp_is_initialized", return_value=True))
            stack.enter_context(mock.patch("pypots.utils.distributed.ddp_world_size", return_value=2))
            stack.enter_context(mock.patch("pypots.utils.distributed.dist.get_backend", return_value="gloo"))
            stack.enter_context(mock.patch("pypots.utils.distributed.dist.all_reduce", side_effect=fake_all_reduce))
            result = all_reduce_mean(1.5)

        assert reduced["device"] == "cpu", "gloo backend must reduce on CPU"
        assert reduced["dtype"] == torch.float32, "reduction dtype must be float32"
        assert abs(result - 2.25) < 1e-6, f"expected mean (1.5+3.0)/2, got {result}"

    def test_4_run_ddp_fit_falls_back_to_fit(self):
        # without torchrun, run_ddp_fit must simply drive model.fit()
        rng = np.random.default_rng(2023)
        train_set, val_set = _make_tiny_imputation_set(rng)
        model = SAITS(
            n_steps=24,
            n_features=8,
            n_layers=1,
            d_model=32,
            n_heads=2,
            d_k=16,
            d_v=16,
            d_ffn=32,
            dropout=0.1,
            epochs=1,
            batch_size=16,
            patience=None,
            device="cpu",
            verbose=False,
        )
        run_ddp_fit(model, train_set, val_set)
        assert model.best_model_dict is not None  # fit() ran to completion
        # the model still owns its plain, unwrapped net
        assert not isinstance(model.model, DistributedDataParallel)
        out = model.predict({"X": train_set["X"][:4]})["imputation"]
        assert out.shape == (4, 24, 8) and np.isfinite(out).all()


def _cpu_ddp_worker(rank: int, world: int, port: int) -> None:
    """One rank of a tiny CPU/gloo DDP run driven by run_ddp_fit."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    os.environ["LOCAL_RANK"] = str(rank)
    set_random_seed(2023)

    rng = np.random.default_rng(2023)
    train_set, val_set = _make_tiny_imputation_set(rng)
    model = SAITS(
        n_steps=24,
        n_features=8,
        n_layers=1,
        d_model=32,
        n_heads=2,
        d_k=16,
        d_v=16,
        d_ffn=32,
        dropout=0.1,
        epochs=1,
        batch_size=16,
        patience=None,
        device="cpu",
        verbose=False,
    )
    run_ddp_fit(model, train_set, val_set)
    # the group is torn down and the DDP wrapper unwrapped afterwards
    assert ddp_is_initialized() is False
    assert not isinstance(model.model, DistributedDataParallel)
    # best_model_dict keys must be the plain net's (no "module." DDP prefix)
    assert model.best_model_dict is not None and not any(k.startswith("module.") for k in model.best_model_dict)
    out = model.predict({"X": train_set["X"][:4]})["imputation"]
    assert out.shape == (4, 24, 8) and np.isfinite(out).all()
    # NOTE: no second rendezvous here on purpose — the per-epoch metric is
    # all-reduce-averaged inside _train_model now, so best_epoch/best_model_dict
    # are identical across ranks by construction; re-initializing a group just
    # to compare them would only double the rendezvous failure surface (a
    # destroy->re-init round-trip was flaky on CI runners, torch 2.3).


def _checkpoint_worker(rank: int, world: int, port: int, tmp: str) -> None:
    """One rank of the DDP checkpoint test: run_ddp_fit with a SHARED
    saving_path and model_saving_strategy="best" — automatic checkpointing
    must fire on rank 0 only (both ranks would otherwise race on the same
    path), and the saved state dict must be the unwrapped net's (no
    "module." prefix), loadable into a plain single-process model.
    """
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    os.environ["LOCAL_RANK"] = str(rank)
    set_random_seed(2023)

    rng = np.random.default_rng(2023)
    train_set, val_set = _make_tiny_imputation_set(rng)
    shared_dir = os.path.join(tmp, "shared_saving")
    model = SAITS(
        n_steps=24,
        n_features=8,
        n_layers=1,
        d_model=32,
        n_heads=2,
        d_k=16,
        d_v=16,
        d_ffn=32,
        dropout=0.1,
        epochs=1,
        batch_size=16,
        patience=None,
        saving_path=shared_dir,
        model_saving_strategy="best",
        device="cpu",
        verbose=False,
    )
    # the auto-save happens INSIDE fit(), while the DDP group is live and
    # model.model is the DDP wrapper — exactly the path the review flagged
    run_ddp_fit(model, train_set, val_set)
    # the group is torn down by run_ddp_fit — plain predict must still work
    out = model.predict({"X": train_set["X"][:4]})["imputation"]
    assert out.shape == (4, 24, 8) and np.isfinite(out).all()


def _different_seeds_worker(rank: int, world: int, port: int, tmp: str) -> None:
    """One rank of the different-seeds init test: each rank builds the SAITS
    net with its own random seed (so the local initial weights genuinely
    differ across ranks), wraps it for DDP, and dumps its post-wrap parameter
    hash for the parent to compare — DDP's own init sync must make every rank
    converge to rank 0's weights on CPU/gloo (no pre-broadcast runs there).
    """
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    os.environ["LOCAL_RANK"] = str(rank)

    from pypots.utils.distributed import init_distributed, wrap_model_ddp

    assert init_distributed(backend="gloo")

    # deliberately different init weights per rank
    torch.manual_seed(1000 + rank)
    net = torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.ReLU(), torch.nn.Linear(32, 4))
    local_params = [p.detach().flatten().tolist() for p in net.parameters()]

    ddp_net = wrap_model_ddp(net, torch.device("cpu"), pre_broadcast=True)
    wrapped_params = [p.detach().flatten().tolist() for p in ddp_net.parameters()]
    del ddp_net

    with open(os.path.join(tmp, f"rank{rank}.json"), "w", encoding="utf-8") as f:
        json.dump({"local_params": local_params, "wrapped_params": wrapped_params}, f)

    dist.barrier()
    dist.destroy_process_group()


def _shard_audit_worker(rank: int, world: int, port: int, tmp: str) -> None:
    """One rank of the sharding audit: records consumed sample indices per
    epoch while run_ddp_fit drives SAITS, then dumps them for the parent.
    """
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    os.environ["LOCAL_RANK"] = str(rank)
    set_random_seed(2023)

    rng = np.random.default_rng(2023)
    train_set, _ = _make_tiny_imputation_set(rng, n_samples=N_AUDIT_SAMPLES)

    from pypots.imputation.saits.data import DatasetForSAITS

    audit = _IndexAuditingDataset(DatasetForSAITS(train_set, return_X_ori=False, return_y=False))

    # connect run_ddp_fit's injected samplers to the audit dataset: for OUR
    # audit dataset, return an on_epoch callback so each sampler iteration
    # first stamps the epoch counter into the audit (train loader only, since
    # val is None below)
    from pypots.utils import distributed as dist_utils

    original_ctx = dist_utils._sharded_dataloaders

    @contextlib.contextmanager
    def auditing_ctx():
        def on_sampler(dataset):
            if dataset is audit:
                return audit.on_sampler_epoch
            return None

        with original_ctx(on_sampler=on_sampler):
            yield

    dist_utils._sharded_dataloaders = auditing_ctx
    model = SAITS(
        n_steps=24,
        n_features=8,
        n_layers=1,
        d_model=32,
        n_heads=2,
        d_k=16,
        d_v=16,
        d_ffn=32,
        dropout=0.1,
        epochs=2,
        batch_size=8,
        patience=None,
        device="cpu",
        verbose=False,
    )
    # patch the SAITS fit dataset class so our auditing wrapper is used.
    # val_set=None keeps exactly ONE sharded loader (train) in play, so the
    # audit's epoch counter maps 1:1 onto training epochs.
    import pypots.imputation.saits.model as saits_model

    original_dataset_cls = saits_model.DatasetForSAITS
    saits_model.DatasetForSAITS = lambda *a, **k: audit
    try:
        run_ddp_fit(model, train_set, None)
    finally:
        saits_model.DatasetForSAITS = original_dataset_cls
        dist_utils._sharded_dataloaders = original_ctx

    flat = [i for order in audit.epoch_orders for i in order]
    with open(os.path.join(tmp, f"rank{rank}.json"), "w", encoding="utf-8") as f:
        json.dump({"indices": flat, "epoch_orders": audit.epoch_orders}, f)


def _early_stop_worker(rank: int, world: int, port: int, tmp: str) -> None:
    """One rank of the synchronized-early-stopping test: shard-local metrics
    are forced to disagree across ranks (rank-dependent deterministic loss
    offsets), yet the averaged metric must drive identical stop decisions.
    """
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    os.environ["LOCAL_RANK"] = str(rank)
    set_random_seed(2023)

    # capture the local epoch metrics the base loop computes, then offset them
    # per rank BEFORE the averaging: without the all-reduce, the injected
    # offsets alone would separate the ranks' best-epoch decisions (with
    # patience=1 they could even stop at different epochs, hanging the job)
    local_metrics = []
    synced_metrics = []
    original_sync = SAITS._sync_epoch_loss_if_ddp if hasattr(SAITS, "_sync_epoch_loss_if_ddp") else None
    assert original_sync is not None, "BaseNNModel must expose _sync_epoch_loss_if_ddp"

    def spy_sync(self, mean_loss):
        offset_loss = mean_loss + 2.0 * rank
        local_metrics.append(offset_loss)
        result = original_sync(self, offset_loss)
        synced_metrics.append(result)
        return result

    SAITS._sync_epoch_loss_if_ddp = spy_sync
    try:
        rng = np.random.default_rng(2023)
        train_set, val_set = _make_tiny_imputation_set(rng, n_samples=32)
        model = SAITS(
            n_steps=24,
            n_features=8,
            n_layers=1,
            d_model=32,
            n_heads=2,
            d_k=16,
            d_v=16,
            d_ffn=32,
            dropout=0.1,
            epochs=3,
            batch_size=8,
            patience=1,
            device="cpu",
            verbose=False,
        )
        run_ddp_fit(model, train_set, val_set)
    finally:
        SAITS._sync_epoch_loss_if_ddp = original_sync

    with open(os.path.join(tmp, f"rank{rank}.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_epoch": model.best_epoch,
                "epochs_ran": len(synced_metrics),
                "local_metrics": local_metrics,
                "synced_metrics": synced_metrics,
            },
            f,
        )


class TestDistributedMultiProcessCpu(unittest.TestCase):
    def setUp(self):
        set_random_seed()
        if sys.platform == "win32":
            self.skipTest("torch.distributed TCPStore hangs on Windows; run this on Linux/Unix")

    def test_0_run_ddp_fit_two_ranks(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        mp.spawn(_cpu_ddp_worker, args=(2, port), nprocs=2, join=True)

    def test_1_sharding_is_disjoint_and_complete(self):
        """The DataLoader patch must reach the loaders fit() actually builds:
        within each epoch, the two ranks' consumed sample indices must partition
        the dataset (empty intersection, full union); across epochs the shard
        order must be re-shuffled (DistributedSampler's set_epoch contract).
        """
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(_shard_audit_worker, args=(2, port, tmp), nprocs=2, join=True)
            seen = {}
            for rank in range(2):
                with open(os.path.join(tmp, f"rank{rank}.json"), encoding="utf-8") as f:
                    seen[rank] = json.load(f)
            orders0, orders1 = seen[0]["epoch_orders"], seen[1]["epoch_orders"]
            assert len(orders0) == len(orders1) >= 2, (
                f"expected both ranks to log 2 epochs, got {len(orders0)}/{len(orders1)}"
            )
            for epoch, (o0, o1) in enumerate(zip(orders0, orders1), start=1):
                union = sorted(set(o0) | set(o1))
                inter = sorted(set(o0) & set(o1))
                assert union == list(range(N_AUDIT_SAMPLES)), (
                    f"epoch {epoch}: union must cover all samples, got {len(union)}"
                )
                assert inter == [], f"epoch {epoch}: shards must be disjoint, got {len(inter)} shared samples"
            # per-epoch reshuffling: the same rank's two epochs must visit its
            # shard in a different order
            assert orders0[0] != orders0[1], "epoch 1 and 2 shard order identical on rank 0"

    def test_2_early_stopping_is_synchronized(self):
        """With patience set, the stop decision must be identical on every rank
        even when their shard-local metrics genuinely disagree: rank-dependent
        offsets are injected before the averaging, the local metrics must
        actually diverge, and the all-reduced metric must then drive identical
        stop decisions — no rank exits the loop while others still expect its
        collectives (this used to hang).
        """
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(_early_stop_worker, args=(2, port, tmp), nprocs=2, join=True)
            decisions = {}
            for rank in range(2):
                with open(os.path.join(tmp, f"rank{rank}.json"), encoding="utf-8") as f:
                    decisions[rank] = json.load(f)
            # the injected rank offsets must make the *local* metrics differ
            for epoch in range(min(len(decisions[0]["local_metrics"]), len(decisions[1]["local_metrics"]))):
                assert decisions[0]["local_metrics"][epoch] != decisions[1]["local_metrics"][epoch], (
                    f"injected offsets failed to diverge at epoch {epoch}: the test would validate nothing"
                )
            # ...while the all-reduced metric stays identical on every rank
            assert decisions[0]["synced_metrics"] == decisions[1]["synced_metrics"], (
                "all-reduced epoch metrics diverged across ranks"
            )
            assert decisions[0]["best_epoch"] == decisions[1]["best_epoch"], "best_epoch diverged across ranks"
            assert decisions[0]["epochs_ran"] == decisions[1]["epochs_ran"], "rank exited the loop at a different epoch"

    def test_3_different_seeds_start_identical(self):
        """Two ranks initialized with deliberately different seeds must hold
        identical parameters immediately after DDP wrapping: on CPU/gloo
        wrap_model_ddp retains DDP's own init sync (the pre-broadcast is
        accelerator-only), and that sync broadcasts parameters AND buffers
        from rank 0 — the exact gap the second review flagged.
        """
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(_different_seeds_worker, args=(2, port, tmp), nprocs=2, join=True)
            states = {}
            for rank in range(2):
                with open(os.path.join(tmp, f"rank{rank}.json"), encoding="utf-8") as f:
                    states[rank] = json.load(f)
            # sanity: the local (pre-wrap) weights must genuinely differ —
            # otherwise this test would validate nothing
            assert states[0]["local_params"] != states[1]["local_params"], (
                "per-rank seeds failed to produce different initial weights"
            )
            # the wrapped parameters must be identical on both ranks
            assert states[0]["wrapped_params"] == states[1]["wrapped_params"], (
                "DDP init did not synchronize differently-seeded parameters across ranks"
            )

    def test_4_checkpoint_saving_is_rank0_only_and_unwrapped(self):
        """Under DDP, automatic checkpointing must (1) run on rank 0 only —
        every rank writing the same path is a race — and (2) save the
        unwrapped net's state dict (no "module." prefix), so the file loads
        directly into a plain single-process PyPOTS model. A fresh SAITS
        instance loads the saved file and predicts with it at the end.
        """
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(_checkpoint_worker, args=(2, port, tmp), nprocs=2, join=True)
            # (1) exactly one model checkpoint in the whole saving tree, written
            # by rank 0 only — a non-zero rank saving as well would produce a
            # second timestamp dir / second model file. (tensorboard event
            # files also carry the .pypots suffix, one per rank's writer, and
            # are harmless — filter to the model file by exact name)
            shared_dir = os.path.join(tmp, "shared_saving")
            checkpoints = [
                os.path.join(root, name)
                for root, _, names in os.walk(shared_dir)
                for name in names
                if name == "SAITS.pypots"
            ]
            assert len(checkpoints) == 1, (
                f"rank-0-only saving must produce exactly one model checkpoint, found {checkpoints}"
            )
            # (2) the saved state dict must carry no "module." prefix and must
            # load into a plain (unwrapped) model
            saved_path = checkpoints[0]
            from pypots.utils.checkpoint import load_checkpoint

            loaded = load_checkpoint(saved_path)
            training = loaded["metadata"]["training"]
            assert training["execution"]["distributed_strategy"] == "ddp"
            assert training["execution"]["world_size"] == 2
            assert training["result"]["status"] == "completed"
            assert training["snapshot"]["saved_epoch"] == training["model_selection"]["best_epoch"]
            monitor = training["model_selection"]["monitor"]["split"]
            if monitor == "validation":
                assert training["snapshot"]["metrics"]["training_loss"] is None
            state_keys = list(loaded["model_state_dict"].keys())
            assert not any(k.startswith("module.") for k in state_keys), (
                "checkpoint saved under DDP must contain the unwrapped net's state dict"
            )
            rng = np.random.default_rng(2023)
            train_set, _ = _make_tiny_imputation_set(rng)
            plain_model = SAITS(
                n_steps=24,
                n_features=8,
                n_layers=1,
                d_model=32,
                n_heads=2,
                d_k=16,
                d_v=16,
                d_ffn=32,
                dropout=0.1,
                epochs=1,
                batch_size=16,
                patience=None,
                device="cpu",
                verbose=False,
            )
            plain_model.load(saved_path)
            out = plain_model.predict({"X": train_set["X"][:4]})["imputation"]
            assert out.shape == (4, 24, 8) and np.isfinite(out).all()


# NPU-specific tests below: they exercise the real torch_npu path and are skipped
# automatically when no Ascend NPU is visible (e.g. the CPU-only CI runners).
# Multi-rank HCCL training is verified via torchrun — see the DDP recipe on the
# NPU support doc page; pytest itself always runs single-process.
@pytest.mark.npu
class TestNpuDistributed(unittest.TestCase):
    def setUp(self):
        if not NPU_AVAILABLE:
            self.skipTest("No Ascend NPU visible in this environment")
        set_random_seed()

    def test_0_helpers_default_to_single_process_on_npu(self):
        # under plain pytest (no torchrun) the helpers must stay single-process
        assert ddp_is_initialized() is False
        assert ddp_rank() == 0
        assert ddp_world_size() == 1
        assert init_distributed(device_type="npu") is False

    def test_1_rank_local_device_npu_passthrough(self):
        # without a process group, the model's own device comes back unchanged
        dev = torch.device("npu:0") if torch.npu.is_available() else torch.device("npu")
        assert rank_local_device(dev) == dev

    def test_2_hccl_epoch_metric_sync(self):
        """Actual HCCL epoch-metric synchronization, as run_ddp_fit performs
        per training epoch: two torchrun-launched ranks all-reduce their
        rank-local float through all_reduce_mean on real HCCL and must agree
        on the mean — validating the reduction device (rank-local NPU, not
        CPU) and dtype (float32) choices the backend dictates.
        """
        worker = (
            "import json, os\n"
            "from pypots.utils.distributed import init_distributed, all_reduce_mean, ddp_rank\n"
            "assert init_distributed(device_type='npu')\n"
            "local = 1.0 + ddp_rank()\n"
            "mean = all_reduce_mean(local)\n"
            "assert abs(mean - 1.5) < 1e-6, f'expected mean 1.5, got {mean}'\n"
            "out_dir = os.environ['HCCL_SYNC_OUT']\n"
            "with open(os.path.join(out_dir, f'result_rank{ddp_rank()}.json'), 'w', encoding='utf-8') as f:\n"
            "    json.dump({'rank': ddp_rank(), 'local': local, 'mean': mean}, f)\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "hccl_sync_worker.py")
            with open(script, "w", encoding="utf-8") as f:
                f.write(worker)
            # co-tenant hosts run other HCCL jobs that bind the default
            # socket port (EI0020 "port 16666 already bound") — pick a fresh
            # port range per test invocation so the communication domain can
            # always be established
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                probe_port = s.getsockname()[1]
            port_range = f"{probe_port}-{probe_port + 63}"
            env = dict(os.environ, HCCL_SYNC_OUT=tmp, HCCL_NPU_SOCKET_PORT_RANGE=port_range)
            import subprocess

            proc = subprocess.run(
                [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2", script],
                env=env,
                check=False,  # the returncode is asserted below with full stdout/stderr context
                capture_output=True,
                text=True,
                timeout=300,
            )
            assert proc.returncode == 0, f"torchrun HCCL sync failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            for rank in range(2):
                with open(os.path.join(tmp, f"result_rank{rank}.json"), encoding="utf-8") as f:
                    result = json.load(f)
                assert result["rank"] == rank
                assert abs(result["mean"] - 1.5) < 1e-6, f"rank {rank} got mean {result['mean']}, expected 1.5"
