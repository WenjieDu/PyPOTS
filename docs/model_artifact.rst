Model artifact specification
============================

Design baseline for issues #959 (content, restoration and diagnostics) and
#934 (secure serialization and trust boundaries). Both issues use one file
format and have independent acceptance criteria. This specification describes
the target version 1 contract; implementation and qualification are incremental.

Physical format and trust boundary
----------------------------------

A new ``.pypots`` file is a single safetensors file. The safetensors string
metadata contains ``format: pypots-safetensors-v1`` and ``metadata`` (a JSON
object encoded as a string). The format identifier is independent of the
PyPOTS package version. The JSON is bounded to 1 MiB, uses finite JSON values
only, rejects duplicate keys, and contains no serialized Python objects.
Tensors use contiguous CPU storage. Complex64/complex128 are represented as
real/imaginary pairs; their logical identity is recorded in state metadata.
Sparse, quantized and other unsupported custom states are rejected explicitly.

Default reading must never call pickle or torch.load. A legacy PyTorch file
requires an explicit trusted-only opt-in; malformed or unsupported new files
never fall back to legacy deserialization. Inspection is read-only and
requires neither model construction nor network access. The model registry,
not file-controlled imports, defines the set of restorable implementations.

Checkpoint entry points
-----------------------

Instance saves and training saves, including those started by
``pypots-cli train``, write PyPOTS artifacts to local paths. Instance loading,
inspection, and CLI prediction read local files that the caller supplies.
A file kept on a local disk may still have come from an untrusted source.

Forecasting and imputation backtests on the separate backtest branch write
local PyPOTS artifacts during candidate evaluation and read them for held-out
prediction. Backtest receipts and checksums cover reproducibility. Apply the
same provenance check before migrating an older saved candidate for reuse.

Pretrained inputs have separate producers and entry points. MOMENT-1 reads
Hugging Face config and safetensors files. GPT4TS, TimeLLM, and legacy MOMENT
backbones fetch or reuse separately distributed Hugging Face weights. TS-ICL
loads an official digest-pinned checkpoint from the Hub or from disk, with
an explicit trust decision for custom files.

JSON contract
-------------

All nine namespaces are required JSON objects. Unknown or inapplicable values
are null, not invented defaults; empty arrays indicate known empty sets.
The following names and meanings are the v1 design baseline. Automatic
capture must be backed by evidence from the actual lifecycle. Optional
information cannot be used as a restoration input unless validated.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Namespace
     - Fields and semantics
   * - format
     - name (pypots), version (1), artifact_type (model), serialization
       (safetensors), metadata_encoding (json).
   * - identity
     - artifact_id (UUID per save), training_run_id and parent_artifact_id
       (UUID or null). A copied file retains its artifact identity.
   * - model
     - name and task (strings or null if unknown), model_type,
       learning_paradigm, hyperparameters (captured constructor configuration
       or null), parameters (total/trainable counts or null), restoration
       (explicit capability and reasons). Task and name identify a trusted
       registry entry; display metadata is never an import path.
   * - training
     - config, execution, result, model_selection, snapshot, stages
       (objects or null; stages an array or null). See lifecycle below.
   * - data
     - input_contract, output_contract, training_dataset, validation_dataset,
       feature_names, sampling_frequency, preprocessing (optional).
       User-supplied descriptions are not evidence of actual preprocessing.
   * - environment
     - software (package versions), platform (OS and architecture),
       accelerator (known relevant runtime information or null).
       Environment describes the save process, not necessarily the original
       training process; do not treat differing versions as automatic failure.
   * - provenance
     - created_timestamp, training_started_timestamp,
       training_finished_timestamp, save_timestamp, timezone,
       utc_offset_at_save, pypots_git_commit, pretrained_backbones, migration.
       All timestamps are UTC ISO 8601; timezone is an IANA identifier or null
       and the offset is the actual offset at save time.
   * - state
     - type (full, partial, or unknown), tensor_count, tensor_size_bytes
       (stored bytes), dtypes (logical tensor types), omitted_keys,
       external_dependencies, complex_keys, module_versions and integrity.
       The codec validates the tensor directory; partial state requires
       explicit omitted keys and verified restoration requirements.
   * - user_metadata
     - User-provided JSON object, never interpreted as code or constructor
       configuration.

Training lifecycle
------------------

Capture configuration at the start of each fit, not from mutated runtime
attributes when saving. Record actual completed epochs and steps and the
selection metric, split and direction. In particular:

* config: max_epochs, batch_size, random_seed, optimizer, lr_scheduler,
  initial_learning_rates (observed optimizer parameter-group learning rates),
  training_loss, validation_metric, early_stopping (enabled, original
  patience, min_delta if supported), amp_enabled, deterministic.
* execution: device_type, distributed_strategy, world_size, precision.
* result: status, stop_reason, completed_epochs, global_step,
  duration_seconds. Status is not_started, in_progress, completed,
  interrupted, pruned, failed, not_applicable or unknown. Stop reason is
  null for unfinished/non-applicable runs; otherwise max_epochs,
  early_stopping, user_interrupt, trial_pruned, exception or unknown.
* model_selection: monitor (split, metric, mode min/max), best_epoch,
  best_metric_value.
* snapshot: saved_epoch, saving_strategy, is_best, metrics associated with
  the actual weights. A snapshot during training is not a final run result.
* stages: optional sequence of separately observed stages for complex models.

For max_epochs=100 and patience=10, a final best artifact might record
completed_epochs=86, best_epoch=76 and saved_epoch=76. An epoch-86
intermediate artifact is different. Do not infer saved_epoch from best_epoch
or claim a validation metric when only training loss was observed. For
DDP, only the synchronized selection metric is reported as a global metric;
other rank-local metrics are null. A
zero-shot model has no training lifecycle to invent. On a repeated fit,
create a new run ID and reset lifecycle tracking. Training history and the
current snapshot must remain consistent with loaded or externally changed
weights. Constructor metadata records actual supplied/default arguments before
the constructor modifies them; runtime output paths, arbitrary free text and
unregistered objects are excluded. Missing reconstruction parameters are
explicitly listed. A newly captured constructor is not by itself evidence of
automatic restoration support.

Compatibility and integrity
---------------------------

Static diagnostics distinguish format, schema, registered model and
constructor compatibility, environment, and external dependencies. Runtime
weight compatibility is not_checked until actual loading. Stable result
states are compatible, warning, incompatible, unknown and not_checked;
stable codes accompany actionable messages.

Integrity verification is opt-in and must specify the exact digest scope,
algorithm and representation. The target v1 digest scope is the raw
safetensors data section (bytes after the 8-byte little-endian header length
and header). A missing digest is not_checked, never a pass. An embedded hash
does not authenticate the artifact or its metadata.

Public API
----------

The target interfaces are:

.. code-block:: python

   model.save("model.pypots", metadata={"experiment_name": "baseline"})
   metadata = pypots.inspect_model("model.pypots")
   report = pypots.inspect_model(
       "model.pypots", check_compatibility=True, verify_integrity=True
   )
   restored = pypots.load_model("model.pypots", device="cpu")

Basic inspection returns the metadata object; requested diagnostics return
a report containing metadata and the requested check results. The CLI should
reuse these APIs, provide JSON output, and support configuration-free
prediction for restorable artifacts. Existing instance-level load remains
available. Restoration must fail explicitly when required constructor values,
custom components or external weights cannot be resolved. No implicit
downloads, filesystem writes from artifact settings, arbitrary imports, or
dependency installation. Runtime device and output settings are local choices.

Evolution and scope
-------------------

Do not publish a second competing schema for #934. The pre-release draft
codec can evolve before the first public release; published incompatible
format changes require a new version and documented migration. Legacy
PyTorch artifacts are not v1 files. Compatibility tests must cover both
supported CI runtime baselines and representative standard, complex and
pretrained models. Exact training resumption (optimizer/scheduler/RNG state),
raw datasets, signatures, and remote registries are out of scope.

Automatic collection excludes credentials, raw data, environment variables,
absolute paths and machine identifiers. User metadata is explicit and should
not contain secrets. No artifact is a sandbox.
