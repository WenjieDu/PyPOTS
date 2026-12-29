Model artifact specification
============================

Design baseline for issues #959 (content, restoration and diagnostics) and
#934 (secure serialization and trust boundaries). Both issues use one file
format and have independent acceptance criteria. This document specifies
version 1 and its save, inspection, and restoration paths.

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

PyPOTS reads the safetensors header and decodes its JSON independently of
PyTorch pickle serialization. Default loading refuses legacy PyTorch files.
Malformed or unsupported artifacts fail before model weights are applied.
Inspection reads the header without building the model or using the network.
The local model registry defines which constructors can restore an artifact.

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
backbones prefer safetensors for separately distributed Hugging Face weights.
They can use the existing PyTorch binary weights with restricted loading on
PyTorch 2.6+ and Transformers 4.57.6+. Older combinations require safetensors.
TS-ICL loads an official revision- and digest-pinned checkpoint from the Hub
or from disk. A custom TS-ICL checkpoint requires explicit trust.

Backbone provenance records the Hugging Face repository, the resolved commit
hash and the SHA256 of each weight file. For sharded models, there is one entry
per weight shard. The checksum covers the whole source file before any model
truncation or fine-tuning. A trusted TS-ICL file supplied directly from disk
can have only a local filename and checksum if its upstream source is unknown.

JSON contract
-------------

All nine namespaces are required JSON objects. Unknown or inapplicable values
are null, not invented defaults; empty arrays indicate known empty sets.
The following names and meanings define the v1 contract. PyPOTS records
training fields when the corresponding lifecycle events are observed.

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
       Each pretrained backbone records a source, identifier, revision and a
       list of files with filename and SHA256. A missing revision is null.
   * - state
     - type (full, partial, or unknown), tensor_count, tensor_size_bytes
       (stored bytes), dtypes (logical tensor types), omitted_keys,
       external_dependencies, complex_keys, module_versions and integrity.
       The codec validates tensor counts, bytes, logical dtypes, and the
       declared omissions. When known, external weight declarations record
       the source, identifier and revision. Instance loading checks them
       against the supplied model before replacing any weights. If file
       digests are present, they must match as well.
   * - user_metadata
     - User-provided JSON object, never interpreted as code or constructor
       configuration.

Training lifecycle
------------------

Capture configuration at the start of each fit, not from mutated runtime
attributes when saving. Record actual completed epochs and steps and the
selection metric, split and direction. In particular:

* config: max_epochs, training_time_limit (seconds or null), batch_size,
  random_seed (last seed passed to ``set_random_seed`` before training, or null if never called), optimizer, lr_scheduler,
  initial_learning_rates (observed optimizer parameter-group learning rates),
  training_loss, validation_metric, early_stopping (enabled, original
  patience, min_delta if supported), amp_enabled, deterministic.
* execution: device_type, distributed_strategy, world_size, precision.
* result: status, stop_reason, completed_epochs, global_step,
  duration_seconds. A failed run can also carry the exception type and
  message. Status is not_started, in_progress, completed,
  interrupted, pruned, failed, not_applicable or unknown. Stop reason is
  null for unfinished/non-applicable runs; otherwise max_epochs,
  early_stopping, time_limit, user_interrupt, trial_pruned, exception or unknown.
* model_selection: monitor (split, metric, mode min/max), best_epoch,
  best_metric_value.
* snapshot: saved_epoch, saving_strategy, is_best, metrics associated with
  the actual weights. A snapshot during training is not a final run result.
* stages: optional sequence of separately observed stages for complex models.

For max_epochs=100 and patience=10, a final best artifact might record
completed_epochs=86, best_epoch=76 and saved_epoch=76. An epoch-86
intermediate artifact is different. Do not infer saved_epoch from best_epoch
or claim a validation metric when only training loss was observed. For
DDP, the synchronized selection metric represents the global metric.
Other rank-local metrics are null. The recorder covers the standard, USGAN,
CRLI, VaDER and LIFT-S loops. VaDER counts main-phase batches in the artifact
and keeps a separate TensorBoard step counter for pretraining. LIFT-S
reports training loss for selection. Zero-shot models have null training
fields. On a repeated fit,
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

Integrity verification is opt-in. SHA256 is encoded as lowercase hexadecimal.
The v1 digest scope is the raw
safetensors data section (bytes after the 8-byte little-endian header length
and header). A missing digest is not_checked, never a pass. An embedded hash
does not authenticate the artifact or its metadata.

Public API
----------

The Python API supports instance-level save and artifact-only inspection and loading.

.. code-block:: python

   model.save("model.pypots", metadata={"experiment_name": "baseline"})
   metadata = pypots.inspect_model("model.pypots")
   report = pypots.inspect_model(
       "model.pypots", check_compatibility=True, verify_integrity=True
   )
   restored = pypots.load_model("model.pypots", device="cpu")

For TRMF, use ``model.load(path)`` on an instance with matching settings.
The checkpoint stores the fitted factors ``F`` and ``W`` and the ordered lags.
Prediction estimates a new latent series for each input length. Keep variables
in training order. If an older checkpoint lacks factors, fit again and save
a new checkpoint. TRMF does not support ``pypots.load_model``.

A TS2Vec classifier fits its classifier on the representations of the training
samples, so its checkpoint stores them with the labels. If a checkpoint lacks
them, fit again and save a new one.

Basic inspection returns the metadata object. With compatibility or integrity
checks enabled, it returns ``metadata`` and a ``compatibility`` object
containing ``status``, ``checks``, and ``diagnostics``. For an invalid
header, unsupported format, or legacy file, a compatibility report contains
null metadata and one diagnostic. Version changes are warnings. Missing,
renamed, or unknown constructor options are reported separately. Runtime
tensor compatibility is validated by loading the artifact.

Each diagnostic has ``severity`` (``error``, ``warning`` or ``info``),
``origin``, ``category``, ``reason``, ``message`` and, where it has facts to
give, ``details``. Branch on ``reason`` and ``details``, never on the message.
The parameter checks compare the recorded constructor arguments with the
installed model class. A failure shows that this installation cannot restore
the artifact, not which side changed, so these reasons are ``ENVIRONMENT``.

.. list-table::
   :header-rows: 1

   * - Reason
     - Check
     - Severity
     - Category
   * - ``ARTIFACT_METADATA_INVALID``
     - metadata
     - error
     - INPUT
   * - ``ARTIFACT_PAYLOAD_INVALID``
     - format
     - error
     - INPUT
   * - ``ARTIFACT_FORMAT_UNSUPPORTED`` (a newer format)
     - format
     - error
     - ENVIRONMENT
   * - ``ARTIFACT_FORMAT_LEGACY``
     - format
     - error
     - INPUT
   * - ``MODEL_IDENTITY_MISSING``
     - architecture
     - error
     - INPUT
   * - ``MODEL_NOT_REGISTERED``
     - architecture
     - error
     - ENVIRONMENT
   * - ``MODEL_NAME_CHANGED``
     - architecture
     - warning
     - ENVIRONMENT
   * - ``MODEL_PARAMETER_MISSING``, ``MODEL_PARAMETER_UNKNOWN``,
       ``MODEL_PARAMETER_INVALID``
     - architecture; ``details`` give ``parameter``, ``check``,
       ``recorded_version`` and ``installed_version``
     - error
     - ENVIRONMENT
   * - ``MODEL_PARAMETER_UNSAFE``
     - architecture
     - error
     - INPUT
   * - ``MODEL_RESTORATION_UNSUPPORTED``
     - architecture; ``details.limit`` explains why
     - error
     - INPUT
   * - ``DEPENDENCY_VERSION_CHANGED``
     - environment; ``details.dependency`` names the package
     - warning
     - ENVIRONMENT
   * - ``DEPENDENCY_MISSING``
     - environment
     - warning
     - ENVIRONMENT
   * - ``EXTERNAL_WEIGHTS_REQUIRED``
     - external_dependencies (inconclusive)
     - warning
     - ENVIRONMENT
   * - ``ARTIFACT_DIGEST_MISMATCH``
     - integrity
     - error
     - INPUT
   * - ``ARTIFACT_DIGEST_MISSING``
     - integrity, requested but not executed
     - error
     - INPUT

``load_model`` and ``inspect_model`` raise their usual exception types. Each
refusal also carries ``origin``, ``category``, ``reason`` and ``details``
attributes with the values above; a file that exists but cannot be read is
``FILE_INACCESSIBLE`` (``ENVIRONMENT``).

``load_model`` uses CPU by default. It restores registered models with full
tensor state and supported constructor arguments. A registered model can
reconstruct known optimizer and criterion configuration with fresh runtime
state. Create an instance explicitly when restoration needs a pretrained
backbone, custom training components, partial state, or an unsupported
constructor value. A partial artifact with a recorded revision requires the
matching revision in that instance. ``load_model`` does not restore classification
TS2Vec: create an instance and call ``load``, which also restores the training
representations that its classifier needs.

Trusted applications can call
``pypots.register_model_restorer(task, model_class, factory=..., aliases=...)``
to register a ``BaseModel`` subclass and a callable with the same captured
constructor keyword arguments. Aliases identify former names of the same
architecture. The application validates its custom configuration and manages
its factory's external dependencies. The registry lives in the current
Python process. Artifact data cannot register a factory or change local
runtime settings such as output paths.

CLI and legacy migration
------------------------

.. code-block:: console

   pypots-cli model inspect --path model.pypots --check-compatibility --verify-integrity --json
   pypots-cli predict --model_path model.pypots --test_set test.h5 --device cpu
   pypots-cli predict --model_path model.pypots --test_set test.h5 --config model.yaml

In generation 1 JSON, check the complete training outcome or verified detail.
Training and prediction have no stage. Choose an existing, usable written
``model`` in ``data.artifacts`` by its path and base. Training can skip saving or
write several checkpoints. Preserve trusted spec or class arguments for reuse.
Check ``data.predictions`` by key and shape and use the written ``predictions``
artifact when an H5 was requested.

The text inspection output includes tensor names and shapes from the header.
In a marked ``--json`` response, inspect envelope ``status`` and
``diagnostics``. Inspection has no lifecycle stage. Use a complete response
or verify the detail with ``pypots.utils.tsa_cli_core.load_child``.
The read model in ``data.artifacts`` identifies the inspected file.
A validated v1 header supplies ``data.identity`` with lineage, model, task,
format version, software rows by package, state type and declared restoration
support. This can survive a failed integrity check. It does not prove that
weights can be loaded. For full metadata use Python's ``inspect_model``.
Trusted legacy descriptions may supply ``data.legacy`` only.

Read ``data.checks`` as an ordered list on success and on checker failure.
Each requested ``check`` has a ``state`` (passed, findings, not_executed or
inconclusive), compatibility value and error and warning counts. A blocked
check can name its prerequisite in ``blocked_by``. No checks requested
gives an empty list on success. A refusal before the checker runs has no
check rows. Error findings give exit code 1. Configuration-based
prediction continues to use the supplied model constructor settings.

For a legacy file whose provenance you have verified, construct the matching
model and migrate it to a new file.

.. code-block:: python

   model.load("trusted-old.pypots", trusted_legacy=True)
   model.save("migrated.pypots")
   pypots.load_model("migrated.pypots")

Many models were corrected after PyPOTS 2.1 and compute differently now. Loading a
file from 2.1 or earlier into one of them is refused with
``MODEL_COMPUTATION_CHANGED``: train the model again, or use the file with the
version that saved it. The ``channel_independence`` of TimeMixer was ``False``
by default and is ``True`` now. If such a file records another value than the
instance has, the refusal names the value to pass. The same holds for
``apply_nonstationary_norm``, there in files of every version.

The trust flag can execute code and emits a warning. It supports the historical
PyPOTS full-module and state-dictionary formats. The configured ``predict``
command and descriptive legacy ``model inspect`` accept ``--trusted-legacy``. A full-module legacy file that cannot be inspected as a state dictionary
reports ``ARTIFACT_FORMAT_LEGACY`` (``INPUT``, exit 1); the flag never authorizes
trusting an untrusted file. Static compatibility and integrity checks require
new-format artifacts and cannot be combined with trusted legacy inspection.
Use instance loading for legacy full-module files. Tools that call
``torch.load`` directly must switch to the PyPOTS APIs to read new files.

Evolution and scope
-------------------

Published incompatible format changes require a new version and documented
migration. A v1 file carries model state and provenance for inference or
fresh training. Exact training resumption would also require optimizer and
scheduler runtime state, RNG state, and the original data.

A corrected architecture has other weights, so its earlier files are refused.
This holds for MICN (imputation and forecasting), M-RNN and SeFT: files saved
by PyPOTS 2.1 or earlier do not load, and the model has to be trained again.

Automatic collection excludes credentials, raw data, environment variables,
absolute paths and machine identifiers. User metadata is explicit and should
not contain secrets. No artifact is a sandbox.
