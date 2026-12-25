"""Transfer train-only gaps to the observed portion of an imputation evaluation split."""

from collections import Counter

import numpy as np
from ai4ts.evaluation.imputation import (
    build_causal_queries,
    check_causal_queries,
    positions_from_mask,
    prepare_imputation,
)
from ai4ts.evaluation.imputation import build_positions as fixed_positions

from pypots.utils.refusals import refusal


def _no_natural_gaps(message):
    return refusal(
        ValueError(message), "HOLDOUT_DECLARATION_INVALID", variant="too_few_gaps", details={"field": "pattern"}
    )


def _training_patterns(train):
    events = Counter()
    lengths = {feature: Counter() for feature in train.features}
    for _, indices in train.entity_indices():
        gaps = []
        for feature, column in enumerate(~np.isfinite(train.values[indices].T)):
            for start, end in np.flatnonzero(np.diff(np.r_[False, column, False])).reshape(-1, 2):
                gaps.append((int(start), int(end), feature))
                lengths[train.features[feature]][str(end - start)] += 1
        event_start = event_end = 0
        event = []
        for start, end, feature in sorted(gaps):
            if start >= event_end:
                if event:
                    events[tuple(event)] += 1
                event_start, event_end, event = start, end, []
            else:
                event_end = max(event_end, end)
            event.append((feature, start - event_start, end - start))
        if event:
            events[tuple(event)] += 1
    if sum(events.values()) < 2:
        raise _no_natural_gaps(
            "To score the methods, known values are hidden in the pattern of the gaps of the training period. That needs "
            f"at least two gaps there, and it has {sum(events.values())}."
        )
    groups = Counter()
    for event, count in events.items():
        group = tuple(train.features[index] for index in sorted({feature for feature, _, _ in event}))
        groups[group] += count
    return events, {
        "gap_lengths": {name: dict(counts) for name, counts in lengths.items()},
        "co_missing_groups": [{"features": list(group), "events": count} for group, count in sorted(groups.items())],
    }


def _starts(pattern, prefix, rng):
    candidates = []
    width = max(offset + length for _, offset, length in pattern)
    for entity, missing in enumerate(prefix):
        size = len(missing) - 1
        starts = np.arange(max(0, size - width + 1))
        for feature, offset, length in pattern:
            left = np.maximum(starts + offset - 1, 0)
            right = np.minimum(starts + offset + length + 1, size)
            starts = starts[missing[right, feature] == missing[left, feature]]
        candidates.extend(zip([entity] * len(starts), starts.tolist()))
    rng.shuffle(candidates)
    return candidates


def _natural_mask(split, eligible, events, rate, rng):
    indices = [index for _, index in split.entity_indices()]
    prefixes = [
        np.vstack((np.zeros(eligible.shape[-1], dtype=int), (~eligible[index]).cumsum(axis=0))) for index in indices
    ]
    placed = [np.zeros_like(eligible[index]) for index in indices]
    mask = np.zeros_like(eligible)
    remaining = max(1, round(int(eligible.sum()) * rate))
    choices = list(events.elements())
    starts = {}
    exhausted = set()
    while remaining > 0 and choices:
        rng.shuffle(choices)
        for pattern in choices:
            if pattern in exhausted:
                continue
            cost = sum(length for _, _, length in pattern)
            if cost >= 2 * remaining and mask.any():
                exhausted.add(pattern)
                continue
            if pattern not in starts:
                starts[pattern] = _starts(pattern, prefixes, rng)
            candidates = starts[pattern]
            while candidates:
                entity, start = candidates.pop()
                occupied = placed[entity]
                if any(
                    occupied[max(0, start + offset - 1) : start + offset + length + 1, feature].any()
                    for feature, offset, length in pattern
                ):
                    continue
                for feature, offset, length in pattern:
                    rows = slice(start + offset, start + offset + length)
                    occupied[rows, feature] = True
                    window, step = indices[entity]
                    mask[window[rows], step[rows], feature] = True
                remaining -= cost
                break
            else:
                exhausted.add(pattern)
            if remaining <= 0:
                break
        choices = [pattern for pattern in choices if pattern not in exhausted]
    return mask


def build_positions(
    source,
    plan,
    role,
    *,
    rate=None,
    pattern="points",
    block_length=None,
    seed=None,
    train=None,
    context="retrospective",
    delay=0,
):
    """Build evaluation masks without changing the model's training inputs."""
    if pattern != "natural":
        return fixed_positions(
            source,
            plan,
            role,
            rate=rate,
            pattern=pattern,
            block_length=block_length,
            seed=seed,
            context=context,
            delay=delay,
        )
    if role not in ("val", "test"):
        raise ValueError("Natural imputation holdout requires role 'val' or 'test'.")
    rate = plan["parameters"]["missing_rate"] if rate is None else rate
    seed = plan["parameters"]["seed"] if seed is None else seed
    if not 0 < rate < 1 or type(seed) is not int or not 0 <= seed <= 2**32 - 1 or block_length is not None:
        raise refusal(
            ValueError("Natural holdout requires a rate in (0, 1), a uint32 seed, and no block length."),
            "HOLDOUT_DECLARATION_INVALID",
            variant="recover",
            details={
                "field": "rate"
                if not 0 < rate < 1
                else "seed"
                if type(seed) is not int or not 0 <= seed <= 2**32 - 1
                else "block_length"
            },
        )
    train = prepare_imputation(source, plan, "train") if train is None else train
    events, summary = _training_patterns(train)
    split = prepare_imputation(source, plan, role)
    valid = split.rows >= 0
    eligible = np.isfinite(split.values) & valid[..., None]
    role_seed = np.random.SeedSequence([seed, ("train", "val", "test").index(role)])
    mask = _natural_mask(split, eligible, events, rate, np.random.default_rng(role_seed))
    held_out, observed = int(mask.sum()), int(eligible.sum())
    if not held_out:
        raise _no_natural_gaps(f"No gap like those of the training period fits the observed {role} values.")
    settings = {
        "role": role,
        "rate": float(rate),
        "realised_rate": held_out / observed,
        "pattern": pattern,
        "block_length": None,
        "seed": seed,
        **summary,
    }
    return positions_from_mask(split, mask, plan, settings, context=context, delay=delay)


def evaluation_inputs(source, plan, role, train, settings):
    """Bind the evaluation positions to the inputs and their optional causal check."""
    positions, split = build_positions(source, plan, role, train=train, **settings)
    if positions.settings.get("context") != "causal":
        return positions, split, None
    queries = build_causal_queries(
        source, plan, role, positions, window=train.values.shape[1], delay=positions.settings["delay"]
    )
    return positions, queries, check_causal_queries(source, plan, positions, queries)
