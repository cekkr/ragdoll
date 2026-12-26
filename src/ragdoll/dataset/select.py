"""Stratified subsets of a dataset: the selection step of a release.

``[curate.select]`` (``ragdoll.dataset.curate``) keeps ``size`` records after
all patches. Splits keep their assignment (records never move between splits);
the subset takes ``train_share`` / ``validation_share`` / ``test_share`` of
``size`` from the respective splits, and inside each split follows
:data:`STRATUM_SHARES`: 35% fictional-world records over the eight trace
patterns and the gold ``conflicting`` records, 45% MuSiQue traces over hop
counts (2/3/4 hops at about 50/30/20, deliberately more long chains than the
source, whose replay drops remove mostly 3- and 4-hop traces), half plain and
half counterfactual, and 20% KQA Pro traces by question (attribute 5%, entity
4%, relation 4%, comparison 3%, verify 3%, count 1%: relation and comparison
questions are two thirds of the converted KQA Pro records, so their shares are
capped). A stratum with too few records leaves its quota to the others of its
split. Earlier shares, recorded in each selection summary: ``agentic-1k-v2``
worlds 40%, MuSiQue 60%; ``agentic-1k-v3`` KQA Pro attribute 6%, entity 5%,
relation 5%, comparison 4% (no verify or count questions yet).

Records are taken in the order of ``sha256(seed:id)``, so the subset is stable
and spread over worlds and examples. One MuSiQue example appears at most once
(never both its plain and its counterfactual record), so the subset has as
many distinct questions as records from that source.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

from ragdoll.config import SelectConfig
from ragdoll.records import SPLITS, Record

WORLDS = "ragdoll.dataset.worlds"
SYNTH = "ragdoll.dataset.synth"
IMPORTERS = "ragdoll.dataset.importers"

#: Target share of each stratum inside a split (shares of absent strata are renormalized).
STRATUM_SHARES: dict[str, float] = {
    "worlds:known": 0.045,
    "worlds:chain": 0.04,
    "worlds:compare": 0.035,
    "worlds:missing": 0.045,
    "worlds:conflict": 0.045,
    "worlds:conflicting": 0.035,
    "worlds:inverse": 0.035,
    "worlds:lookup": 0.035,
    "worlds:procedure": 0.035,
    "musique:2hop": 0.11,
    "musique:2hop:cf": 0.11,
    "musique:3hop": 0.07,
    "musique:3hop:cf": 0.07,
    "musique:4hop": 0.045,
    "musique:4hop:cf": 0.045,
    "kqapro:attribute": 0.05,
    "kqapro:entity": 0.04,
    "kqapro:relation": 0.04,
    "kqapro:compare": 0.03,
    "kqapro:verify": 0.03,
    "kqapro:count": 0.01,
}

# Separate weights keep the published graph-only allocation unchanged.
CODE_SHARES = {"code:pitfall": 0.5, "code:plain": 0.5}

#: Equal weights inside a synth pool (facts per chain) and a WordNet pool (question language
#: and task). Like code, they never change an allocation without such records.
SYNTH_SHARES = {f"synth:{hops}hop": 0.2 for hops in range(1, 6)}
WORDNET_SHARES = {
    f"wordnet:{language}:{kind}": 1 / 6
    for language in ("eng", "ita", "spa")
    for kind in ("synonym", "translation")
}
EXTRA_SHARES = CODE_SHARES | SYNTH_SHARES | WORDNET_SHARES

#: KQA Pro question kind by the program's last KoPL function.
KQAPRO_KINDS = {
    "QueryAttr": "attribute",
    "What": "entity",
    "QueryRelation": "relation",
    "SelectBetween": "compare",
    "Count": "count",
    "VerifyStr": "verify",
    "VerifyNum": "verify",
    "VerifyYear": "verify",
    "VerifyDate": "verify",
}


def stratum(record: Record) -> str:
    """The stratum of ``record``.

    A key of :data:`STRATUM_SHARES` or :data:`EXTRA_SHARES`, or ``other:<task>``.
    """
    generator = record.provenance.generator
    params = record.provenance.params
    if record.trace is not None and record.trace.pattern == "code":
        return "code:pitfall" if params.get("pitfalls") else "code:plain"
    if generator == WORLDS:
        kind = record.trace.pattern if record.trace is not None else record.task_type
        return f"worlds:{kind}"
    if generator == SYNTH and params.get("hops") is not None:
        return f"synth:{params['hops']}hop"
    if generator == IMPORTERS and record.id.startswith("wn-"):
        return f"wordnet:{params.get('source_language')}:{params.get('kind')}"
    if generator == IMPORTERS and record.id.startswith("mq."):
        hops = record.id[3:].split("__", 1)[0][:4]
        return f"musique:{hops}" + (":cf" if record.id.endswith(".cf") else "")
    if generator == IMPORTERS and record.id.startswith("kq."):
        functions = params.get("functions") or [""]
        kind = KQAPRO_KINDS.get(str(functions[-1]))
        if kind is not None:
            return f"kqapro:{kind}"
    return f"other:{record.task_type}"


def diversity_key(record: Record) -> str | None:
    """Records with the same key are never both selected (a MuSiQue example and its twin)."""
    if record.provenance.generator == IMPORTERS and record.id.startswith("mq."):
        return record.id.removesuffix(".cf")
    return None


def apportion(total: int, weights: dict[str, float]) -> dict[str, int]:
    """``total`` split over ``weights`` by largest remainder (sums exactly to ``total``)."""
    weight_sum = sum(weights.values())
    if total <= 0 or weight_sum <= 0:
        return dict.fromkeys(weights, 0)
    exact = {k: total * w / weight_sum for k, w in weights.items()}
    counts = {k: int(v) for k, v in exact.items()}
    rest = total - sum(counts.values())
    for key in sorted(exact, key=lambda k: (counts[k] - exact[k], k))[:rest]:
        counts[key] += 1
    return counts


def select_records(
    records: Sequence[Record], settings: SelectConfig
) -> tuple[list[Record], dict[str, Any]]:
    """The subset ``settings`` describes (in the input order) and a summary of it."""

    def order(record: Record) -> str:
        return hashlib.sha256(f"{settings.seed}:{record.id}".encode()).hexdigest()

    by_split: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        by_split[record.split].append(record)
    split_weights = {
        "train": settings.train_share,
        "validation": settings.validation_share,
        "test": settings.test_share,
    }
    targets = apportion(min(settings.size, len(records)), split_weights)

    chosen: set[str] = set()
    used_keys: set[str] = set()

    def take(candidates: Sequence[Record], count: int) -> int:
        taken = 0
        for record in candidates:
            if taken >= count:
                break
            key = diversity_key(record)
            if record.id in chosen or (key is not None and key in used_keys):
                continue
            chosen.add(record.id)
            if key is not None:
                used_keys.add(key)
            taken += 1
        return taken

    shortfalls: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        pool = sorted(by_split.get(split, []), key=order)
        strata: dict[str, list[Record]] = defaultdict(list)
        for record in pool:
            strata[stratum(record)].append(record)
        shares = STRATUM_SHARES | EXTRA_SHARES
        weights = {k: shares[k] for k in strata if k in shares}
        quotas = apportion(min(targets[split], len(pool)), weights)
        missing = 0
        for key, quota in quotas.items():
            got = take(strata[key], quota)
            if got < quota:
                shortfalls.setdefault(split, {})[key] = quota - got
                missing += quota - got
        if missing:  # fill from the other selectable strata of this split, in hash order
            take([r for r in pool if stratum(r) in weights], missing)

    kept = [r for r in records if r.id in chosen]
    counts = Counter((r.split, stratum(r)) for r in kept)
    summary = {
        "size": settings.size,
        "seed": settings.seed,
        "selected": len(kept),
        "from": len(records),
        "split_targets": targets,
        "strata": {
            split: {k: v for (s, k), v in sorted(counts.items()) if s == split} for split in SPLITS
        },
        "shortfalls": shortfalls,
        "stratum_shares": STRATUM_SHARES
        | {k: v for k, v in EXTRA_SHARES.items() if any(kind == k for _, kind in counts)},
    }
    return kept, summary
