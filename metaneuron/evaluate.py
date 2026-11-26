"""Explanation-quality evaluation for Concept Memory.

The metrics are descriptive, not a benchmark.  They answer four concrete
questions about the demo queries:

* did the expected concept win (top-1)?
* was it present at all (top-k)?
* did its meta-edge gate pass?
* how much of the query and of the concept does the match explain?
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from .memory import ConceptMemory
from .metrics import dice
from .model import ConfigError


@dataclass(frozen=True)
class QueryEvaluation:
    """One labelled query and the explanation of its expected concept."""

    label: str
    expected: str
    features: tuple[str, ...]
    top1: str | None
    top1_score: float | None
    expected_score: float | None
    rank: int | None
    top1_ok: bool
    topk_ok: bool
    gate_passed: bool
    dice: float
    coverage: float
    specificity: float
    margin: float
    matched: tuple[str, ...]
    missing: tuple[str, ...]
    extra: tuple[str, ...]
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class BaselineRow:
    """Side-by-side comparison of metaneuron vs simple lexical baselines."""

    method: str
    top1_accuracy: float
    topk_recall: float
    mrr: float
    mean_margin: float


@dataclass(frozen=True)
class EvaluationReport:
    """Aggregated explanation quality for one knowledge base."""

    name: str
    description: str
    queries: int
    top1_accuracy: float
    topk_recall: float
    gate_pass_rate: float
    mean_dice: float
    mean_coverage: float
    mean_specificity: float
    mean_margin: float
    mean_rank: float
    rows: tuple[QueryEvaluation, ...]
    baselines: tuple[BaselineRow, ...] = ()
    noise_queries: int = 0
    noise_gate_rejected: int = 0


def evaluate(memory: ConceptMemory, top_k: int | None = None) -> EvaluationReport:
    """Evaluate every query in ``memory`` that has an ``expect`` label.

    ``coverage`` is the fraction of query features explained by the expected
    concept.  ``specificity`` is the fraction of the expected concept's
    features covered by the query.  High coverage with low specificity means
    the concept is too broad; low coverage with high specificity means the
    query is missing important features.

    Queries without ``expect`` are skipped.  An ``expect`` that names an
    unknown concept is a configuration error, not a silent miss.
    """

    limit = memory.config.top_k if top_k is None else int(top_k)
    if limit < 1:
        raise ConfigError("top_k musi być >= 1")

    rows: list[QueryEvaluation] = []
    noise_queries = 0
    noise_gate_rejected = 0

    for query in memory.queries:
        raw_expected = query.get("expect")
        if query.get("expect_gate") is False and not raw_expected:
            noise_queries += 1
            result = memory.query(query["features"], top_k=limit)
            if not result.hits or not result.hits[0].gate.passed:
                noise_gate_rejected += 1
            continue
        if not isinstance(raw_expected, str) or not raw_expected.strip():
            continue
        expected = raw_expected.strip()
        if expected not in memory.concepts:
            label = str(query.get("label", expected))
            raise ConfigError(
                f"zapytanie {label!r} oczekuje nieznanego pojęcia {expected!r}"
            )

        raw_features = query["features"]
        if isinstance(raw_features, dict):
            features = tuple(str(k) for k in raw_features)
        else:
            features = tuple(str(feature) for feature in raw_features)
        result = memory.query(raw_features, top_k=limit)
        hits = result.hits
        top1_hit = hits[0] if hits else None
        expected_hit = next(
            (hit for hit in hits if hit.concept.name == expected),
            None,
        )
        rank = next(
            (
                index
                for index, hit in enumerate(hits, 1)
                if hit.concept.name == expected
            ),
            None,
        )
        query_count = len(result.query.positive_indices)
        matched = expected_hit.matched if expected_hit else ()
        missing = expected_hit.missing if expected_hit else ()
        extra = expected_hit.extra if expected_hit else ()

        coverage = len(matched) / query_count if expected_hit and query_count else 0.0
        specificity = (
            len(matched) / len(expected_hit.concept.active_features)
            if expected_hit and expected_hit.concept.active_features
            else 0.0
        )
        if len(hits) >= 2:
            margin = hits[0].score.score - hits[1].score.score
        elif hits:
            margin = hits[0].score.score
        else:
            margin = 0.0

        rows.append(
            QueryEvaluation(
                label=str(query.get("label", expected)),
                expected=expected,
                features=features,
                top1=top1_hit.concept.name if top1_hit else None,
                top1_score=top1_hit.score.score if top1_hit else None,
                expected_score=expected_hit.score.score if expected_hit else None,
                rank=rank,
                top1_ok=top1_hit is not None and top1_hit.concept.name == expected,
                topk_ok=expected_hit is not None,
                gate_passed=expected_hit.gate.passed if expected_hit else False,
                dice=expected_hit.score.dice if expected_hit else 0.0,
                coverage=coverage,
                specificity=specificity,
                margin=margin,
                matched=tuple(matched),
                missing=tuple(missing),
                extra=tuple(extra),
                reasons=tuple(expected_hit.gate.reasons) if expected_hit else (),
            )
        )

    def mean(values: Iterable[float]) -> float:
        items = list(values)
        return sum(items) / len(items) if items else 0.0

    baselines = _evaluate_baselines(memory, rows, limit)

    return EvaluationReport(
        name=memory.name or "(bez nazwy)",
        description=memory.description,
        queries=len(rows),
        top1_accuracy=mean(1.0 if row.top1_ok else 0.0 for row in rows),
        topk_recall=mean(1.0 if row.topk_ok else 0.0 for row in rows),
        gate_pass_rate=mean(1.0 if row.gate_passed else 0.0 for row in rows),
        mean_dice=mean(row.dice for row in rows),
        mean_coverage=mean(row.coverage for row in rows),
        mean_specificity=mean(row.specificity for row in rows),
        mean_margin=mean(row.margin for row in rows),
        mean_rank=mean(
            float(row.rank if row.rank is not None else limit + 1)
            for row in rows
        ),
        rows=tuple(rows),
        baselines=baselines,
        noise_queries=noise_queries,
        noise_gate_rejected=noise_gate_rejected,
    )


def _evaluate_baselines(
    memory: ConceptMemory,
    meta_rows: list[QueryEvaluation],
    limit: int,
) -> tuple[BaselineRow, ...]:
    if not meta_rows:
        return ()

    n_concepts = len(memory.concepts)
    doc_freq: dict[str, int] = {feature: 0 for feature in memory.space.features}
    for concept in memory.concepts.values():
        for feature in concept.active_features:
            doc_freq[feature] += 1
    idf = {
        feature: math.log((1.0 + n_concepts) / (1.0 + count)) + 1.0
        for feature, count in doc_freq.items()
    }

    def summarize(method: str, ranked_per_query: list[tuple[str, list[tuple[str, float]]]]) -> BaselineRow:
        top1_hits = 0
        topk_hits = 0
        mrr_sum = 0.0
        margins: list[float] = []
        for expected, ranked in ranked_per_query:
            sliced = ranked[:limit]
            if sliced and sliced[0][0] == expected:
                top1_hits += 1
            rank = next((i for i, (name, _) in enumerate(sliced, 1) if name == expected), None)
            if rank is not None:
                topk_hits += 1
                mrr_sum += 1.0 / rank
            if len(sliced) >= 2:
                margins.append(sliced[0][1] - sliced[1][1])
            elif sliced:
                margins.append(sliced[0][1])
            else:
                margins.append(0.0)
        total = len(ranked_per_query)
        return BaselineRow(
            method=method,
            top1_accuracy=top1_hits / total,
            topk_recall=topk_hits / total,
            mrr=mrr_sum / total,
            mean_margin=sum(margins) / total,
        )

    meta_mrr = sum(1.0 / row.rank for row in meta_rows if row.rank is not None) / len(meta_rows)
    meta_baseline = BaselineRow(
        method="metaneuron",
        top1_accuracy=sum(1 for row in meta_rows if row.top1_ok) / len(meta_rows),
        topk_recall=sum(1 for row in meta_rows if row.topk_ok) / len(meta_rows),
        mrr=meta_mrr,
        mean_margin=sum(row.margin for row in meta_rows) / len(meta_rows),
    )

    dice_runs: list[tuple[str, list[tuple[str, float]]]] = []
    idf_runs: list[tuple[str, list[tuple[str, float]]]] = []

    for row in meta_rows:
        q_set = set(row.features)
        q_idf_norm = math.sqrt(sum(idf[f] * idf[f] for f in q_set)) or 1.0
        dice_scored: list[tuple[str, float]] = []
        idf_scored: list[tuple[str, float]] = []
        for concept in memory.concepts.values():
            c_set = set(concept.active_features)
            if not (q_set & c_set):
                continue
            dice_scored.append((concept.name, dice(q_set, c_set)))
            c_idf_norm = math.sqrt(sum(idf[f] * idf[f] for f in c_set)) or 1.0
            dot = sum(idf[f] * idf[f] for f in (q_set & c_set))
            idf_scored.append((concept.name, dot / (q_idf_norm * c_idf_norm)))
        dice_scored.sort(key=lambda item: (-item[1], item[0]))
        idf_scored.sort(key=lambda item: (-item[1], item[0]))
        dice_runs.append((row.expected, dice_scored))
        idf_runs.append((row.expected, idf_scored))

    return (
        meta_baseline,
        summarize("dice_only", dice_runs),
        summarize("idf_cosine", idf_runs),
    )
