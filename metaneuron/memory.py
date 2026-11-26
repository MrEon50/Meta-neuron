"""Concept memory: load, query, explain and persist feature worlds."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping

from .metrics import GateDecision, ScoreBreakdown, gate, score
from .model import (
    BudgetReport,
    ConfigError,
    FeatureSpace,
    MetaConfig,
    MetaNeuronError,
    Signature,
    UnknownFeatureError,
    World,
)


@dataclass(frozen=True)
class Hit:
    """One ranked concept in a query result."""

    concept: World
    score: ScoreBreakdown
    gate: GateDecision
    matched: tuple[str, ...]
    missing: tuple[str, ...]
    extra: tuple[str, ...]


@dataclass(frozen=True)
class ConstellationReport:
    """Meta-edges among the top hits and their coherence."""

    members: tuple[str, ...]
    edges: tuple[tuple[str, str, bool], ...]
    coherence: float


@dataclass(frozen=True)
class QueryResult:
    query: World
    hits: tuple[Hit, ...]
    constellation: ConstellationReport


@dataclass(frozen=True)
class ExplainResult:
    """Everything needed to explain one concept."""

    concept: World
    signature: Signature
    budget: BudgetReport
    block_counts: tuple[tuple[str, int, int], ...]
    degrees: tuple[tuple[str, float], ...]
    neighbors: tuple[Hit, ...]


@dataclass(frozen=True)
class NextFeatureSuggestion:
    """A candidate feature to check next to disambiguate top hits."""

    feature: str
    info_gain: float
    supports: tuple[str, ...]
    rules_out: tuple[str, ...]


class ConceptMemory:
    """A small, deterministic, interpretable memory of feature worlds."""

    def __init__(
        self,
        config: MetaConfig,
        space: FeatureSpace,
        concepts: Iterable[World],
        name: str = "",
        description: str = "",
        queries: Iterable[Mapping[str, object]] = (),
    ) -> None:
        self.config = config
        self.space = space
        self.name = name
        self.description = description
        self.queries = tuple(dict(query) for query in queries)

        concept_list = list(concepts)
        names = [concept.name for concept in concept_list]
        if len(names) != len(set(names)):
            raise ConfigError("concept names must be unique")
        self.concepts: dict[str, World] = {c.name: c for c in concept_list}
        self._validate()

    def _validate(self) -> None:
        if not self.concepts:
            raise ConfigError("memory needs at least one concept")
        for concept in self.concepts.values():
            if concept.space != self.space:
                raise ConfigError(
                    f"concept {concept.name!r} uses a different feature space"
                )

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "ConceptMemory":
        if not isinstance(data, Mapping):
            raise ConfigError("memory definition must be a JSON object")

        raw_config = data.get("config", {}) or {}
        if not isinstance(raw_config, Mapping):
            raise ConfigError("config must be a JSON object")
        config = MetaConfig.from_dict(raw_config)

        groups = data.get("groups")
        if not isinstance(groups, Mapping) or not groups:
            raise ConfigError("groups are required and must be a JSON object")

        raw_concepts = data.get("concepts")
        if not isinstance(raw_concepts, list) or not raw_concepts:
            raise ConfigError("concepts are required and must be a list")

        cooccurrence = _build_cooccurrence(raw_concepts)
        space = FeatureSpace.from_groups(groups, config, cooccurrence=cooccurrence)

        concepts: list[World] = []
        for item in raw_concepts:
            if not isinstance(item, Mapping):
                raise ConfigError("each concept must be a JSON object")
            name = item.get("name")
            features = item.get("features")
            if not isinstance(name, str) or not name.strip():
                raise ConfigError("each concept needs a non-empty name")
            if not isinstance(features, (list, tuple, dict)):
                raise ConfigError(f"concept {name!r} needs a feature list or object")
            concepts.append(
                World.from_features(
                    name.strip(),
                    features,
                    space,
                    str(item.get("description", "")),
                    item.get("meta") if isinstance(item.get("meta"), Mapping) else None,
                )
            )

        raw_queries = data.get("queries", [])
        if not isinstance(raw_queries, list):
            raise ConfigError("queries must be a list")
        for query in raw_queries:
            if not isinstance(query, Mapping) or not isinstance(
                query.get("features"), (list, tuple, dict)
            ):
                raise ConfigError("each query needs a features list or object")

        return cls(
            config=config,
            space=space,
            concepts=concepts,
            name=str(data.get("name", "")),
            description=str(data.get("description", "")),
            queries=raw_queries,
        )

    @classmethod
    def load(cls, path: str | Path) -> "ConceptMemory":
        source = Path(path)
        try:
            text = source.read_text(encoding="utf-8")
        except FileNotFoundError as error:
            raise MetaNeuronError(f"nie znaleziono bazy wiedzy: {source}") from error
        try:
            data = json.loads(text)
        except json.JSONDecodeError as error:
            raise MetaNeuronError(f"niepoprawny JSON w {source}: {error}") from error
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "description": self.description,
            "config": asdict(self.config),
            "groups": self.space.group_map(),
            "concepts": [
                {
                    "name": concept.name,
                    "description": concept.description,
                    "features": _features_to_json(concept),
                    **({"meta": dict(concept.meta)} if concept.meta else {}),
                }
                for concept in self.concepts.values()
            ],
            "queries": [dict(query) for query in self.queries],
        }

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def add_concept(
        self,
        name: str,
        features: Iterable[str] | Mapping[str, float],
        description: str = "",
    ) -> World:
        if name in self.concepts:
            raise ConfigError(f"pojęcie {name!r} już istnieje")
        concept = World.from_features(name, features, self.space, description)
        self.concepts[name] = concept
        return concept

    def get(self, name: str) -> World:
        try:
            return self.concepts[name]
        except KeyError as error:
            raise MetaNeuronError(f"nieznane pojęcie: {name!r}") from error

    def query(
        self,
        features: Iterable[str] | Mapping[str, float] | str,
        top_k: int | None = None,
        allow_bridge: bool = False,
        rejected: Iterable[str] = (),
    ) -> QueryResult:
        query_weights = _normalize_feature_weights(features, self.space)
        rejected_set = set(_normalize_optional_features(rejected, self.space))
        query_world = World.from_features(
            "__query__",
            query_weights,
            self.space,
            "query",
        )
        query_set = set(query_weights)

        hits: list[Hit] = []
        for concept in self.concepts.values():
            concept_set = set(concept.active_features)
            if rejected_set & concept_set:
                continue
            has_overlap = bool(query_set & concept_set)
            if not has_overlap and not allow_bridge:
                continue
            hit = _build_hit(query_world, concept, query_set, self.config)
            if not has_overlap and not (
                hit.gate.port.valid
                and hit.gate.port.distance is not None
                and hit.gate.port.distance <= self.config.port_radius
            ):
                continue
            hits.append(hit)

        hits.sort(key=lambda hit: (-hit.score.score, hit.concept.name))
        limit = self.config.top_k if top_k is None else int(top_k)
        if limit < 1:
            raise ConfigError("top_k musi być >= 1")
        hits = hits[:limit]
        return QueryResult(query_world, tuple(hits), self._constellation(hits))

    def suggest_next_feature(
        self,
        features: Iterable[str] | Mapping[str, float] | str,
        top_k: int = 5,
        rejected: Iterable[str] = (),
        limit: int = 3,
    ) -> tuple[NextFeatureSuggestion, ...]:
        """Recommend unseen features that best disambiguate the top candidates."""
        if limit < 1:
            raise ConfigError("limit musi być >= 1")
        result = self.query(features, top_k=top_k, rejected=rejected)
        if len(result.hits) < 2:
            return ()

        known = set(_normalize_feature_weights(features, self.space))
        known |= set(_normalize_optional_features(rejected, self.space))
        hits = result.hits
        weights = [
            max(1e-6, hit.score.score * (1.0 if hit.gate.passed else 0.5))
            for hit in hits
        ]
        total_w = sum(weights)

        candidates: set[str] = set()
        for hit in hits:
            candidates.update(hit.extra)
        candidates -= known

        top1_set = set(hits[0].concept.active_features)
        top2_set = set(hits[1].concept.active_features)
        suggestions: list[NextFeatureSuggestion] = []

        for feature in sorted(candidates):
            supports: list[str] = []
            rules_out: list[str] = []
            pos_w = 0.0
            for hit, w in zip(hits, weights):
                if feature in hit.concept.active_features:
                    supports.append(hit.concept.name)
                    pos_w += w
                else:
                    rules_out.append(hit.concept.name)
            p = pos_w / total_w
            split_gain = 4.0 * p * (1.0 - p)
            top2_split = 0.25 if (feature in top1_set) != (feature in top2_set) else 0.0
            gain = split_gain + top2_split
            if gain <= 0.0:
                continue
            suggestions.append(
                NextFeatureSuggestion(
                    feature=feature,
                    info_gain=gain,
                    supports=tuple(supports),
                    rules_out=tuple(rules_out),
                )
            )

        suggestions.sort(key=lambda item: (-item.info_gain, item.feature))
        return tuple(suggestions[:limit])

    def check_constellation(self, names: Iterable[str]) -> ConstellationReport:
        """Check pairwise meta-edge gates and coherence for named concepts."""
        worlds: list[World] = []
        seen: set[str] = set()
        for raw_name in names:
            name = str(raw_name).strip()
            if not name or name in seen:
                continue
            seen.add(name)
            worlds.append(self.get(name))
        return _constellation_from_worlds(worlds, self.config)

    def explain(self, name: str, neighbors: int = 5) -> ExplainResult:
        concept = self.get(name)
        signature = concept.signature()
        budget = concept.budget()
        block_counts = tuple(
            (
                block_name,
                sum(
                    1
                    for index in concept.active_indices
                    if concept.space.block_of[index] == block_id
                ),
                concept.space.block_sizes[block_id],
            )
            for block_id, block_name in enumerate(concept.space.block_names)
        )
        degrees = tuple(
            sorted(
                (
                    (concept.space.features[index], concept.space.degrees[index])
                    for index in concept.active_indices
                ),
                key=lambda item: (-item[1], item[0]),
            )
        )

        concept_set = set(concept.active_features)
        neighbor_hits: list[Hit] = []
        for other in self.concepts.values():
            if other.name == concept.name:
                continue
            other_set = set(other.active_features)
            if not concept_set & other_set:
                continue
            neighbor_hits.append(_build_hit(concept, other, concept_set, self.config))
        neighbor_hits.sort(key=lambda hit: (-hit.score.score, hit.concept.name))
        return ExplainResult(
            concept=concept,
            signature=signature,
            budget=budget,
            block_counts=block_counts,
            degrees=degrees,
            neighbors=tuple(neighbor_hits[: max(0, neighbors)]),
        )

    def _constellation(self, hits: list[Hit]) -> ConstellationReport:
        worlds = [hit.concept for hit in hits if hit.gate.passed]
        return _constellation_from_worlds(worlds, self.config)


def _constellation_from_worlds(
    worlds: list[World], config: MetaConfig
) -> ConstellationReport:
    members = tuple(world.name for world in worlds)
    edges: list[tuple[str, str, bool]] = []
    passed = 0
    for i in range(len(worlds)):
        for j in range(i + 1, len(worlds)):
            left = worlds[i]
            right = worlds[j]
            decision = gate(left, right, config)
            edges.append((left.name, right.name, decision.passed))
            if decision.passed:
                passed += 1
    coherence = passed / len(edges) if edges else 0.0
    return ConstellationReport(members, tuple(edges), coherence)


def _build_hit(
    query_world: World,
    concept: World,
    query_set: set[str],
    config: MetaConfig,
) -> Hit:
    concept_set = set(concept.active_features)
    hit_score = score(query_world, concept, config)
    hit_gate = gate(query_world, concept, config)
    matched = tuple(
        feature
        for feature in concept.space.features
        if feature in query_set and feature in concept_set
    )
    missing = tuple(
        feature
        for feature in concept.space.features
        if feature in query_set and feature not in concept_set
    )
    extra = tuple(
        feature
        for feature in concept.space.features
        if feature in concept_set and feature not in query_set
    )
    return Hit(concept, hit_score, hit_gate, matched, missing, extra)


def _build_cooccurrence(
    raw_concepts: Iterable[Mapping[str, object]],
) -> dict[tuple[str, str], float]:
    counts: dict[tuple[str, str], float] = {}
    for item in raw_concepts:
        if not isinstance(item, Mapping):
            continue
        raw_features = item.get("features")
        if isinstance(raw_features, Mapping):
            names = sorted(
                str(k).strip()
                for k, v in raw_features.items()
                if str(k).strip() and float(v) > 0.0
            )
        elif isinstance(raw_features, (list, tuple)):
            names = sorted({str(f).strip() for f in raw_features if str(f).strip()})
        else:
            continue
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                pair = (names[i], names[j])
                counts[pair] = counts.get(pair, 0.0) + 1.0
    return counts


def _normalize_optional_features(
    features: Iterable[str] | str,
    space: FeatureSpace,
) -> tuple[str, ...]:
    if isinstance(features, str):
        raw = [part for part in features.replace(",", " ").split() if part]
    else:
        raw = [str(f).strip() for f in features if str(f).strip()]
    if not raw:
        return ()
    return tuple(_normalize_feature_weights(raw, space))


def _normalize_feature_weights(
    features: Iterable[str] | Mapping[str, float] | str,
    space: FeatureSpace,
) -> dict[str, float]:
    if isinstance(features, Mapping):
        weights: dict[str, float] = {}
        for raw_name, raw_weight in features.items():
            name = str(raw_name).strip()
            if not name:
                continue
            if name not in space.index:
                raise UnknownFeatureError(f"nieznana cecha: {name!r}")
            w = float(raw_weight)
            if not 0.0 <= w <= 1.0:
                raise ConfigError(f"waga cechy {name!r} musi być w [0, 1]")
            if w > 0.0:
                weights[name] = max(weights.get(name, 0.0), w)
        if not weights:
            raise ConfigError("zapytanie wymaga co najmniej jednej cechy o wadze > 0")
        return weights

    if isinstance(features, str):
        raw = features.replace(",", " ").split()
    else:
        raw = list(features)

    normalized: dict[str, float] = {}
    for feature in raw:
        name = str(feature).strip()
        if not name:
            continue
        if name not in space.index:
            raise UnknownFeatureError(f"nieznana cecha: {name!r}")
        normalized[name] = 1.0

    if not normalized:
        raise ConfigError("zapytanie wymaga co najmniej jednej cechy")
    return normalized


def _features_to_json(concept: World) -> list[str] | dict[str, float]:
    active = [
        (feature, weight)
        for feature, weight in zip(concept.space.features, concept.weights)
        if weight > 0
    ]
    if all(abs(weight - 1.0) < 1e-12 for _, weight in active):
        return [feature for feature, _ in active]
    return {feature: weight for feature, weight in active}
