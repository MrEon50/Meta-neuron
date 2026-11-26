"""Signatures, gates and query scoring for metaneuron v0.1."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .model import MetaConfig, World


@dataclass(frozen=True)
class Port:
    """Closest pair of active features that can carry a signal."""

    valid: bool
    distance: float | None
    feature_a: str | None
    feature_b: str | None
    reason: str
    kind: str = "exact"


@dataclass(frozen=True)
class GateDecision:
    """Result of the meta-edge gate, with human-readable reasons."""

    passed: bool
    shared: tuple[str, ...]
    centroid_distance: float
    budget_sum: float
    port: Port
    reasons: tuple[str, ...]
    local_budget_sum: float = 0.0


@dataclass(frozen=True)
class ScoreBreakdown:
    """Interpretable components of a query score."""

    score: float
    dice: float
    geom: float
    struct: float
    activity: float


def dice(a: set[str], b: set[str]) -> float:
    """Sørensen-Dice overlap; smoother than Jaccard for unequal sizes."""
    if not a and not b:
        return 1.0
    return 2.0 * len(a & b) / (len(a) + len(b))


def weighted_dice(a_weights: tuple[float, ...], b_weights: tuple[float, ...]) -> float:
    """Weighted Sørensen-Dice (Ruzicka-style) overlap over [0, 1] feature weights."""
    total = sum(a_weights) + sum(b_weights)
    if total <= 0.0:
        return 1.0
    overlap = sum(min(a, b) for a, b in zip(a_weights, b_weights))
    return 2.0 * overlap / total


def find_port(a: World, b: World, config: MetaConfig) -> Port:
    """Find the closest pair of active features on structurally living tissue.

    There is deliberately no fallback to a dead pair.  If no active feature on
    either side reaches ``theta``, the port is reported as ``dead_tissue``.
    """
    if a.space != b.space:
        raise ValueError("worlds must share a feature space")

    degrees = a.space.degrees
    best: tuple[float, int, int] | None = None
    for index_a in a.active_indices:
        if degrees[index_a] + 1e-12 < config.theta:
            continue
        for index_b in b.active_indices:
            if degrees[index_b] + 1e-12 < config.theta:
                continue
            distance = math.dist(
                a.space.positions[index_a], b.space.positions[index_b]
            )
            if best is None or distance < best[0]:
                best = (distance, index_a, index_b)

    if best is None:
        return Port(False, None, None, None, "dead_tissue", "dead_tissue")

    distance, index_a, index_b = best
    feat_a = a.space.features[index_a]
    feat_b = b.space.features[index_b]
    kind = "exact" if feat_a == feat_b else "bridge"
    return Port(True, distance, feat_a, feat_b, "ok", kind)


def gate(a: World, b: World, config: MetaConfig) -> GateDecision:
    """Authorize a meta-edge: centroid proximity + budgets + living port."""
    signature_a = a.signature()
    signature_b = b.signature()
    active_a = set(a.active_features)
    active_b = set(b.active_features)
    shared = tuple(
        feature
        for feature in a.space.features
        if feature in active_a and feature in active_b
    )
    centroid_distance = math.dist(signature_a.centroid, signature_b.centroid)
    budget_sum = signature_a.z_w + signature_b.z_w
    local_budget_sum = signature_a.z_local + signature_b.z_local
    port = find_port(a, b, config)
    port_ok = port.valid and port.distance is not None and port.distance <= config.port_radius

    if not port.valid:
        port_msg = "port=dead_tissue"
    else:
        port_msg = (
            f"port={port.feature_a}~{port.feature_b} "
            f"d={port.distance:.2f}<={config.port_radius:.2f}"
        )

    checks = [
        (
            centroid_distance <= config.gate_radius,
            f"centroid={centroid_distance:.2f}<={config.gate_radius:.2f}",
        ),
        (
            budget_sum <= config.budget_cap,
            f"budget={budget_sum:.2f}<={config.budget_cap:.2f}",
        ),
        (
            local_budget_sum <= config.local_budget_cap,
            f"local_budget={local_budget_sum:.2f}<={config.local_budget_cap:.2f}",
        ),
        (port_ok, port_msg),
    ]
    if config.min_dice > 0.0:
        overlap = weighted_dice(a.weights, b.weights)
        checks.append(
            (overlap >= config.min_dice, f"dice={overlap:.2f}>={config.min_dice:.2f}")
        )
    passed = all(ok for ok, _ in checks)
    reasons = (f"shared={len(shared)}",) + tuple(
        (f"OK {message}" if ok else f"FAIL {message}") for ok, message in checks
    )
    return GateDecision(
        passed=passed,
        shared=shared,
        centroid_distance=centroid_distance,
        budget_sum=budget_sum,
        port=port,
        reasons=reasons,
        local_budget_sum=local_budget_sum,
    )


def score(query: World, concept: World, config: MetaConfig) -> ScoreBreakdown:
    """Weighted, explainable similarity between a query and a concept."""
    overlap = weighted_dice(query.weights, concept.weights)
    distance = query.signature().distance(concept.signature(), config)
    total = (
        config.w_dice * overlap
        + config.w_geom * distance.geom
        + config.w_struct * distance.struct
        + config.w_activity * distance.activity
    )
    return ScoreBreakdown(
        score=total,
        dice=overlap,
        geom=distance.geom,
        struct=distance.struct,
        activity=distance.activity,
    )
