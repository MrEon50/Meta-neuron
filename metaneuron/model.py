"""Core model for metaneuron v0.1.

A world is a small feature graph plus a reserved centre.  Feature points are
grouped into blocks; the block graph is the compressed relation graph used by
the budget.  The implementation is deterministic and uses only the standard
library.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field, fields
from functools import cached_property
from typing import Iterable, Mapping, Sequence

GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))


class MetaNeuronError(Exception):
    """Base class for metaneuron errors."""


class ConfigError(MetaNeuronError):
    """Invalid configuration or data."""


class GeometryError(MetaNeuronError):
    """Feature geometry cannot be built."""


class UnknownFeatureError(MetaNeuronError):
    """A feature is not part of the vocabulary."""


@dataclass(frozen=True)
class MetaConfig:
    """All tunable parameters.  No global mutable state."""

    n_max: int = 24
    world_n_max: int = 24
    alpha: float = 4.0
    theta: float = 1.2
    beta: float = 0.5
    gamma: float = 0.2
    capacity: float = 700.0
    w_weak: float = 0.05
    r_min: float = 0.5
    r_max: float = 1.5
    eps: float = 0.05
    blocks: int = 4
    r_inter: float = 2.5
    gate_radius: float = 2.6
    port_radius: float = 1.8
    min_dice: float = 0.0
    budget_cap: float = 0.30
    local_budget_cap: float = 1.0
    top_k: int = 3
    w_dice: float = 0.55
    w_geom: float = 0.25
    w_struct: float = 0.10
    w_activity: float = 0.10
    placement: str = "cooccurrence"
    cooccurrence_steps: int = 16
    seed: int = 0

    def validate(self) -> None:
        if self.n_max < 3:
            raise ConfigError("n_max must be at least 3")
        if self.world_n_max < 3:
            raise ConfigError("world_n_max must be at least 3")
        if self.alpha <= 0:
            raise ConfigError("alpha must be positive")
        if self.theta <= 0:
            raise ConfigError("theta must be positive")
        if self.beta < 0 or self.gamma < 0:
            raise ConfigError("beta and gamma must be non-negative")
        if self.capacity <= 0:
            raise ConfigError("capacity must be positive")
        if not 0.0 <= self.w_weak <= 1.0:
            raise ConfigError("w_weak must be in [0, 1]")
        if not 0.0 < self.r_min < self.r_max:
            raise ConfigError("require 0 < r_min < r_max")
        if self.eps <= 0:
            raise ConfigError("eps must be positive")
        if self.blocks < 1:
            raise ConfigError("blocks must be at least 1")
        if self.r_inter <= 0:
            raise ConfigError("r_inter must be positive")
        if self.gate_radius <= 0:
            raise ConfigError("gate_radius must be positive")
        if self.port_radius <= 0:
            raise ConfigError("port_radius must be positive")
        if not 0.0 <= self.min_dice <= 1.0:
            raise ConfigError("min_dice must be in [0, 1]")
        if self.budget_cap <= 0:
            raise ConfigError("budget_cap must be positive")
        if self.local_budget_cap <= 0:
            raise ConfigError("local_budget_cap must be positive")
        if self.top_k < 1:
            raise ConfigError("top_k must be at least 1")
        weights = (self.w_dice, self.w_geom, self.w_struct, self.w_activity)
        if any(w < 0 for w in weights):
            raise ConfigError("score weights must be non-negative")
        if abs(sum(weights) - 1.0) > 1e-9:
            raise ConfigError("score weights must sum to 1")
        if self.placement not in ("cooccurrence", "hash"):
            raise ConfigError("placement must be 'cooccurrence' or 'hash'")
        if self.cooccurrence_steps < 0:
            raise ConfigError("cooccurrence_steps must be non-negative")
        if self.seed < 0:
            raise ConfigError("seed must be non-negative")

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "MetaConfig":
        allowed = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise ConfigError(f"unknown config keys: {', '.join(unknown)}")
        for key, value in data.items():
            if value is None:
                raise ConfigError(f"config value {key!r} cannot be null")
        return cls(**dict(data))


@dataclass(frozen=True)
class Edge:
    """A weighted relation between two feature points."""

    i: int
    j: int
    w: float


@dataclass(frozen=True)
class FeatureSpace:
    """Shared feature vocabulary, geometry and block partition."""

    features: tuple[str, ...]
    block_names: tuple[str, ...]
    block_of: tuple[int, ...]
    positions: tuple[tuple[float, float, float], ...]
    config: MetaConfig

    def __post_init__(self) -> None:
        self.config.validate()
        if not self.features:
            raise ConfigError("at least one feature is required")
        if len(self.features) != len(self.block_of):
            raise GeometryError("feature and block vectors have different lengths")
        if len(self.features) != len(self.positions):
            raise GeometryError("feature and position vectors have different lengths")
        if len(self.features) + 1 > self.config.n_max:
            raise ConfigError(
                f"{len(self.features)} features + centre exceed n_max={self.config.n_max}"
            )
        if not self.block_names:
            raise ConfigError("at least one block is required")
        if len(set(self.features)) != len(self.features):
            raise ConfigError("feature names must be unique")
        for b in self.block_of:
            if not 0 <= b < len(self.block_names):
                raise GeometryError(f"block id {b} is out of range")

    @classmethod
    def from_groups(
        cls,
        groups: Mapping[str, Sequence[str]],
        config: MetaConfig,
        cooccurrence: Mapping[tuple[str, str], float] | None = None,
    ) -> "FeatureSpace":
        """Build a space from named feature groups (one group = one block)."""
        config.validate()
        if not groups:
            raise ConfigError("groups cannot be empty")

        clean: dict[str, list[str]] = {}
        owner: dict[str, str] = {}
        for group_name in sorted(groups):
            if not isinstance(group_name, str) or not group_name.strip():
                raise ConfigError("group names must be non-empty strings")
            raw_features = groups[group_name]
            if isinstance(raw_features, str):
                raise ConfigError(f"group {group_name!r} must contain a list of features")
            features = [str(f).strip() for f in raw_features]
            if not features:
                raise ConfigError(f"group {group_name!r} is empty")
            for feature in features:
                if not feature:
                    raise ConfigError(f"group {group_name!r} contains an empty feature")
                if feature in owner:
                    raise ConfigError(
                        f"feature {feature!r} appears in {owner[feature]!r} and {group_name!r}"
                    )
                owner[feature] = group_name
            clean[group_name] = sorted(set(features))

        if len(owner) + 1 > config.n_max:
            raise ConfigError(
                f"{len(owner)} features + centre exceed n_max={config.n_max}"
            )

        block_names = tuple(clean)
        features = tuple(f for name in block_names for f in clean[name])
        block_of = tuple(
            block_id
            for block_id, name in enumerate(block_names)
            for _ in clean[name]
        )
        positions = _place_features(
            features, block_of, block_names, config, cooccurrence=cooccurrence
        )
        _validate_positions(features, positions, config)
        return cls(features, block_names, block_of, positions, config)

    @classmethod
    def from_features(
        cls,
        features: Iterable[str],
        config: MetaConfig,
        blocks: int | None = None,
    ) -> "FeatureSpace":
        """Build a space by splitting sorted features into contiguous blocks."""
        names = sorted({str(f).strip() for f in features if str(f).strip()})
        if not names:
            raise ConfigError("at least one feature is required")
        k = config.blocks if blocks is None else int(blocks)
        if k < 1:
            raise ConfigError("blocks must be at least 1")
        k = min(k, len(names))
        base, extra = divmod(len(names), k)
        groups: dict[str, list[str]] = {}
        cursor = 0
        for block_id in range(k):
            size = base + (1 if block_id < extra else 0)
            groups[f"b{block_id}"] = names[cursor : cursor + size]
            cursor += size
        return cls.from_groups(groups, config)

    @cached_property
    def index(self) -> dict[str, int]:
        return {feature: i for i, feature in enumerate(self.features)}

    @cached_property
    def n(self) -> int:
        return len(self.features) + 1

    @cached_property
    def block_members(self) -> tuple[tuple[int, ...], ...]:
        members: list[list[int]] = [[] for _ in self.block_names]
        for i, block_id in enumerate(self.block_of):
            members[block_id].append(i)
        return tuple(tuple(group) for group in members)

    @cached_property
    def block_sizes(self) -> tuple[int, ...]:
        return tuple(len(group) for group in self.block_members)

    @cached_property
    def block_centroids(self) -> tuple[tuple[float, float, float], ...]:
        centroids = []
        for members in self.block_members:
            points = [self.positions[i] for i in members]
            centroids.append(
                tuple(sum(p[d] for p in points) / len(points) for d in range(3))
            )
        return tuple(centroids)

    @cached_property
    def flat_edge_count(self) -> int:
        """Theoretical flat model: C(N, 2), including the centre."""
        return self.n * (self.n - 1) // 2

    @cached_property
    def edges(self) -> tuple[Edge, ...]:
        return self._build_block_edges()

    @cached_property
    def degrees(self) -> tuple[float, ...]:
        """Structural weighted degree of every feature in the block graph."""
        degrees = [0.0] * len(self.features)
        for edge in self.edges:
            degrees[edge.i] += edge.w
            degrees[edge.j] += edge.w
        return tuple(degrees)

    def group_map(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {name: [] for name in self.block_names}
        for feature, block_id in zip(self.features, self.block_of):
            out[self.block_names[block_id]].append(feature)
        return out

    def _build_block_edges(self) -> tuple[Edge, ...]:
        edges: list[Edge] = []
        for members in self.block_members:
            for a in range(len(members)):
                for b in range(a + 1, len(members)):
                    i, j = members[a], members[b]
                    edges.append(Edge(i, j, _weight(self.positions[i], self.positions[j], self.config)))

        centroids = self.block_centroids
        for a in range(len(self.block_names)):
            for b in range(a + 1, len(self.block_names)):
                if math.dist(centroids[a], centroids[b]) > self.config.r_inter:
                    continue
                best: tuple[float, int, int] | None = None
                for i in self.block_members[a]:
                    for j in self.block_members[b]:
                        distance = math.dist(self.positions[i], self.positions[j])
                        if best is None or distance < best[0]:
                            best = (distance, i, j)
                if best is not None:
                    _, i, j = best
                    edges.append(Edge(i, j, _weight(self.positions[i], self.positions[j], self.config)))
        return tuple(edges)


@dataclass(frozen=True)
class BudgetReport:
    """Complexity budget of one world."""

    n: int
    r_flat: int
    r_block: int
    a_active: float
    v_weak: int
    c_t: float
    z_w: float
    chi: float
    rho: float
    zeta: float
    active_edges: int = 0
    z_local: float = 0.0


@dataclass(frozen=True)
class SignatureDistance:
    centroid: float
    geom: float
    struct: float
    activity: float


@dataclass(frozen=True)
class Signature:
    """Interpretable summary exported by a world."""

    centroid: tuple[float, float, float]
    active_fraction: float
    block_profile: tuple[float, ...]
    z_w: float
    n_points: int
    n_active: int
    z_local: float = 0.0

    def distance(self, other: "Signature", config: MetaConfig) -> SignatureDistance:
        if len(self.block_profile) != len(other.block_profile):
            raise ValueError("signatures come from different feature spaces")
        centroid = math.dist(self.centroid, other.centroid)
        geom = max(0.0, 1.0 - centroid / (2.0 * config.r_max))
        spread = sum(
            abs(a - b) for a, b in zip(self.block_profile, other.block_profile)
        ) / max(1, len(self.block_profile))
        activity = 1.0 - abs(self.active_fraction - other.active_fraction)
        return SignatureDistance(centroid, geom, 1.0 - spread, activity)


@dataclass(frozen=True)
class World:
    """A feature world: active states over a shared feature space."""

    name: str
    space: FeatureSpace
    weights: tuple[float, ...]
    description: str = ""
    meta: Mapping[str, object] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        if not self.name:
            raise ConfigError("world name cannot be empty")
        if len(self.weights) != len(self.space.features):
            raise ConfigError(
                f"world {self.name!r} has {len(self.weights)} weights for "
                f"{len(self.space.features)} features"
            )
        if any(not 0.0 <= w <= 1.0 for w in self.weights):
            raise ConfigError(f"world {self.name!r} has weights outside [0, 1]")
        if not any(w > 0.0 for w in self.weights):
            raise ConfigError(f"world {self.name!r} has no active feature")
        if len(self.active_indices) + 1 > self.space.config.world_n_max:
            raise ConfigError(
                f"world {self.name!r} has {len(self.active_indices)} active features "
                f"(+ centre exceeds world_n_max={self.space.config.world_n_max})"
            )

    @classmethod
    def from_features(
        cls,
        name: str,
        features: Iterable[str] | Mapping[str, float],
        space: FeatureSpace,
        description: str = "",
        meta: Mapping[str, object] | None = None,
    ) -> "World":
        if isinstance(features, Mapping):
            raw = {str(key): float(value) for key, value in features.items()}
        else:
            raw = {str(feature): 1.0 for feature in features}

        unknown = sorted(set(raw) - set(space.features))
        if unknown:
            raise UnknownFeatureError(
                f"unknown features in {name!r}: {', '.join(unknown)}"
            )
        for feature, weight in raw.items():
            if not 0.0 <= weight <= 1.0:
                raise ConfigError(
                    f"weight for {feature!r} in {name!r} must be in [0, 1]"
                )
        weights = tuple(raw.get(feature, 0.0) for feature in space.features)
        return cls(name, space, weights, description, dict(meta or {}))

    @property
    def states(self) -> tuple[int, ...]:
        return tuple(1 if weight >= 0.5 else 0 for weight in self.weights)

    @property
    def active_indices(self) -> tuple[int, ...]:
        return tuple(i for i, state in enumerate(self.states) if state)

    @property
    def positive_indices(self) -> tuple[int, ...]:
        return tuple(i for i, weight in enumerate(self.weights) if weight > 0.0)

    @property
    def active_features(self) -> tuple[str, ...]:
        return tuple(self.space.features[i] for i in self.active_indices)

    @property
    def n_active(self) -> int:
        return len(self.active_indices)

    @property
    def active_fraction(self) -> float:
        total_weight = sum(self.weights)
        return total_weight / max(1, len(self.space.features))

    def centroid(self) -> tuple[float, float, float]:
        indices = self.positive_indices
        if not indices:
            return (0.0, 0.0, 0.0)
        total_w = sum(self.weights[i] for i in indices)
        if total_w <= 0.0:
            return (0.0, 0.0, 0.0)
        return tuple(
            sum(self.weights[i] * self.space.positions[i][d] for i in indices) / total_w
            for d in range(3)
        )

    def block_profile(self) -> tuple[float, ...]:
        counts = [0.0] * len(self.space.block_names)
        for i in self.positive_indices:
            counts[self.space.block_of[i]] += self.weights[i]
        return tuple(
            count / max(1, size) for count, size in zip(counts, self.space.block_sizes)
        )

    def budget(self) -> BudgetReport:
        config = self.space.config
        edges = self.space.edges
        states = self.states
        active_edges = 0
        a_active = 0.0
        for edge in edges:
            if states[edge.i] and states[edge.j]:
                active_edges += 1
                a_active += edge.w
        v_weak = sum(1 for edge in edges if edge.w < config.w_weak)
        n = self.space.n
        r_block = len(edges)
        r_flat = self.space.flat_edge_count
        c_t = n + r_block + config.beta * a_active + config.gamma * v_weak
        z_w = c_t / config.capacity
        chi = r_block / r_flat if r_flat else 0.0
        rho = c_t / n
        zeta = c_t / (n * config.capacity)
        z_local = (self.n_active + config.beta * a_active) / max(1, config.world_n_max)
        return BudgetReport(
            n=n,
            r_flat=r_flat,
            r_block=r_block,
            a_active=a_active,
            v_weak=v_weak,
            c_t=c_t,
            z_w=z_w,
            chi=chi,
            rho=rho,
            zeta=zeta,
            active_edges=active_edges,
            z_local=z_local,
        )

    def signature(self) -> Signature:
        report = self.budget()
        return Signature(
            centroid=self.centroid(),
            active_fraction=self.active_fraction,
            block_profile=self.block_profile(),
            z_w=report.z_w,
            n_points=self.space.n,
            n_active=self.n_active,
            z_local=report.z_local,
        )


def _hash01(text: str) -> float:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def _fib_direction(index: int, count: int) -> tuple[float, float, float]:
    y = 1.0 - 2.0 * (index + 0.5) / count
    radius = math.sqrt(max(0.0, 1.0 - y * y))
    theta = GOLDEN_ANGLE * index
    return (radius * math.cos(theta), y, radius * math.sin(theta))


def _cross(
    a: tuple[float, float, float], b: tuple[float, float, float]
) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _normalize(vector: tuple[float, float, float]) -> tuple[float, float, float]:
    length = math.sqrt(sum(value * value for value in vector))
    if length == 0:
        raise GeometryError("cannot normalize a zero vector")
    return tuple(value / length for value in vector)


def _local_frame(
    direction: tuple[float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    reference = (0.0, 0.0, 1.0) if abs(direction[2]) < 0.9 else (1.0, 0.0, 0.0)
    u = _normalize(_cross(direction, reference))
    v = _normalize(_cross(direction, u))
    return u, v


def _place_features(
    features: tuple[str, ...],
    block_of: tuple[int, ...],
    block_names: tuple[str, ...],
    config: MetaConfig,
    cooccurrence: Mapping[tuple[str, str], float] | None = None,
) -> tuple[tuple[float, float, float], ...]:
    positions: list[tuple[float, float, float] | None] = [None] * len(features)
    group_count = len(block_names)
    for group_id in range(group_count):
        members = [i for i, block in enumerate(block_of) if block == group_id]
        direction = _fib_direction(group_id, group_count)
        u, v = _local_frame(direction)
        tilt_max = min(0.45, 0.18 + 0.035 * len(members))
        for j, feature_index in enumerate(members):
            feature = features[feature_index]
            fraction = (j + 0.5) / len(members)
            tilt = tilt_max * math.sqrt(fraction)
            phase = GOLDEN_ANGLE * j + 0.15 * _hash01(
                f"{config.seed}:phase:{feature}"
            )
            radius = 0.9 + 0.2 * _hash01(f"{config.seed}:radius:{feature}")
            cos_tilt, sin_tilt = math.cos(tilt), math.sin(tilt)
            cos_phase, sin_phase = math.cos(phase), math.sin(phase)
            offset = (
                cos_phase * u[0] + sin_phase * v[0],
                cos_phase * u[1] + sin_phase * v[1],
                cos_phase * u[2] + sin_phase * v[2],
            )
            point = (
                cos_tilt * direction[0] + sin_tilt * offset[0],
                cos_tilt * direction[1] + sin_tilt * offset[1],
                cos_tilt * direction[2] + sin_tilt * offset[2],
            )
            positions[feature_index] = (
                point[0] * radius,
                point[1] * radius,
                point[2] * radius,
            )
    if any(point is None for point in positions):
        raise GeometryError("not all features received a position")
    base = tuple(point for point in positions if point is not None)
    if (
        config.placement != "cooccurrence"
        or not cooccurrence
        or config.cooccurrence_steps <= 0
    ):
        return base

    refined = _refine_by_cooccurrence(features, base, cooccurrence, config)
    try:
        _validate_positions(features, refined, config)
    except GeometryError:
        return base
    return refined


def _refine_by_cooccurrence(
    features: tuple[str, ...],
    base: tuple[tuple[float, float, float], ...],
    cooccurrence: Mapping[tuple[str, str], float],
    config: MetaConfig,
) -> tuple[tuple[float, float, float], ...]:
    index_of = {name: i for i, name in enumerate(features)}
    links: list[tuple[int, int, float]] = []
    max_weight = 0.0
    for (left, right), raw_w in sorted(cooccurrence.items()):
        if left == right or raw_w <= 0:
            continue
        i = index_of.get(left)
        j = index_of.get(right)
        if i is None or j is None:
            continue
        if i > j:
            i, j = j, i
        links.append((i, j, float(raw_w)))
        if raw_w > max_weight:
            max_weight = float(raw_w)

    if not links or max_weight <= 0.0:
        return base

    norm_links = [(i, j, w / max_weight) for i, j, w in links]
    pts = [list(p) for p in base]
    n = len(pts)
    r_lo = min(config.r_max - 0.02, config.r_min + 0.05)
    r_hi = max(r_lo + 0.01, config.r_max - 0.05)
    min_sep = max(config.eps * 2.5, 0.12)

    for _ in range(config.cooccurrence_steps):
        forces = [[0.0, 0.0, 0.0] for _ in range(n)]
        for i in range(n):
            for d in range(3):
                forces[i][d] += 0.22 * (base[i][d] - pts[i][d])

        for i, j, strength in norm_links:
            pull = 0.14 * strength
            for d in range(3):
                delta = pts[j][d] - pts[i][d]
                forces[i][d] += pull * delta
                forces[j][d] -= pull * delta

        for i in range(n):
            for j in range(i + 1, n):
                dx = pts[i][0] - pts[j][0]
                dy = pts[i][1] - pts[j][1]
                dz = pts[i][2] - pts[j][2]
                dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                if 1e-9 < dist < min_sep:
                    push = 0.25 * (min_sep - dist) / dist
                    forces[i][0] += push * dx
                    forces[i][1] += push * dy
                    forces[i][2] += push * dz
                    forces[j][0] -= push * dx
                    forces[j][1] -= push * dy
                    forces[j][2] -= push * dz

        for i in range(n):
            nx = pts[i][0] + forces[i][0]
            ny = pts[i][1] + forces[i][1]
            nz = pts[i][2] + forces[i][2]
            norm = math.sqrt(nx * nx + ny * ny + nz * nz)
            if norm < 1e-9:
                nx, ny, nz = base[i]
                norm = math.sqrt(nx * nx + ny * ny + nz * nz)
            clamped = max(r_lo, min(r_hi, norm))
            scale = clamped / norm
            pts[i] = [nx * scale, ny * scale, nz * scale]

    return tuple((p[0], p[1], p[2]) for p in pts)


def _validate_positions(
    features: tuple[str, ...],
    positions: tuple[tuple[float, float, float], ...],
    config: MetaConfig,
) -> None:
    for feature, point in zip(features, positions):
        radius = math.sqrt(sum(value * value for value in point))
        if not config.r_min - 1e-9 <= radius <= config.r_max + 1e-9:
            raise GeometryError(
                f"feature {feature!r} has radius {radius:.4f} outside "
                f"[{config.r_min}, {config.r_max}]"
            )
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            distance = math.dist(positions[i], positions[j])
            if distance < config.eps - 1e-12:
                raise GeometryError(
                    f"features {features[i]!r} and {features[j]!r} are too close "
                    f"({distance:.4f} < eps={config.eps})"
                )


def _weight(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    config: MetaConfig,
) -> float:
    squared = sum((a[d] - b[d]) ** 2 for d in range(3))
    return math.exp(-config.alpha * squared)
