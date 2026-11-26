"""Command line interface for metaneuron v0.1."""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
from pathlib import Path

from . import __version__
from .evaluate import EvaluationReport, evaluate
from .memory import ConceptMemory, ExplainResult, Hit, QueryResult
from .metrics import find_port, gate
from .model import (
    ConfigError,
    FeatureSpace,
    MetaConfig,
    MetaNeuronError,
    UnknownFeatureError,
    World,
)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except MetaNeuronError as error:
        print(f"Błąd: {error}", file=sys.stderr)
        return 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="metaneuron",
        description="Interpretowalna pamięć pojęć oparta na teorii Meta-neuronu.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"metaneuron {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="uruchom zapytania demo")
    demo.add_argument("--kb", type=Path, default=None, help="plik JSON z pamięcią")
    demo.set_defaults(func=_cmd_demo)

    query = subparsers.add_parser("query", help="zapytaj pamięć")
    query.add_argument("--kb", type=Path, default=None, help="plik JSON z pamięcią")
    query.add_argument(
        "--features",
        nargs="+",
        default=None,
        help="cechy zapytania, np. paper_jam roller_noise",
    )
    query.add_argument(
        "--state",
        default=None,
        help="ciąg bitów w kolejności z komendy list, np. 1010",
    )
    query.add_argument("--top-k", type=int, default=None, help="liczba wyników")
    query.set_defaults(func=_cmd_query)

    explain = subparsers.add_parser("explain", help="wyjaśnij pojęcie")
    explain.add_argument("name", help="nazwa pojęcia")
    explain.add_argument("--kb", type=Path, default=None, help="plik JSON z pamięcią")
    explain.set_defaults(func=_cmd_explain)

    listing = subparsers.add_parser("list", help="wypisz cechy i pojęcia")
    listing.add_argument("--kb", type=Path, default=None, help="plik JSON z pamięcią")
    listing.set_defaults(func=_cmd_list)

    selftest = subparsers.add_parser("selftest", help="sprawdź wzory i spójność")
    selftest.add_argument("--kb", type=Path, default=None, help="plik JSON z pamięcią")
    selftest.set_defaults(func=_cmd_selftest)

    compare = subparsers.add_parser(
        "compare",
        help="porównaj jakość wyjaśnień na bazach demo i benchmarkowych",
    )
    compare.add_argument(
        "--kb",
        type=Path,
        action="append",
        default=None,
        help="plik JSON z pamięcią (można powtórzyć); domyślnie demo + benchmark",
    )
    compare.add_argument("--top-k", type=int, default=None, help="liczba wyników")
    compare.add_argument(
        "--baselines",
        action="store_true",
        help="pokaż porównanie z prostymi baseline'ami (Dice, IDF)",
    )
    compare.add_argument(
        "--details",
        action="store_true",
        help="pokaż wynik każdego zapytania",
    )
    compare.set_defaults(func=_cmd_compare)

    suggest = subparsers.add_parser(
        "suggest",
        help="zasugeruj kolejną cechę do sprawdzenia dla rozróżnienia kandydatów",
    )
    suggest.add_argument("--kb", type=Path, default=None, help="plik JSON z pamięcią")
    suggest.add_argument(
        "--features",
        nargs="+",
        required=True,
        help="zaobserwowane cechy",
    )
    suggest.add_argument(
        "--rejected",
        nargs="+",
        default=(),
        help="cechy wykluczone",
    )
    suggest.add_argument("--limit", type=int, default=3, help="liczba propozycji")
    suggest.set_defaults(func=_cmd_suggest)

    mcp = subparsers.add_parser(
        "mcp",
        help="uruchom serwer MCP (JSON-RPC 2.0 przez stdio) dla agentów AI",
    )
    mcp.add_argument("--kb", type=Path, default=None, help="plik JSON z pamięcią")
    mcp.add_argument(
        "--writable",
        action="store_true",
        help="zezwól na zapis nowych pojęć do pliku KB",
    )
    mcp.set_defaults(func=_cmd_mcp)

    return parser


def _default_kb() -> Path:
    package_root = Path(__file__).resolve().parent.parent
    candidates = [
        package_root / "examples" / "diagnostics.json",
        Path.cwd() / "examples" / "diagnostics.json",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _default_kbs() -> list[Path]:
    package_root = Path(__file__).resolve().parent.parent
    roots = [package_root, Path.cwd()]
    paths: list[Path] = []
    for name in ("diagnostics.json", "topics.json", "benchmark_incidents.json"):
        candidates = [root / "examples" / name for root in roots]
        match = next((candidate for candidate in candidates if candidate.exists()), None)
        if match is not None or name != "benchmark_incidents.json":
            paths.append(match or candidates[0])
    return paths


def _load(path: Path | None) -> ConceptMemory:
    return ConceptMemory.load(path or _default_kb())


def _cmd_demo(args: argparse.Namespace) -> int:
    memory = _load(args.kb)
    _print_header(memory)
    if not memory.queries:
        print("\nBrak zapytań demo w pliku KB.")
        return 0
    for index, query in enumerate(memory.queries, 1):
        print()
        print(f"[{index}/{len(memory.queries)}] {query.get('label', 'zapytanie')}")
        result = memory.query(query["features"], top_k=memory.config.top_k)
        _print_query(result)
    print()
    print("Uwaga: dane demo są ilustracyjne, nie stanowią prawdziwego systemu diagnostycznego.")
    return 0


def _cmd_query(args: argparse.Namespace) -> int:
    memory = _load(args.kb)
    if args.features and args.state:
        print("Błąd: użyj --features albo --state, nie oba.", file=sys.stderr)
        return 2

    if args.state:
        raw = args.state.replace(",", "").replace(" ", "")
        if any(bit not in "01" for bit in raw):
            print("Błąd: --state może zawierać tylko 0 i 1.", file=sys.stderr)
            return 2
        if len(raw) != len(memory.space.features):
            expected = len(memory.space.features)
            print(
                f"Błąd: --state ma {len(raw)} "
                f"{_plural(len(raw), 'bit', 'bity', 'bitów')}, oczekiwano "
                f"{expected} {_plural(expected, 'bit', 'bity', 'bitów')} "
                f"(patrz: metaneuron list).",
                file=sys.stderr,
            )
            return 2
        features = [
            feature
            for feature, bit in zip(memory.space.features, raw)
            if bit == "1"
        ]
    elif args.features:
        features = []
        for item in args.features:
            features.extend(part for part in item.replace(",", " ").split() if part)
    else:
        print("Błąd: podaj --features lub --state.", file=sys.stderr)
        return 2

    result = memory.query(features, top_k=args.top_k)
    _print_query(result)
    return 0


def _cmd_explain(args: argparse.Namespace) -> int:
    memory = _load(args.kb)
    _print_explain(memory.explain(args.name))
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    memory = _load(args.kb)
    feature_count = len(memory.space.features)
    concept_count = len(memory.concepts)
    block_count = len(memory.space.block_names)
    print(
        f"KB: {memory.name or '(bez nazwy)'} — "
        f"{feature_count} {_plural(feature_count, 'cecha', 'cechy', 'cech')}, "
        f"{concept_count} {_plural(concept_count, 'pojęcie', 'pojęcia', 'pojęć')}, "
        f"{block_count} {_plural(block_count, 'blok', 'bloki', 'bloków')}"
    )
    print("\nCechy:")
    for index, feature in enumerate(memory.space.features):
        block = memory.space.block_names[memory.space.block_of[index]]
        print(f"  {index:2d}  {feature:<20} [{block}]")
    print("\nPojęcia:")
    for concept in memory.concepts.values():
        print(
            f"  {concept.name:<18} {len(concept.active_features):2d} cech  "
            f"{concept.description}"
        )
    return 0


def _cmd_selftest(args: argparse.Namespace) -> int:
    memory = _load(args.kb)
    return run_selftest(memory)


def _cmd_compare(args: argparse.Namespace) -> int:
    paths = args.kb or _default_kbs()
    reports: list[EvaluationReport] = []
    for path in paths:
        memory = ConceptMemory.load(path)
        reports.append(evaluate(memory, top_k=args.top_k))
    _print_comparison(reports, details=args.details, baselines=args.baselines)
    return 0


def _cmd_suggest(args: argparse.Namespace) -> int:
    memory = _load(args.kb)
    features = _split_feature_args(args.features)
    rejected = _split_feature_args(args.rejected)
    suggestions = memory.suggest_next_feature(
        features,
        rejected=rejected,
        limit=args.limit,
    )
    if not suggestions:
        print("Brak jednoznacznych propozycji (zbyt mało kandydatów).")
        return 0
    print(f"Proponowane cechy do weryfikacji (na podstawie: {', '.join(features)}):")
    for idx, item in enumerate(suggestions, 1):
        print(
            f"  {idx}. {item.feature:<22} gain={item.info_gain:.2f}  "
            f"wspiera=[{', '.join(item.supports)}]  "
            f"wyklucza=[{', '.join(item.rules_out)}]"
        )
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    from .mcp_server import serve_stdio

    kb_path = args.kb or _default_kb()
    memory = ConceptMemory.load(kb_path)
    return serve_stdio(memory, kb_path=kb_path, writable=args.writable)


def _split_feature_args(items: list[str] | tuple[str, ...]) -> list[str]:
    out: list[str] = []
    for item in items:
        out.extend(part for part in item.replace(",", " ").split() if part)
    return out


def _plural(count: int, one: str, few: str, many: str) -> str:
    if count == 1:
        return one
    if count % 10 in (2, 3, 4) and count % 100 not in (12, 13, 14):
        return few
    return many


def _print_header(memory: ConceptMemory) -> None:
    config = memory.config
    feature_count = len(memory.space.features)
    concept_count = len(memory.concepts)
    block_count = len(memory.space.block_names)
    print(f"Meta-neuron v{__version__} — Concept Memory")
    print(
        f"KB: {memory.name or '(bez nazwy)'} — "
        f"{feature_count} {_plural(feature_count, 'cecha', 'cechy', 'cech')}, "
        f"{concept_count} {_plural(concept_count, 'pojęcie', 'pojęcia', 'pojęć')}, "
        f"{block_count} {_plural(block_count, 'blok', 'bloki', 'bloków')}"
    )
    if memory.description:
        print(f"Opis: {memory.description}")
    print(
        f"Config: alpha={config.alpha:.2f}, theta={config.theta:.2f}, "
        f"gate_radius={config.gate_radius:.2f}, budget_cap={config.budget_cap:.2f}"
    )


def _print_query(result: QueryResult) -> None:
    print(f"Zapytanie: {', '.join(result.query.active_features)}")
    if not result.hits:
        print("  Brak pojęć ze wspólną cechą.")
        return
    for rank, hit in enumerate(result.hits, 1):
        _print_hit(hit, rank)

    constellation = result.constellation
    print()
    if constellation.members:
        print(f"  Konstelacja: {', '.join(constellation.members)}")
        if constellation.edges:
            passed = sum(1 for _, _, ok in constellation.edges if ok)
            print(
                f"  Spójność bram: {passed}/{len(constellation.edges)} "
                f"= {constellation.coherence:.0%}"
            )
        else:
            print("  Spójność bram: n/a (1 element)")
    else:
        print("  Konstelacja: brak elementów, które przeszły bramę.")


def _print_hit(hit: Hit, rank: int) -> None:
    breakdown = hit.score
    status = "PASS" if hit.gate.passed else "FAIL"
    print(
        f"  {rank}. {hit.concept.name:<18} "
        f"score={breakdown.score:.3f}  "
        f"dice={breakdown.dice:.2f}  "
        f"geom={breakdown.geom:.2f}  "
        f"struct={breakdown.struct:.2f}  "
        f"gate={status}"
    )
    print(f"     wspólne: {', '.join(hit.matched) if hit.matched else '-'}")
    if hit.missing:
        print(f"     brak w trafieniu: {', '.join(hit.missing)}")
    if hit.extra:
        print(f"     nadmiar w trafieniu: {', '.join(hit.extra)}")
    print(f"     brama: {'; '.join(hit.gate.reasons)}")


def _print_explain(result: ExplainResult) -> None:
    concept = result.concept
    print(f"Pojęcie: {concept.name}")
    if concept.description:
        print(f"Opis: {concept.description}")
    print(
        f"Aktywne cechy: {result.signature.n_active}/"
        f"{len(concept.space.features)}"
    )
    print(
        "Bloki: "
        + ", ".join(
            f"{name} {active}/{total}"
            for name, active, total in result.block_counts
        )
    )
    x, y, z = result.signature.centroid
    print(
        f"Sygnatura: centroid=({x:.2f}, {y:.2f}, {z:.2f}), "
        f"aktywność={result.signature.active_fraction:.3f}, "
        f"Z_W={result.signature.z_w:.3f}"
    )
    budget = result.budget
    print(
        f"Budżet: N={budget.n} R={budget.r_block} (flat={budget.r_flat}) "
        f"A={budget.a_active:.2f} V={budget.v_weak} "
        f"C_T={budget.c_t:.1f} Z_W={budget.z_w:.3f} Z_local={budget.z_local:.3f} "
        f"chi={budget.chi:.3f} rho={budget.rho:.2f} zeta={budget.zeta:.5f}"
    )
    print(
        "Cechy aktywne i stopień strukturalny "
        f"(theta={concept.space.config.theta:.2f}):"
    )
    for feature, degree in result.degrees:
        status = "port" if degree >= concept.space.config.theta else "dormant"
        print(f"  {feature:<20} {degree:.2f}  {status}")
    print("Sąsiedzi:")
    if not result.neighbors:
        print("  brak wspólnych cech")
    for rank, hit in enumerate(result.neighbors, 1):
        _print_hit(hit, rank)


def _print_comparison(
    reports: list[EvaluationReport],
    details: bool = False,
    baselines: bool = False,
) -> None:
    print("Porównanie jakości wyjaśnień (tylko zapytania z polem expect)")
    print()
    header = (
        f"{'KB':<20} {'zapytania':>9} {'top-1':>7} {'top-k':>7} "
        f"{'brama':>7} {'dice':>6} {'pokrycie':>9} {'spec.':>7} "
        f"{'margines':>9} {'rank':>6}"
    )
    print(header)
    print("-" * 114)
    for report in reports:
        print(
            f"{report.name:<20} {report.queries:>9} "
            f"{report.top1_accuracy:>6.0%} {report.topk_recall:>6.0%} "
            f"{report.gate_pass_rate:>6.0%} {report.mean_dice:>6.2f} "
            f"{report.mean_coverage:>9.2f} {report.mean_specificity:>7.2f} "
            f"{report.mean_margin:>9.2f} {report.mean_rank:>6.2f}"
        )
        if report.noise_queries:
            print(
                f"  -> odrzucone zapytania szumowe przez bramę: "
                f"{report.noise_gate_rejected}/{report.noise_queries}"
            )
    if baselines:
        print()
        print("Porównanie obiektywne z baseline'ami (top-1 / top-k / MRR / margines):")
        for report in reports:
            if not report.baselines:
                continue
            print(f"  [{report.name}]")
            for row in report.baselines:
                print(
                    f"    {row.method:<12} top-1={row.top1_accuracy:>5.0%}  "
                    f"top-k={row.topk_recall:>5.0%}  MRR={row.mrr:.3f}  "
                    f"margines={row.mean_margin:.3f}"
                )
    print()
    print("Legenda:")
    print("  top-1 / top-k = czy oczekiwane pojęcie wygrało / było w wynikach;")
    print("  brama = udział oczekiwanych trafień, dla których meta-krawędź przeszła;")
    print("  pokrycie = część cech zapytania wyjaśniona przez trafienie;")
    print("  spec. = część cech trafienia pokryta przez zapytanie;")
    print("  margines = przewaga top-1 nad top-2 (im wyżej, tym wyraźniejszy wybór);")
    print("  rank = średni ranking oczekiwanego pojęcia (top-k+1, gdy go brak).")
    print("  Metryki są opisowe; nie ma jednego wyniku 'jakości wyjaśnień'.")

    if not details:
        return
    for report in reports:
        print()
        print(f"== {report.name} ==")
        if report.description:
            print(report.description)
        for row in report.rows:
            status = "OK" if row.top1_ok else "FAIL"
            rank = str(row.rank) if row.rank is not None else ">top-k"
            score = (
                f"{row.expected_score:.3f}"
                if row.expected_score is not None
                else "brak"
            )
            print(
                f"  [{status}] {row.label}: top-1={row.top1 or 'brak'}, "
                f"oczekiwano={row.expected}, rank={rank}, score={score}"
            )
            print(
                f"       dice={row.dice:.2f} pokrycie={row.coverage:.2f} "
                f"spec.={row.specificity:.2f} "
                f"gate={'PASS' if row.gate_passed else 'FAIL'}"
            )
            print(
                f"       wspólne: "
                f"{', '.join(row.matched) if row.matched else '-'}"
            )
            if row.missing:
                print(f"       brak w trafieniu: {', '.join(row.missing)}")
            if row.extra:
                print(f"       nadmiar w trafieniu: {', '.join(row.extra)}")
            if row.reasons:
                print(f"       brama: {'; '.join(row.reasons)}")


def run_selftest(memory: ConceptMemory) -> int:
    results: list[tuple[str, bool, str]] = []

    def check(name: str, function) -> None:
        try:
            ok, detail = function()
        except Exception as error:  # noqa: BLE001 - selftest reports every failure
            ok, detail = False, f"{type(error).__name__}: {error}"
        results.append((name, ok, detail))
        suffix = f" — {detail}" if detail else ""
        print(f"[{'PASS' if ok else 'FAIL'}] {name}{suffix}")

    def triangular():
        for n in range(2, 101):
            if math.comb(n, 2) != (n - 1) * n // 2:
                return False, f"n={n}"
        if math.comb(24, 2) != 276 or 23 * 24 // 2 != 276:
            return False, "C(24,2) != 276"
        return True, "C(n,2)=T(n-1); C(24,2)=276"

    def geometry():
        config = memory.space.config
        for feature, point in zip(memory.space.features, memory.space.positions):
            radius = math.sqrt(sum(value * value for value in point))
            if not config.r_min - 1e-9 <= radius <= config.r_max + 1e-9:
                return False, f"{feature} r={radius:.3f}"
        for i in range(len(memory.space.positions)):
            for j in range(i + 1, len(memory.space.positions)):
                distance = math.dist(
                    memory.space.positions[i], memory.space.positions[j]
                )
                if distance < config.eps - 1e-12:
                    return (
                        False,
                        f"{memory.space.features[i]}~"
                        f"{memory.space.features[j]} d={distance:.3f}",
                    )
        return True, f"{len(memory.space.features)} cech, min d >= {config.eps}"

    def blocks():
        seen = set()
        for members in memory.space.block_members:
            for index in members:
                if index in seen:
                    return False, "cecha w więcej niż jednym bloku"
                seen.add(index)
        if len(seen) != len(memory.space.features):
            return False, "bloki nie pokrywają wszystkich cech"
        if len(memory.space.edges) >= memory.space.flat_edge_count:
            return (
                False,
                f"R_block={len(memory.space.edges)} >= "
                f"R_flat={memory.space.flat_edge_count}",
            )
        return (
            True,
            f"R_block={len(memory.space.edges)} < "
            f"R_flat={memory.space.flat_edge_count}",
        )

    def budget():
        for concept in memory.concepts.values():
            report = concept.budget()
            if not 0 < report.z_w < 1:
                return False, f"{concept.name}: Z_W={report.z_w:.3f}"
            if not 0 < report.chi < 1:
                return False, f"{concept.name}: chi={report.chi:.3f}"
            if report.rho <= 0 or report.zeta <= 0:
                return False, f"{concept.name}: rho/zeta"
        return True, f"{len(memory.concepts)} pojęć w budżecie"

    def determinism():
        data = memory.to_dict()
        copy = ConceptMemory.from_dict(data)
        if copy.to_dict() != data:
            return False, "to_dict różni się po przeładowaniu"
        if memory.queries:
            first = memory.queries[0]["features"]
            left = memory.query(first)
            right = copy.query(first)
            left_hits = [
                (hit.concept.name, round(hit.score.score, 12))
                for hit in left.hits
            ]
            right_hits = [
                (hit.concept.name, round(hit.score.score, 12))
                for hit in right.hits
            ]
            if left_hits != right_hits:
                return False, "zapytanie różni się po przeładowaniu"
        return True, "to_dict + zapytanie deterministyczne"

    def json_roundtrip():
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "kb.json"
            memory.save(target)
            copy = ConceptMemory.load(target)
            if copy.to_dict() != memory.to_dict():
                return False, "round-trip różni się"
        return True, "save/load round-trip"

    def dead_port():
        config = MetaConfig()
        space = FeatureSpace.from_groups({"tiny": ["a", "b"]}, config)
        left = World.from_features("left", ["a"], space)
        right = World.from_features("right", ["a"], space)
        port = find_port(left, right, config)
        if port.valid:
            return False, "martwy port został zaakceptowany"
        return True, "martwa tkanka odrzucona (bez fallbacku)"

    def live_port():
        config = MetaConfig()
        space = FeatureSpace.from_groups({"g": ["a", "b", "c", "d"]}, config)
        left = World.from_features("left", ["a", "b"], space)
        right = World.from_features("right", ["a", "b"], space)
        port = find_port(left, right, config)
        if not port.valid:
            return False, "żywy port został odrzucony"
        return True, "żywy port zaakceptowany"

    def budget_gate():
        config = MetaConfig()
        features = [f"f{index}" for index in range(20)]
        space = FeatureSpace.from_groups({"all": features}, config)
        dense_a = World.from_features("dense_a", features, space)
        dense_b = World.from_features("dense_b", features, space)
        decision = gate(dense_a, dense_b, config)
        if decision.passed:
            return False, "gęste światy przeszły bramę budżetu"
        if not any("FAIL budget" in reason for reason in decision.reasons):
            return False, "brak powodu FAIL budget"
        return True, f"budget={decision.budget_sum:.2f}>{config.budget_cap:.2f}"

    def demo_queries():
        if not memory.queries:
            return True, "brak zapytań demo"
        for query in memory.queries:
            expected = query.get("expect")
            if not expected:
                continue
            result = memory.query(query["features"])
            if not result.hits:
                return False, f"{query.get('label')}: brak trafień"
            top = result.hits[0].concept.name
            if top != expected:
                return (
                    False,
                    f"{query.get('label')}: top={top}, oczekiwano={expected}",
                )
        return True, f"{len(memory.queries)} zapytań demo"

    def unknown_feature():
        try:
            memory.query(["__no_such_feature__"])
        except UnknownFeatureError:
            return True, "UnknownFeatureError"
        return False, "nieznana cecha została zaakceptowana"

    def unknown_concept():
        try:
            memory.explain("__no_such_concept__")
        except MetaNeuronError:
            return True, "MetaNeuronError"
        return False, "nieznane pojęcie zostało zaakceptowane"

    check("liczby trójkątne", triangular)
    check("geometria cech", geometry)
    check("bloki i kompresja", blocks)
    check("budżet", budget)
    check("determinizm", determinism)
    check("JSON round-trip", json_roundtrip)
    check("martwy port", dead_port)
    check("żywy port", live_port)
    check("brama budżetu", budget_gate)
    check("zapytania demo", demo_queries)
    check("nieznana cecha", unknown_feature)
    check("nieznane pojęcie", unknown_concept)

    passed = sum(1 for _, ok, _ in results if ok)
    print()
    print(f"{passed}/{len(results)} sprawdzeń zaliczonych")
    return 0 if passed == len(results) else 1
