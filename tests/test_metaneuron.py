"""Unit tests for the metaneuron Concept Memory package."""

from __future__ import annotations

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from metaneuron import (
    ConceptMemory,
    ConfigError,
    FeatureSpace,
    MetaConfig,
    MetaNeuronError,
    UnknownFeatureError,
    World,
    evaluate,
)
from metaneuron.cli import main as cli_main
from metaneuron.mcp_server import MCPServer, serve_stdio
from metaneuron.metrics import dice, find_port, gate, score, weighted_dice

REPO_ROOT = Path(__file__).resolve().parent.parent
DIAGNOSTICS_KB = REPO_ROOT / "examples" / "diagnostics.json"
TOPICS_KB = REPO_ROOT / "examples" / "topics.json"
INCIDENTS_KB = REPO_ROOT / "examples" / "benchmark_incidents.json"


class TestGeometryAndBlocks(unittest.TestCase):
    def test_shell_radii_and_separation(self) -> None:
        config = MetaConfig()
        space = FeatureSpace.from_features(
            [f"f{i:02d}" for i in range(20)],
            config,
            blocks=4,
        )
        self.assertEqual(space.n, 21)
        self.assertEqual(space.flat_edge_count, math.comb(21, 2))
        for pos in space.positions:
            radius = math.sqrt(sum(coord * coord for coord in pos))
            self.assertGreaterEqual(radius, config.r_min - 1e-9)
            self.assertLessEqual(radius, config.r_max + 1e-9)
        for i in range(len(space.positions)):
            for j in range(i + 1, len(space.positions)):
                self.assertGreaterEqual(
                    math.dist(space.positions[i], space.positions[j]),
                    config.eps - 1e-12,
                )

    def test_block_partition_and_compression(self) -> None:
        memory = ConceptMemory.load(DIAGNOSTICS_KB)
        space = memory.space
        seen = [index for group in space.block_members for index in group]
        self.assertEqual(len(seen), len(space.features))
        self.assertEqual(len(set(seen)), len(space.features))
        self.assertLess(len(space.edges), space.flat_edge_count)

    def test_n_max_limit_enforced(self) -> None:
        config = MetaConfig(n_max=5)
        with self.assertRaises(ConfigError):
            FeatureSpace.from_features(["a", "b", "c", "d", "e"], config)


class TestBudgetAndGates(unittest.TestCase):
    def test_budget_metrics_consistency(self) -> None:
        memory = ConceptMemory.load(DIAGNOSTICS_KB)
        for concept in memory.concepts.values():
            report = concept.budget()
            self.assertEqual(report.r_flat, memory.space.flat_edge_count)
            self.assertEqual(report.r_block, len(memory.space.edges))
            self.assertAlmostEqual(report.chi, report.r_block / report.r_flat)
            self.assertGreater(report.z_w, 0.0)
            self.assertLess(report.z_w, 1.0)
            self.assertGreater(report.rho, 0.0)
            self.assertGreater(report.zeta, 0.0)

    def test_dead_port_rejected_without_fallback(self) -> None:
        config = MetaConfig()
        space = FeatureSpace.from_groups({"pair": ["a", "b"]}, config)
        left = World.from_features("left", ["a"], space)
        right = World.from_features("right", ["b"], space)
        port = find_port(left, right, config)
        self.assertFalse(port.valid)
        self.assertEqual(port.reason, "dead_tissue")
        decision = gate(left, right, config)
        self.assertFalse(decision.passed)
        self.assertIn("port=dead_tissue", "; ".join(decision.reasons))

    def test_live_port_and_budget_gate(self) -> None:
        config = MetaConfig()
        features = [f"f{i}" for i in range(20)]
        space = FeatureSpace.from_groups({"dense": features}, config)
        dense_a = World.from_features("dense_a", features, space)
        dense_b = World.from_features("dense_b", features, space)
        port = find_port(dense_a, dense_b, config)
        self.assertTrue(port.valid)
        decision = gate(dense_a, dense_b, config)
        self.assertFalse(decision.passed)
        self.assertTrue(any("FAIL budget=" in r for r in decision.reasons))


class TestConceptMemoryAndEvaluation(unittest.TestCase):
    def test_diagnostics_queries_and_explain(self) -> None:
        memory = ConceptMemory.load(DIAGNOSTICS_KB)
        result = memory.query(["paper_jam", "roller_noise", "wrinkled_paper"])
        self.assertGreaterEqual(len(result.hits), 1)
        top = result.hits[0]
        self.assertEqual(top.concept.name, "paper_feed")
        self.assertTrue(top.gate.passed)
        self.assertEqual(top.matched, ("paper_jam", "roller_noise", "wrinkled_paper"))
        self.assertEqual(top.missing, ())
        self.assertEqual(top.extra, ("double_feed", "not_printing"))

        explained = memory.explain("paper_feed")
        self.assertEqual(explained.concept.name, "paper_feed")
        self.assertEqual(explained.signature.n_active, 5)
        self.assertGreaterEqual(len(explained.neighbors), 1)

    def test_weighted_features_and_dice_edge_case(self) -> None:
        self.assertEqual(dice(set(), set()), 1.0)
        config = MetaConfig()
        space = FeatureSpace.from_groups({"g": ["a", "b", "c", "d"]}, config)
        w = World.from_features("w", {"a": 0.9, "b": 0.4, "c": 0.6}, space)
        self.assertEqual(w.active_features, ("a", "c"))
        s = score(w, w, config)
        self.assertAlmostEqual(s.score, 1.0)

    def test_json_roundtrip_and_determinism(self) -> None:
        memory = ConceptMemory.load(TOPICS_KB)
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "copy.json"
            memory.save(target)
            reloaded = ConceptMemory.load(target)
        self.assertEqual(memory.to_dict(), reloaded.to_dict())
        q1 = memory.query(["sql", "database", "performance"])
        q2 = reloaded.query(["sql", "database", "performance"])
        self.assertEqual(
            [(h.concept.name, round(h.score.score, 12)) for h in q1.hits],
            [(h.concept.name, round(h.score.score, 12)) for h in q2.hits],
        )

    def test_evaluate_both_example_kbs(self) -> None:
        for kb_path in (DIAGNOSTICS_KB, TOPICS_KB, INCIDENTS_KB):
            memory = ConceptMemory.load(kb_path)
            report = evaluate(memory)
            self.assertEqual(
                report.queries + report.noise_queries, len(memory.queries)
            )
            self.assertAlmostEqual(report.top1_accuracy, 1.0)
            self.assertAlmostEqual(report.topk_recall, 1.0)
            self.assertEqual(len(report.baselines), 3)

        inc_report = evaluate(ConceptMemory.load(INCIDENTS_KB))
        self.assertGreaterEqual(inc_report.noise_queries, 2)
        self.assertEqual(inc_report.noise_gate_rejected, inc_report.noise_queries)

    def test_cooccurrence_pulls_related_cross_block_features(self) -> None:
        raw = json.loads(DIAGNOSTICS_KB.read_text(encoding="utf-8"))
        raw_hash = dict(raw, config={**raw["config"], "placement": "hash"})
        mem_co = ConceptMemory.from_dict(raw)
        mem_hash = ConceptMemory.from_dict(raw_hash)

        def pair_dist(mem: ConceptMemory, a: str, b: str) -> float:
            ia, ib = mem.space.index[a], mem.space.index[b]
            return math.dist(mem.space.positions[ia], mem.space.positions[ib])

        # wrinkled_paper (paper) and faded_print (imaging) co-occur in fuser_unit
        self.assertLess(
            pair_dist(mem_co, "wrinkled_paper", "faded_print"),
            pair_dist(mem_hash, "wrinkled_paper", "faded_print"),
        )

    def test_scalable_vocab_and_world_n_max(self) -> None:
        memory = ConceptMemory.load(INCIDENTS_KB)
        self.assertEqual(len(memory.space.features), 30)
        too_many = list(memory.space.features[:24])
        with self.assertRaises(ConfigError):
            World.from_features("bloated", too_many, memory.space)

    def test_soft_weights_rejected_bridge_and_suggest(self) -> None:
        self.assertAlmostEqual(
            weighted_dice((1.0, 0.5, 0.0), (1.0, 1.0, 0.0)),
            2.0 * 1.5 / 3.5,
        )
        memory = ConceptMemory.load(DIAGNOSTICS_KB)
        soft = memory.query({"faded_print": 1.0, "streaks": 0.8, "toner_low": 0.4})
        self.assertEqual(soft.hits[0].concept.name, "toner_cartridge")

        filtered = memory.query(["faded_print", "streaks"], rejected=["toner_low"])
        self.assertNotIn("toner_cartridge", [h.concept.name for h in filtered.hits])

        suggestions = memory.suggest_next_feature(["faded_print", "streaks"])
        self.assertGreaterEqual(len(suggestions), 1)
        self.assertGreater(suggestions[0].info_gain, 0.0)

        bridged = memory.query(["double_feed"], allow_bridge=True, top_k=10)
        self.assertGreaterEqual(len(bridged.hits), 1)

        const = memory.check_constellation(["paper_feed", "fuser_unit"])
        self.assertEqual(const.members, ("paper_feed", "fuser_unit"))
        self.assertEqual(const.coherence, 1.0)

    def test_error_handling(self) -> None:
        memory = ConceptMemory.load(DIAGNOSTICS_KB)
        with self.assertRaises(UnknownFeatureError):
            memory.query(["non_existent_symptom"])
        with self.assertRaises(MetaNeuronError):
            memory.explain("non_existent_concept")
        with self.assertRaises(ConfigError):
            memory.query([])
        with self.assertRaises(ConfigError):
            MetaConfig(w_dice=0.5, w_geom=0.5, w_struct=0.5, w_activity=0.0).validate()
        with self.assertRaises(ConfigError):
            ConceptMemory.from_dict({"groups": {"g": ["a"]}, "concepts": []})
        with self.assertRaises(ConfigError):
            MetaConfig.from_dict({"unknown_param": 1})


class TestCLI(unittest.TestCase):
    def test_cli_selftest_compare_and_suggest(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code_self = cli_main(["selftest"])
            code_cmp = cli_main(["compare", "--baselines", "--details"])
            code_sug = cli_main(["suggest", "--features", "faded_print", "streaks"])
        output = buf.getvalue()
        self.assertEqual(code_self, 0)
        self.assertEqual(code_cmp, 0)
        self.assertEqual(code_sug, 0)
        self.assertIn("12/12 sprawdzeń zaliczonych", output)
        self.assertIn("diagnostics", output)
        self.assertIn("topics", output)
        self.assertIn("benchmark_incidents", output)
        self.assertIn("dice_only", output)
        self.assertIn("idf_cosine", output)


class TestMCPServer(unittest.TestCase):
    def test_mcp_protocol_and_all_tools(self) -> None:
        memory = ConceptMemory.load(DIAGNOSTICS_KB)
        server = MCPServer(memory)

        init = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        self.assertEqual(init["result"]["serverInfo"]["name"], "metaneuron")
        self.assertIsNone(
            server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"})
        )

        tools = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tool_names = {t["name"] for t in tools["result"]["tools"]}
        self.assertEqual(
            tool_names,
            {
                "memory_list",
                "memory_query",
                "memory_explain",
                "memory_suggest_next",
                "memory_check_constellation",
                "memory_add_concept",
            },
        )

        q_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "memory_query",
                    "arguments": {"features": ["faded_print", "streaks"]},
                },
            }
        )
        self.assertFalse(q_resp["result"]["isError"])
        q_data = json.loads(q_resp["result"]["content"][0]["text"])
        self.assertEqual(q_data["hits"][0]["concept"], "toner_cartridge")
        self.assertGreaterEqual(len(q_data["suggested_next_features"]), 1)

        exp_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "memory_explain", "arguments": {"name": "paper_feed"}},
            }
        )
        self.assertFalse(exp_resp["result"]["isError"])

        const_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "memory_check_constellation",
                    "arguments": {"names": ["paper_feed", "fuser_unit"]},
                },
            }
        )
        self.assertEqual(
            json.loads(const_resp["result"]["content"][0]["text"])["coherence"], 1.0
        )

        res_list = server.handle_message(
            {"jsonrpc": "2.0", "id": 6, "method": "resources/list"}
        )
        uri = res_list["result"]["resources"][0]["uri"]
        res_read = server.handle_message(
            {"jsonrpc": "2.0", "id": 7, "method": "resources/read", "params": {"uri": uri}}
        )
        self.assertIn("paper_feed", res_read["result"]["contents"][0]["text"])

    def test_mcp_stdio_and_writable_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kb_copy = Path(tmp) / "kb.json"
            kb_copy.write_text(DIAGNOSTICS_KB.read_text(encoding="utf-8"), encoding="utf-8")
            mem = ConceptMemory.load(kb_copy)

            requests = "\n".join(
                [
                    json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}),
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 2,
                            "method": "tools/call",
                            "params": {
                                "name": "memory_add_concept",
                                "arguments": {
                                    "name": "loose_tray",
                                    "features": ["paper_jam", "double_feed"],
                                    "description": "Niedomknięta kaseta papieru.",
                                    "save": True,
                                },
                            },
                        }
                    ),
                ]
            )
            out_buf = io.StringIO()
            code = serve_stdio(
                mem,
                kb_path=kb_copy,
                writable=True,
                stdin=io.StringIO(requests + "\n"),
                stdout=out_buf,
            )
            self.assertEqual(code, 0)
            lines = [json.loads(line) for line in out_buf.getvalue().splitlines() if line]
            self.assertEqual(len(lines), 2)
            payload = json.loads(lines[1]["result"]["content"][0]["text"])
            self.assertTrue(payload["persisted"])
            reloaded = ConceptMemory.load(kb_copy)
            self.assertIn("loose_tray", reloaded.concepts)


if __name__ == "__main__":
    unittest.main()
