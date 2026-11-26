"""Zero-dependency MCP (Model Context Protocol) stdio server for metaneuron."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, TextIO

from . import __version__
from .memory import ConceptMemory, Hit
from .model import MetaNeuronError

PROTOCOL_VERSION = "2024-11-05"

TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "memory_list",
        "description": (
            "List the loaded knowledge base: feature blocks, valid feature names, "
            "and stored concepts."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_query",
        "description": (
            "Query deterministic concept memory with observed features (list or "
            "{feature: confidence} map) and optional rejected features. Returns ranked "
            "concepts, gate decisions with reasons, matched/missing/extra features, "
            "constellation coherence, and suggested next features to check."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "features": {
                    "description": "Observed features as array of names or {name: weight} object.",
                    "oneOf": [
                        {"type": "array", "items": {"type": "string"}},
                        {"type": "object", "additionalProperties": {"type": "number"}},
                    ],
                },
                "rejected": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional features explicitly ruled out.",
                },
                "top_k": {"type": "integer", "minimum": 1},
                "allow_bridge": {
                    "type": "boolean",
                    "description": "Allow hits connected only by a living geometric port.",
                },
            },
            "required": ["features"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_explain",
        "description": (
            "Inspect one stored concept: active features, block counts, signature, "
            "complexity budget, structural degrees/ports, and neighbor concepts."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "neighbors": {"type": "integer", "minimum": 0},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_suggest_next",
        "description": (
            "Suggest the most informative unseen features to ask/verify next in order "
            "to disambiguate the top candidate concepts."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "features": {
                    "oneOf": [
                        {"type": "array", "items": {"type": "string"}},
                        {"type": "object", "additionalProperties": {"type": "number"}},
                    ],
                },
                "rejected": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "limit": {"type": "integer", "minimum": 1},
            },
            "required": ["features"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_check_constellation",
        "description": (
            "Check pairwise meta-edge gates, living ports, and overall coherence "
            "among a list of concept names."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "names": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["names"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_add_concept",
        "description": (
            "Add a new concept to concept memory (persisted to disk only when the "
            "server was started with --writable and save=true)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "features": {
                    "oneOf": [
                        {"type": "array", "items": {"type": "string"}},
                        {"type": "object", "additionalProperties": {"type": "number"}},
                    ],
                },
                "description": {"type": "string"},
                "save": {"type": "boolean"},
            },
            "required": ["name", "features"],
            "additionalProperties": False,
        },
    },
)


class MCPServer:
    """In-process JSON-RPC 2.0 handler for metaneuron MCP tools."""

    def __init__(
        self,
        memory: ConceptMemory,
        kb_path: Path | None = None,
        writable: bool = False,
    ) -> None:
        self.memory = memory
        self.kb_path = kb_path
        self.writable = writable
        self._handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "memory_list": self._tool_list,
            "memory_query": self._tool_query,
            "memory_explain": self._tool_explain,
            "memory_suggest_next": self._tool_suggest_next,
            "memory_check_constellation": self._tool_check_constellation,
            "memory_add_concept": self._tool_add_concept,
        }

    def handle_message(self, message: dict[str, Any]) -> dict[str, Any] | None:
        request_id = message.get("id")
        method = message.get("method")
        params = message.get("params") or {}

        if not isinstance(method, str):
            return _error_response(request_id, -32600, "Invalid Request")

        if method.startswith("notifications/"):
            return None

        try:
            if method == "initialize":
                result = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}, "resources": {}},
                    "serverInfo": {"name": "metaneuron", "version": __version__},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": list(TOOLS)}
            elif method == "tools/call":
                result = self._handle_tool_call(params)
            elif method == "resources/list":
                result = {
                    "resources": [
                        {
                            "uri": "metaneuron://kb/summary",
                            "name": self.memory.name or "concept-memory",
                            "description": self.memory.description or "Loaded concept memory",
                            "mimeType": "application/json",
                        }
                    ]
                }
            elif method == "resources/read":
                uri = params.get("uri")
                if uri != "metaneuron://kb/summary":
                    return _error_response(request_id, -32602, f"Unknown resource: {uri}")
                payload = json.dumps(self._tool_list({}), ensure_ascii=False, indent=2)
                result = {
                    "contents": [
                        {
                            "uri": uri,
                            "mimeType": "application/json",
                            "text": payload,
                        }
                    ]
                }
            else:
                return _error_response(request_id, -32601, f"Method not found: {method}")
        except Exception as error:  # noqa: BLE001 - return clean JSON-RPC error
            return _error_response(request_id, -32603, str(error))

        if request_id is None:
            return None
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    def _handle_tool_call(self, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if not isinstance(name, str) or name not in self._handlers:
            return _tool_result({"error": f"Unknown tool: {name!r}"}, is_error=True)
        if not isinstance(arguments, dict):
            return _tool_result({"error": "Tool arguments must be an object"}, is_error=True)
        try:
            payload = self._handlers[name](arguments)
        except (MetaNeuronError, ValueError, TypeError) as error:
            return _tool_result({"error": str(error)}, is_error=True)
        return _tool_result(payload, is_error=False)

    def _tool_list(self, _args: dict[str, Any]) -> dict[str, Any]:
        return {
            "kb_name": self.memory.name,
            "description": self.memory.description,
            "groups": self.memory.space.group_map(),
            "features": list(self.memory.space.features),
            "concepts": [
                {
                    "name": c.name,
                    "description": c.description,
                    "features": list(c.active_features),
                }
                for c in self.memory.concepts.values()
            ],
        }

    def _tool_query(self, args: dict[str, Any]) -> dict[str, Any]:
        features = args["features"]
        rejected = args.get("rejected") or ()
        top_k = args.get("top_k")
        allow_bridge = bool(args.get("allow_bridge", False))

        result = self.memory.query(
            features,
            top_k=top_k,
            allow_bridge=allow_bridge,
            rejected=rejected,
        )
        suggestions = self.memory.suggest_next_feature(
            features,
            top_k=max(top_k or self.memory.config.top_k, 5),
            rejected=rejected,
        )
        return {
            "query_features": {
                f: round(w, 4)
                for f, w in zip(self.memory.space.features, result.query.weights)
                if w > 0.0
            },
            "hits": [_serialize_hit(hit) for hit in result.hits],
            "constellation": asdict(result.constellation),
            "suggested_next_features": [asdict(item) for item in suggestions],
        }

    def _tool_explain(self, args: dict[str, Any]) -> dict[str, Any]:
        explained = self.memory.explain(
            str(args["name"]),
            neighbors=int(args.get("neighbors", 5)),
        )
        return {
            "name": explained.concept.name,
            "description": explained.concept.description,
            "active_features": list(explained.concept.active_features),
            "signature": asdict(explained.signature),
            "budget": asdict(explained.budget),
            "block_counts": [
                {"block": b, "active": a, "total": t}
                for b, a, t in explained.block_counts
            ],
            "degrees": [
                {
                    "feature": feat,
                    "degree": round(deg, 4),
                    "status": "port" if deg >= self.memory.config.theta else "dormant",
                }
                for feat, deg in explained.degrees
            ],
            "neighbors": [_serialize_hit(hit) for hit in explained.neighbors],
        }

    def _tool_suggest_next(self, args: dict[str, Any]) -> dict[str, Any]:
        suggestions = self.memory.suggest_next_feature(
            args["features"],
            rejected=args.get("rejected") or (),
            limit=int(args.get("limit", 3)),
        )
        return {"suggestions": [asdict(item) for item in suggestions]}

    def _tool_check_constellation(self, args: dict[str, Any]) -> dict[str, Any]:
        report = self.memory.check_constellation(args["names"])
        return asdict(report)

    def _tool_add_concept(self, args: dict[str, Any]) -> dict[str, Any]:
        name = str(args["name"]).strip()
        features = args["features"]
        description = str(args.get("description", ""))
        save = bool(args.get("save", False))
        world = self.memory.add_concept(name, features, description)
        persisted = False
        if save:
            if not self.writable or self.kb_path is None:
                raise MetaNeuronError(
                    "zapis na dysk wymaga uruchomienia serwera MCP z flagą --writable"
                )
            self.memory.save(self.kb_path)
            persisted = True
        return {
            "added": world.name,
            "active_features": list(world.active_features),
            "persisted": persisted,
        }


def _serialize_hit(hit: Hit) -> dict[str, Any]:
    return {
        "concept": hit.concept.name,
        "description": hit.concept.description,
        "score": asdict(hit.score),
        "gate": {
            "passed": hit.gate.passed,
            "shared": list(hit.gate.shared),
            "centroid_distance": round(hit.gate.centroid_distance, 4),
            "budget_sum": round(hit.gate.budget_sum, 4),
            "local_budget_sum": round(hit.gate.local_budget_sum, 4),
            "port": asdict(hit.gate.port),
            "reasons": list(hit.gate.reasons),
        },
        "matched": list(hit.matched),
        "missing": list(hit.missing),
        "extra": list(hit.extra),
    }


def _tool_result(payload: dict[str, Any], is_error: bool) -> dict[str, Any]:
    return {
        "content": [
            {"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}
        ],
        "isError": is_error,
    }


def _error_response(
    request_id: Any, code: int, message: str
) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": code, "message": message},
    }


def serve_stdio(
    memory: ConceptMemory,
    kb_path: Path | None = None,
    writable: bool = False,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> int:
    """Run line-delimited JSON-RPC 2.0 MCP loop over stdio."""
    in_stream = stdin or sys.stdin
    out_stream = stdout or sys.stdout
    server = MCPServer(memory, kb_path=kb_path, writable=writable)

    for raw_line in in_stream:
        line = raw_line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError as error:
            resp = _error_response(None, -32700, f"Parse error: {error}")
            out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
            out_stream.flush()
            continue

        if not isinstance(message, dict):
            resp = _error_response(None, -32600, "Invalid Request")
            out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
            out_stream.flush()
            continue

        response = server.handle_message(message)
        if response is not None:
            out_stream.write(json.dumps(response, ensure_ascii=False) + "\n")
            out_stream.flush()
    return 0
