"""`chamber.agents`: host-side multimodal agents for Chamber worlds.

Harbor import paths: `chamber.agents.vlm:EmbodiedVLMAgent` (`kind = "world"`),
`chamber.agents.policy_agent:PolicyServerAgent` (`kind = "world"`, VLA/WAM policy
servers) and `chamber.agents.build_agent:ChamberBuildAgent` (`kind = "build"`). All
agents are imported lazily so the backends, context budget and MCP
bridge stay importable without loading Harbor's agent stack.
"""

from typing import Any

from chamber.agents.backends import (
    DummyPixelSolverVLMBackend,
    OpenAICompatibleVLMBackend,
    ScriptedVLMBackend,
    VLMBackend,
    VLMBackendError,
    VLMResponse,
    VLMToolCall,
    load_backend,
)
from chamber.agents.context import BudgetStats, ContextBudget
from chamber.agents.mcp_bridge import (
    ExecMcpTransport,
    McpBridge,
    McpBridgeError,
    McpToolResult,
    SubprocessMcpTransport,
)


def __getattr__(name: str) -> Any:
    if name == "EmbodiedVLMAgent":
        from chamber.agents.vlm import EmbodiedVLMAgent

        return EmbodiedVLMAgent
    if name == "PolicyServerAgent":
        from chamber.agents.policy_agent import PolicyServerAgent

        return PolicyServerAgent
    if name == "ChamberBuildAgent":
        from chamber.agents.build_agent import ChamberBuildAgent

        return ChamberBuildAgent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BudgetStats",
    "ChamberBuildAgent",
    "ContextBudget",
    "DummyPixelSolverVLMBackend",
    "EmbodiedVLMAgent",
    "ExecMcpTransport",
    "McpBridge",
    "McpBridgeError",
    "McpToolResult",
    "OpenAICompatibleVLMBackend",
    "PolicyServerAgent",
    "ScriptedVLMBackend",
    "SubprocessMcpTransport",
    "VLMBackend",
    "VLMBackendError",
    "VLMResponse",
    "VLMToolCall",
    "load_backend",
]
