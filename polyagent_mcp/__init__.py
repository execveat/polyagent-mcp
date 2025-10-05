"""FastMCP bridge that exposes Claude-style agent definitions to any MCP client."""

__all__ = ["mcp", "create_mcp_server"]


def __getattr__(name: str):
    """Lazy import to avoid creating mcp object at import time.

    This allows the CLI entry point to import the module without triggering
    agent discovery, which would fail if POLYAGENT_MCP_DIR is not set.
    """
    if name == "mcp":
        from polyagent_mcp.server import mcp
        return mcp
    elif name == "create_mcp_server":
        from polyagent_mcp.server import create_mcp_server
        return create_mcp_server
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
