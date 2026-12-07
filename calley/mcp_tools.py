"""MCP (Model Context Protocol) integration for Sarvam and external tool servers."""

from loguru import logger
from mcp import StdioServerParameters
from mcp.client.session_group import StreamableHttpParameters

from calley.config import CalleySettings
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.services.mcp_service import MCPClient


def _tools_filter(settings: CalleySettings) -> list[str] | None:
    """Return the allowed tool names, or ``None`` to expose every tool."""
    names = [n.strip() for n in settings.sarvam_mcp_tools.split(",") if n.strip()]
    if not names or names == ["*"]:
        return None
    return names


def _build_client(settings: CalleySettings) -> MCPClient | None:
    tools_filter = _tools_filter(settings)

    if settings.mcp_server_url:
        headers: dict[str, str] = {}
        if settings.mcp_auth_token:
            headers["Authorization"] = f"Bearer {settings.mcp_auth_token}"
        elif settings.sarvam_api_key:
            headers["api-subscription-key"] = settings.sarvam_api_key
        return MCPClient(
            server_params=StreamableHttpParameters(
                url=settings.mcp_server_url,
                headers=headers or None,
            ),
            tools_filter=tools_filter,
        )

    if settings.sarvam_mcp_enabled:
        return MCPClient(
            server_params=StdioServerParameters(
                command=settings.sarvam_mcp_command,
                args=settings.sarvam_mcp_args.split(),
                env={"SARVAM_API_KEY": settings.sarvam_api_key},
            ),
            tools_filter=tools_filter,
        )

    return None


async def load_sarvam_mcp_tools(settings: CalleySettings) -> list[FunctionSchema]:
    """Connect to Sarvam MCP (or a configured ``MCP_SERVER_URL``) and return its tools.

    Supports:
    1. Remote Streamable HTTP MCP when ``MCP_SERVER_URL`` is set (for example,
       ``https://mcp.sarvam.ai/voice-agents`` with ``MCP_AUTH_TOKEN``).
    2. Local stdio Sarvam MCP server (``sarvam-mcp``) when ``SARVAM_MCP_ENABLED=true``,
       passing ``SARVAM_API_KEY`` to the server process.

    Only the tools named in ``SARVAM_MCP_TOOLS`` are returned. The schemas carry
    their call handlers, so passing them to ``LLMContext(tools=...)`` registers
    them with the LLM; the connection closes when the pipeline ends.

    Returns:
        The allowed tools, or ``[]`` if MCP is disabled or unavailable.
    """
    mcp_client = _build_client(settings)
    if mcp_client is None:
        return []

    try:
        tools = list((await mcp_client.tools()).standard_tools)
    except Exception as exc:
        logger.warning(f"Failed to connect to Sarvam MCP server: {exc}")
        return []

    logger.info(f"Loaded {len(tools)} Sarvam MCP tools: {[t.name for t in tools]}")
    return tools
