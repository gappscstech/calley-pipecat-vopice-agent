"""MCP (Model Context Protocol) integration for Sarvam and external tool servers."""

from loguru import logger
from mcp import StdioServerParameters
from mcp.client.session_group import StreamableHttpParameters

from calley.config import CalleySettings
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.services.llm_service import LLMService
from pipecat.services.mcp_service import MCPClient


async def load_sarvam_mcp_tools(settings: CalleySettings, llm: LLMService) -> list:
    """Connect to Sarvam MCP (or a configured MCP_SERVER_URL) and register tools on ``llm``.

    Supports:
    1. Remote Streamable HTTP MCP when ``MCP_SERVER_URL`` is set (for example,
       ``https://mcp.sarvam.ai/voice-agents`` with ``MCP_AUTH_TOKEN``).
    2. Local stdio Sarvam MCP server (``sarvam-mcp``) when ``SARVAM_MCP_ENABLED=true``,
       passing ``SARVAM_API_KEY`` to the server process.

    Returns a list of ``FunctionSchema`` objects from the MCP server, or ``[]`` if
    MCP is disabled or unavailable.
    """
    mcp_client: MCPClient | None = None

    if settings.mcp_server_url:
        headers: dict[str, str] = {}
        if settings.mcp_auth_token:
            headers["Authorization"] = f"Bearer {settings.mcp_auth_token}"
        elif settings.sarvam_api_key:
            headers["api-subscription-key"] = settings.sarvam_api_key
        mcp_client = MCPClient(
            server_params=StreamableHttpParameters(
                url=settings.mcp_server_url,
                headers=headers or None,
            )
        )
    elif settings.sarvam_mcp_enabled:
        args = [a for a in settings.sarvam_mcp_args.split() if a]
        mcp_client = MCPClient(
            server_params=StdioServerParameters(
                command=settings.sarvam_mcp_command,
                args=args,
                env={"SARVAM_API_KEY": settings.sarvam_api_key},
            )
        )

    if mcp_client is None:
        return []

    try:
        tools_schema: ToolsSchema = await mcp_client.register_tools(llm)
        logger.info(f"Registered {len(tools_schema.standard_tools)} Sarvam MCP tools")
        return list(tools_schema.standard_tools)
    except Exception as exc:
        logger.warning(f"Failed to connect to Sarvam MCP server: {exc}")
        return []
