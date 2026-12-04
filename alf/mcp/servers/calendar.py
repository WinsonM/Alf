"""MCP 服务器：本机「日历」里今天和接下来几天的日程。实际读取见 alf/agenda/apple.py。"""
from __future__ import annotations

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from alf.agenda import apple

server = MCPServer("alf-calendar")


@server.tool(annotations=ToolAnnotations(read_only_hint=True))
def calendar_events(days: int = 2) -> dict:
    """本机日历里从今天起几天内的日程：标题、起止时间、是否全天、所在日历、地点。"""
    return apple.read_events(max(1, min(days, 14)))


if __name__ == "__main__":
    server.run()
