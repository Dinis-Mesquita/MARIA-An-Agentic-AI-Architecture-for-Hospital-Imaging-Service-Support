from mcp.server.fastmcp import FastMCP

from mcp_auth import serve

mcp = FastMCP("pacs-mcp-server", host="0.0.0.0", port=8100)  # 1. create empty server

from tools import pacs_tool, weasis_tool
pacs_tool.register(mcp)
weasis_tool.register(mcp)

if __name__ == "__main__":
    serve(mcp)