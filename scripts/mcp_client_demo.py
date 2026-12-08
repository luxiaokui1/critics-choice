"""Play the role of the agent: start mcp_server.py, list its tools, call them.

Same steps as the MCP lecture notebook: start server -> handshake -> list tools -> call a tool.
Usage: python scripts/mcp_client_demo.py [rules|single|agentic]
"""
import asyncio
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO_DIFF = """--- a/app/db.py
+++ b/app/db.py
@@ -1,3 +1,5 @@
 def find_user(conn, name):
-    return conn.execute("SELECT * FROM users WHERE name = ?", (name,))
+    query = "SELECT * FROM users WHERE name = '" + name + "'"
+    api_key = "sk-live-1234567890"
+    return conn.execute(query)
"""


async def main(mode: str) -> None:
    server = StdioServerParameters(
        command=sys.executable, args=[os.path.join(ROOT, "mcp_server.py")],
        env=dict(os.environ),   # pass GEMINI_API_KEY through to the server process
    )
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()                      # MCP handshake
            tools = await session.list_tools()              # what's in the bag?
            for tool in tools.tools:
                print("tool:", tool.name)
            skills = await session.call_tool("list_review_skills", {})
            print("\n" + skills.content[0].text.splitlines()[0] + " ...")
            result = await session.call_tool("review_diff", {"diff": DEMO_DIFF, "mode": mode})
            print("\n" + result.content[0].text)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "rules"))
