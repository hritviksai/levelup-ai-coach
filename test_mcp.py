import asyncio
import sys
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client


async def main():
    # 1. Describe HOW to launch our Kitchen (mcp_server.py)
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["mcp_server.py"],
    )

    # 2. Launch mcp_server.py and open (read, write) stdio pipes
    async with stdio_client(server_params) as (read, write):
        # 3. Create an MCP conversation session over those two pipes
        async with ClientSession(read, write) as session:
            # 4. Required handshake before asking for tools
            await session.initialize()

            # 5. Ask the Kitchen: "Show me your Menu!"
            menu = await session.list_tools()
            print("=== MCP SERVER MENU ===")
            for tool in menu.tools:
                print(f"- {tool.name}: {tool.description}")

            # 6. Place 2 real orders (calls tools inside the separate mcp_server.py process!)
            stats_res = await session.call_tool("get_rpg_stats", arguments={})
            print("\nStats Tool Output:", stats_res.content[0].text)

            readiness_res = await session.call_tool(
                "check_readiness",
                arguments={"sleep_hours": 5.0, "soreness": 7},
            )
            print("Readiness Tool Output:", readiness_res.content[0].text)


if __name__ == "__main__":
    asyncio.run(main())