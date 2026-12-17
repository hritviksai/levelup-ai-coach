import asyncio
import sys
import ollama
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client


def mcp_tools_to_ollama(menu_tools) -> list[dict]:
    """Translates MCP tool definitions into the format Ollama expects."""
    ollama_tools = []
    for tool in menu_tools:
        ollama_tools.append({
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.input_schema,
            },
        })
    return ollama_tools


async def run_agent():
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["mcp_server.py"],
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # 1. Grab the MCP Menu and translate it for llama3.2
            menu = await session.list_tools()
            tools = mcp_tools_to_ollama(menu.tools)

            # 2. Conversation memory starts with the system rulebook
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are LevelUp, an RPG fitness coach AI Agent.\n"
                        "You MUST follow these rules strictly:\n"
                        "1. Never guess stats, scores, or exercises from memory.\n"
                        "2. For RPG level/XP/streak, call get_rpg_stats.\n"
                        "3. If sleep or soreness is mentioned, call check_readiness.\n"
                        "4. If the user mentions pain, tightness, injury, or asks for workout/recovery advice, "
                        "you MUST call search_fitness_guides (with body_part='legs', 'shoulder', 'back', or 'general') "
                        "and base your advice ONLY on the returned guide.\n"
                        "5. You can call multiple tools before answering."
                    ),
                }
            ]

            print("LevelUp Agent ready! (Type 'quit' to exit)\n")

            while True:
                user_input = input("You > ")
                if user_input.strip().lower() == "quit":
                    break

                messages.append({"role": "user", "content": user_input})

                # 3. The Agent Loop (think -> call tool -> observe -> repeat)
                for step in range(5):
                    response = ollama.chat(
                        model="llama3.2",
                        messages=messages,
                        tools=tools,
                        options={"temperature": 0.2, "num_ctx": 2048},
                    )

                    ai_msg = response.message
                    messages.append(ai_msg)

                    # Did llama3.2 request any tools?
                    if ai_msg.tool_calls:
                        for call in ai_msg.tool_calls:
                            tool_name = call.function.name
                            tool_args = call.function.arguments
                            print(f"  [Agent calling tool: {tool_name}({tool_args})]")

                            # Run the tool on mcp_server.py
                            result = await session.call_tool(tool_name, arguments=tool_args)
                            tool_output = result.content[0].text

                            # Hand the result back to llama3.2 as role="tool"
                            messages.append({"role": "tool", "content": tool_output})
                    else:
                        # No tool calls -> final answer is ready!
                        print(f"\nCoach > {ai_msg.content}\n")
                        break


if __name__ == "__main__":
    asyncio.run(run_agent())