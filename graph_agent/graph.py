"""The email agent as a LangGraph graph (Step 5).

Your Step 3 loop (agent/loop.py), drawn as a graph:

             ┌─────────┐
    START ──►│  agent  │──── no tool calls ───► END
             └────┬────┘
                  │ has tool calls        (tools_condition)
                  ▼
             ┌─────────┐
             │  tools  │                  (ToolNode runs them)
             └────┬────┘
                  └──────► back to agent

    Step 3 (by hand)                         Step 5 (LangGraph)
    messages list                        ->  MessagesState  {"messages": [...]}
    reply = chat_with_tools(...)         ->  the "agent" node
    if not reply.tool_calls: return      ->  tools_condition (conditional edge)
    for call in reply.tool_calls: ...    ->  ToolNode (the "tools" node)
    for step in range(MAX_STEPS)         ->  recursion_limit in the config
    messages kept in main.py             ->  checkpointer (memory per thread_id)
"""

from langchain_core.messages import SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from graph_agent.prompts import SYSTEM_PROMPT
from graph_agent.tools import TOOLS
from llm.chat_model import get_chat_model


def build_graph(tools: list = TOOLS):
    """Build and compile the agent graph. Returns an app you can .invoke() / .stream().

    tools: the tools the agent may use. Default: the local @tool functions.
           Step 6b passes MCP tools (loaded from the MCP server) plus the local
           draft tools, without changing anything else in the graph.
    """

    # The model, told which tools exist (replaces sending TOOLS on every call).
    llm = get_chat_model().bind_tools(tools)

    def agent_node(state: MessagesState) -> dict:
        """Node 1: ask the model what to do next."""

        messages = [SystemMessage(SYSTEM_PROMPT)] + state["messages"]
        reply = llm.invoke(messages)
        return {"messages": [reply]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=InMemorySaver())
