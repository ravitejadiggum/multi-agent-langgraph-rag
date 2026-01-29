from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from app.state.schema import AgentState
from app.graph.router import router

from app.agents.finance_agent import finance_agent
from app.agents.health_agent import health_agent
from app.agents.tech_agent import tech_agent
from app.agents.motogp_agent import motogp_agent
from app.agents.sports_agent import sports_agent


def run_agent(state: AgentState):
    domain = state["domain"]
    query = state["query"]

    if domain == "finance":
        answer = finance_agent(query)
    elif domain == "health":
        answer = health_agent(query)
    elif domain == "tech":
        answer = tech_agent(query)
    elif domain == "motogp":
        answer = motogp_agent(query)
    elif domain == "sports":
        answer = sports_agent(query)
    else:
        answer = "Sorry, no suitable agent found."

    return {"response": answer}


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("router", router)
    graph.add_node("agent_executor", run_agent)

    graph.set_entry_point("router")

    graph.add_edge("router", "agent_executor")
    graph.add_edge("agent_executor", END)

    memory = MemorySaver()

    return graph.compile(checkpointer=memory)
