from langgraph.graph import StateGraph

from app.state.schema import AgentState
from app.graph.router import router

from app.agents.finance_agent import finance_agent
from app.agents.health_agent import health_agent
from app.agents.tech_agent import tech_agent
from app.agents.motogp_agent import motogp_agent
from app.agents.sports_agent import sports_agent


def build_graph():

    graph = StateGraph(AgentState)

    # Router Node
    graph.add_node("router", router)

    # Agent Executor Node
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

    graph.add_node("agent_executor", run_agent)

    # Flow
    graph.set_entry_point("router")
    graph.add_edge("router", "agent_executor")

    return graph.compile()
