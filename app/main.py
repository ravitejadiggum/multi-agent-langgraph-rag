from app.graph.orchestrator import build_graph

graph = build_graph()

print("\nMulti-Agent LangGraph RAG Started with Memory!\n")

thread_id = "user-session-1"

while True:
    query = input("User: ")

    if query.lower() in ["exit", "quit"]:
        break

    result = graph.invoke(
        {"query": query},
        config={"configurable": {"thread_id": thread_id}}
    )

    print("\nAssistant:", result["response"])
    print("-" * 60)
