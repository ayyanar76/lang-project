from langgraph.graph import START,END,StateGraph
from ingest import retrieve,generate,decide_next,grade,rewrite_query
from state import state


builder = StateGraph(state)

builder.add_node("retrieve",retrieve)
builder.add_node("generate",generate)
builder.add_node("decide_next",decide_next)
builder.add_node("grade",grade)
builder.add_node("rewrite_query",rewrite_query)

builder.add_edge(START,"retrieve")
builder.add_edge("retrieve","grade")

builder.add_conditional_edges(
    "grade",
    decide_next
)

builder.add_edge( "rewrite_query","retrieve")
builder.add_edge("generate",END)

graph = builder.compile()

