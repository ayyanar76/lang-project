from rag_graph import graph

while True:

    ques = input("Ask :")
    result = graph.invoke(
        {
            "question":ques
        }
    )

    print("\nAnswer:")
    print(result["answer"])