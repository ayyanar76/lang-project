from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import os

os.environ["GOOGLE_API_KEY"] = "AIzaSyACev5zsqUeFAP7-nNmnw_O0EOmoW5dhdo"

loader = PyPDFLoader("./data/smaple2.pdf")

docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = splitter.split_documents(docs)

embeddings = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
)
vector_db = FAISS.from_documents(chunks,embeddings)

vector_db.save_local("faiss_index")



vector_db = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)


def retrieve(state):

     docs = vector_db.similarity_search(
          state["question"],
          k=3
     ) 

     return{
          "documents":docs
     }



print(os.environ["GOOGLE_API_KEY"])
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.environ["GOOGLE_API_KEY"],
    temperature=0
)

def grade(state):
     docs = "\n".join(
          [doc.page_content[:500] for doc in state["documents"]]
     )
     prompt = f"""
    Question:
    {state['question']}

    Documents:
    {docs}

    Answer only:
    yes or no

    Are the documents relevant?
    """
     response = llm.invoke(prompt)

     return {
        "grade":
        response.content.lower().strip()
    }

def rewrite_query(state):

    prompt = f"""
    Rewrite the query
    to improve document retrieval.

    Query:
    {state['question']}
    """

    response = llm.invoke(prompt)

    return {
        "question":
        response.content
    }

def decide_next(state):

    if "yes" in state["grade"]:
        return "generate"

    return "rewrite_query"

def generate(state):

    docs = "\n\n".join(
        [doc.page_content for doc in state["documents"]]
    )

    prompt = f"""
     Context:
     {docs}

     Question:
     {state["question"]}
      Answer using only the context.
    """
    res = llm.invoke(prompt)
    return{
        "answer": res.content
    }

