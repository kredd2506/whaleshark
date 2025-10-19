import os
from typing import List
from typing_extensions import TypedDict
from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

# Load environment variables
load_dotenv()

# Configure ChatOpenAI to use ellm.nrp endpoint
# Using deepseek-r1 for full function calling support (needed for structured output)
llm = ChatOpenAI(
    model="deepseek-r1",
    api_key=os.getenv("OPENAI_API_KEY", "dummy-key"),
    base_url="https://ellm.nrp-nautilus.io/v1",
    temperature=0
)

# Data model
class GradeDocuments(BaseModel):
    """Binary score for relevance check on retrieved documents."""

    binary_score: str = Field(
        description="Documents are relevant to the question, 'yes' or 'no'"
    )

# Create structured LLM grader
structured_llm_grader = llm.with_structured_output(GradeDocuments)

# Prompt
system = """You are a grader assessing relevance of a retrieved document to a user question. \n
    If the document contains keyword(s) or semantic meaning related to the question, grade it as relevant. \n
    Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."""

grade_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "Retrieved document: \n\n {document} \n\n User question: {question}"),
    ]
)

retrieval_grader = grade_prompt | structured_llm_grader

### Generate (RAG Chain)

from langchain_core.output_parsers import StrOutputParser

# Prompt for RAG generation
rag_system = """You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise."""

rag_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", rag_system),
        ("human", "Question: {question} \n\nContext: {context}"),
    ]
)

# Post-processing function
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# RAG Chain
rag_chain = rag_prompt | llm | StrOutputParser()

### Question Re-writer

# Prompt for question rewriting optimized for NRP.ai documentation search
rewrite_system = """You are a question re-writer that converts an input question to a better version that is optimized \n
     for searching NRP.ai documentation. Look at the input and try to reason about the underlying semantic intent / meaning. \n
     Focus on technical terms, API names, and specific NRP.ai concepts that would help retrieve relevant documentation."""

re_write_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", rewrite_system),
        (
            "human",
            "Here is the initial question: \n\n {question} \n Formulate an improved question.",
        ),
    ]
)

question_rewriter = re_write_prompt | llm | StrOutputParser()

### Web Search Tool (restricted to nrp.ai and kubernetes.io)

# Web search tool with domain restrictions
# Note: Requires TAVILY_API_KEY environment variable
try:
    from langchain_community.tools.tavily_search import TavilySearchResults
    web_search_tool = TavilySearchResults(
        k=3,
        search_depth="advanced",
        include_domains=["nrp.ai", "kubernetes.io"],
        include_answer=True,
        include_raw_content=True
    )
    print("Web search tool initialized with Tavily")
except Exception as e:
    print(f"Warning: Web search tool not available: {e}")
    print("Set TAVILY_API_KEY in .env to enable web search")
    web_search_tool = None

### Create Graph (CRAG - Corrective RAG)

from langchain.schema import Document

# Global retriever (will be initialized later)
retriever = None

# Define Graph State
class GraphState(TypedDict):
    """
    Represents the state of our graph.

    Attributes:
        question: question
        generation: LLM generation
        web_search: whether to add search
        documents: list of documents
    """

    question: str
    generation: str
    web_search: str
    documents: List[str]


### Node Functions

def retrieve(state):
    """
    Retrieve documents

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): New key added to state, documents, that contains retrieved documents
    """
    print("---RETRIEVE---")
    question = state["question"]

    # Retrieval
    documents = retriever.invoke(question)
    return {"documents": documents, "question": question}


def generate(state):
    """
    Generate answer

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): New key added to state, generation, that contains LLM generation
    """
    print("---GENERATE---")
    question = state["question"]
    documents = state["documents"]

    # RAG generation
    generation = rag_chain.invoke({"context": documents, "question": question})
    return {"documents": documents, "question": question, "generation": generation}


def grade_documents(state):
    """
    Determines whether the retrieved documents are relevant to the question.

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): Updates documents key with only filtered relevant documents
    """

    print("---CHECK DOCUMENT RELEVANCE TO QUESTION---")
    question = state["question"]
    documents = state["documents"]

    # Score each doc
    filtered_docs = []
    web_search = "No"
    for d in documents:
        score = retrieval_grader.invoke(
            {"question": question, "document": d.page_content}
        )
        grade = score.binary_score
        if grade == "yes":
            print("---GRADE: DOCUMENT RELEVANT---")
            filtered_docs.append(d)
        else:
            print("---GRADE: DOCUMENT NOT RELEVANT---")
            web_search = "Yes"
            continue
    return {"documents": filtered_docs, "question": question, "web_search": web_search}


def transform_query(state):
    """
    Transform the query to produce a better question.

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): Updates question key with a re-phrased question
    """

    print("---TRANSFORM QUERY---")
    question = state["question"]
    documents = state["documents"]

    # Re-write question
    better_question = question_rewriter.invoke({"question": question})
    return {"documents": documents, "question": better_question}


def web_search(state):
    """
    Web search based on the re-phrased question.

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): Updates documents key with appended web results
    """

    print("---WEB SEARCH---")
    question = state["question"]
    documents = state["documents"]

    # Web search (if tool is available)
    if web_search_tool is not None:
        try:
            docs = web_search_tool.invoke({"query": question})
            # Handle different response formats from Tavily
            if isinstance(docs, list):
                web_results = "\n".join([d.get("content", str(d)) for d in docs])
            else:
                web_results = str(docs)
            web_results = Document(page_content=web_results)
            documents.append(web_results)
        except Exception as e:
            print(f"Warning: Web search failed: {e}")
    else:
        print("Warning: Web search tool not available, skipping web search")

    return {"documents": documents, "question": question}


### Edge Functions

def decide_to_generate(state):
    """
    Determines whether to generate an answer, or re-generate a question.

    Args:
        state (dict): The current graph state

    Returns:
        str: Binary decision for next node to call
    """

    print("---ASSESS GRADED DOCUMENTS---")
    state["question"]
    web_search = state["web_search"]
    state["documents"]

    if web_search == "Yes":
        # All documents have been filtered check_relevance
        # We will re-generate a new query
        print(
            "---DECISION: ALL DOCUMENTS ARE NOT RELEVANT TO QUESTION, TRANSFORM QUERY---"
        )
        return "transform_query"
    else:
        # We have relevant documents, so generate answer
        print("---DECISION: GENERATE---")
        return "generate"


### Compile Graph

from langgraph.graph import END, StateGraph, START

workflow = StateGraph(GraphState)

# Define the nodes
workflow.add_node("retrieve", retrieve)  # retrieve
workflow.add_node("grade_documents", grade_documents)  # grade documents
workflow.add_node("generate", generate)  # generative
workflow.add_node("transform_query", transform_query)  # transform_query
workflow.add_node("web_search_node", web_search)  # web search

# Build graph
workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "grade_documents")
workflow.add_conditional_edges(
    "grade_documents",
    decide_to_generate,
    {
        "transform_query": "transform_query",
        "generate": "generate",
    },
)
workflow.add_edge("transform_query", "web_search_node")
workflow.add_edge("web_search_node", "generate")
workflow.add_edge("generate", END)

# Compile
app = workflow.compile()


### Usage / Testing

def load_retriever():
    """Load the retriever from existing ChromaDB index."""
    from langchain_community.vectorstores import Chroma
    from langchain_community.embeddings import HuggingFaceEmbeddings

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )

    vectorstore = Chroma(
        collection_name="rag-chroma",
        embedding_function=embeddings,
        persist_directory="./chroma_db"
    )

    return vectorstore.as_retriever()


def run_query(question: str):
    """Run a query through the CRAG graph."""
    from pprint import pprint

    # Run
    inputs = {"question": question}
    for output in app.stream(inputs):
        for key, value in output.items():
            # Node
            pprint(f"Node '{key}':")
        pprint("\n---\n")

    # Final generation
    pprint(value["generation"])
    return value["generation"]


if __name__ == "__main__":
    # Load retriever into global scope
    print("Loading retriever from ChromaDB...")
    retriever = load_retriever()  # This sets the global retriever variable
    print("Retriever loaded\n")

    # Test queries for NRP.ai documentation
    test_questions = [
        "How do I get started with NRP.ai?",
        "What GPU resources are available on Nautilus?",
        "How do I create a persistent volume?",
    ]

    print("="*60)
    print("Testing CRAG system with NRP.ai documentation")
    print("="*60)

    for question in test_questions:
        print(f"\n{'='*60}")
        print(f"Question: {question}")
        print(f"{'='*60}\n")
        answer = run_query(question)
        print(f"\n{'='*60}\n")