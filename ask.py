"""
Simple interactive Q&A interface for NRP.ai documentation.
Bypasses structured output to work with NRP.ai LLMs.
"""
import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# Load environment variables
load_dotenv()

# Configure LLM
# Using deepseek-r1 for best reasoning and function calling support
llm = ChatOpenAI(
    model="deepseek-r1",
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url="https://ellm.nrp-nautilus.io/v1",
    temperature=0
)

# Load retriever
print("Loading NRP.ai documentation index...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'}
)

vectorstore = Chroma(
    collection_name="rag-chroma",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
print("Ready!\n")

# RAG prompt - updated to request structured output with code examples and warnings
rag_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant answering questions about NRP.ai and Kubernetes documentation.

Use the following context to answer the question. Structure your response in this exact format:

**Answer:**
[Your concise answer here]

**Code Example:** (if applicable)
[Include any code snippets, YAML configurations, or commands from the documentation]

**Warnings/Notes:** (if applicable)
[Any important warnings, prerequisites, or gotchas mentioned in the docs]

**Source Quote:**
[A relevant quote from the documentation that supports your answer]

**Reference Link:**
[The source URL from the context metadata]

IMPORTANT: If the documentation contains code examples, YAML snippets, kubectl commands, or configuration examples, include them in the Code Example section. Always highlight any warnings or important notes.

Context:
{context}"""),
    ("human", "{question}")
])

# RAG chain
rag_chain = rag_prompt | llm | StrOutputParser()


def format_docs_with_metadata(docs):
    """Format documents with metadata for context."""
    formatted = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get('source', 'Unknown')
        content = doc.page_content
        formatted.append(f"[Document {i} - Source: {source}]\n{content}")
    return "\n\n".join(formatted)


def ask(question: str):
    """Ask a question and get a structured answer with sources."""
    print(f"\nQuestion: {question}")
    print("=" * 80)

    # Retrieve documents
    docs = retriever.invoke(question)
    print(f"Retrieved {len(docs)} documents\n")

    # Generate structured answer
    answer = rag_chain.invoke({
        "context": format_docs_with_metadata(docs),
        "question": question
    })

    print(answer)

    # Show all source links
    print("\n" + "-" * 80)
    print("All Retrieved Sources:")
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get('source', 'Unknown')
        print(f"  [{i}] {source}")
    print()

    return answer


if __name__ == "__main__":
    print("=" * 60)
    print("NRP.ai Documentation Q&A")
    print("=" * 60)
    print("Type your question or 'quit' to exit\n")

    while True:
        question = input("Your question: ").strip()

        if question.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break

        if not question:
            continue

        try:
            ask(question)
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}\n")
