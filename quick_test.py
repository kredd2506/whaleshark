"""Quick test of CRAG system - skips slow web search."""
import os
os.chdir('d:/GSoC/whaleshark')

from dotenv import load_dotenv
load_dotenv()

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from pydantic import BaseModel, Field
import warnings
warnings.filterwarnings('ignore')

print("Loading components...\n")

# LLM
llm = ChatOpenAI(
    model="deepseek-r1",
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url="https://ellm.nrp-nautilus.io/v1",
    temperature=0
)

# Load retriever
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'}
)
vectorstore = Chroma(
    collection_name="rag-chroma",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# Grader
class GradeDocuments(BaseModel):
    binary_score: str = Field(description="'yes' or 'no'")

structured_llm_grader = llm.with_structured_output(GradeDocuments)
grade_prompt = ChatPromptTemplate.from_messages([
    ("system", "You assess relevance of a retrieved document to a question. Give 'yes' or 'no'."),
    ("human", "Document: {document}\n\nQuestion: {question}")
])
retrieval_grader = grade_prompt | structured_llm_grader

# RAG Chain
rag_prompt = ChatPromptTemplate.from_messages([
    ("system", "You answer questions using the context. Be concise."),
    ("human", "Context: {context}\n\nQuestion: {question}")
])
rag_chain = rag_prompt | llm | StrOutputParser()

# Test CRAG flow
question = "How do I get started with NRP.ai?"
print(f"Question: {question}\n")
print("="*60)

# Step 1: Retrieve
print("\n1. RETRIEVE")
docs = retriever.invoke(question)
print(f"   Retrieved {len(docs)} documents")

# Step 2: Grade
print("\n2. GRADE DOCUMENTS")
relevant_docs = []
for i, doc in enumerate(docs, 1):
    grade = retrieval_grader.invoke({"question": question, "document": doc.page_content[:500]})
    print(f"   Doc {i}: {grade.binary_score}")
    if grade.binary_score == "yes":
        relevant_docs.append(doc)

print(f"\n   Result: {len(relevant_docs)}/{len(docs)} relevant")

# Step 3: Generate
if relevant_docs:
    print("\n3. GENERATE ANSWER")
    context = "\n\n".join([d.page_content for d in relevant_docs])
    answer = rag_chain.invoke({"context": context, "question": question})
    print(f"\n{answer}")
else:
    print("\n3. NO RELEVANT DOCS - Would trigger web search in full CRAG")

print("\n" + "="*60)
print("CRAG flow completed successfully!")
