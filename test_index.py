"""Quick test to index just a few documents and verify the process works."""
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
import warnings
warnings.filterwarnings('ignore')

print("Testing indexing with 3 sample URLs...")

# Test with just 3 URLs
test_urls = [
    "https://nrp.ai/documentation/userdocs/start/getting-started/",
    "https://nrp.ai/documentation/userdocs/start/faq/",
    "https://nrp.ai/documentation/userdocs/tutorial/basic/",
]

# Load documents
print("\n1. Loading documents...")
all_docs = []
for i, url in enumerate(test_urls, 1):
    print(f"   [{i}/3] Loading {url}")
    try:
        loader = WebBaseLoader(url)
        docs = loader.load()
        all_docs.extend(docs)
        print(f"       OK - Loaded {len(docs)} document(s)")
    except Exception as e:
        print(f"       Error: {e}")

print(f"\n2. Splitting {len(all_docs)} documents into chunks...")
text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=250, chunk_overlap=0
)
doc_splits = text_splitter.split_documents(all_docs)
print(f"   OK - Created {len(doc_splits)} chunks")

print("\n3. Creating embeddings and vector store...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'}
)

vectorstore = Chroma.from_documents(
    documents=doc_splits,
    collection_name="rag-chroma",
    embedding=embeddings,
    persist_directory="./chroma_db"
)

print(f"   OK - Vector store created")

# Verify
count = vectorstore._collection.count()
print(f"\n4. Verification: {count} documents in ChromaDB")

# Test query
print("\n5. Testing retrieval...")
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
results = retriever.invoke("How do I get started with NRP?")
print(f"   Found {len(results)} results for test query")
if results:
    print(f"   Preview: {results[0].page_content[:150]}...")

print("\nSuccess! Indexing works correctly.")
