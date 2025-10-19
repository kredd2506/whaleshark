"""
Create vector index for NRP.ai documentation.
This script loads all documentation pages with anchor links and creates a Chroma vector store.
Processes pages in batches for better efficiency and tracking.
"""
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# NRP.ai LLM configuration
NRP_API_KEY = os.getenv("OPENAI_API_KEY", "ACNpk4Gjx2PG4AujGb8VDZFjAcqIfC94")
NRP_BASE_URL = "https://ellm.nrp-nautilus.io/v1"
EMBEDDING_MODEL = "embed-mistral"  # NRP.ai embedding model (maps to intfloat/e5-mistral-7b-instruct)

def extract_page_anchors(url):
    """Extract all anchor links from a single page."""
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 404:
            print(f"  ! 404 Not Found: {url}")
            return None  # Signal that page doesn't exist
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'html.parser')

        anchors = set()
        # Find all anchor links in the page
        for link in soup.find_all('a', href=True):
            href = link['href']
            if href.startswith('#'):
                # Add full URL with anchor
                anchors.add(f"{url}{href}")

        return list(anchors)
    except requests.exceptions.HTTPError as e:
        if '404' in str(e):
            print(f"  ! 404 Not Found: {url}")
            return None
        print(f"  Warning: HTTP error for {url}: {e}")
        return []
    except Exception as e:
        print(f"  Warning: Could not extract anchors from {url}: {e}")
        return []


def get_all_doc_urls_with_anchors():
    """Fetch all documentation URLs with their anchor links."""
    import json
    import os

    # Try to load from doc_urls.json if it exists
    if os.path.exists('doc_urls.json'):
        print("Loading URLs from doc_urls.json...")
        try:
            with open('doc_urls.json', 'r') as f:
                data = json.load(f)

            # Check if it's the new format (dict with 'pages' and 'all_urls')
            if isinstance(data, dict) and 'all_urls' in data:
                urls = data['all_urls']
                print(f"OK Loaded {len(urls)} URLs from doc_urls.json")
                print(f"  - Pages: {len(data.get('pages', []))}")
                print(f"  - Total URLs (pages + anchors): {len(urls)}")
                return urls
            # Old format (just a list)
            elif isinstance(data, list):
                print(f"OK Loaded {len(data)} URLs from doc_urls.json (legacy format)")
                return data
        except Exception as e:
            print(f"Warning: Error loading doc_urls.json: {e}")
            print("Falling back to curated list...")

    # Fallback to curated list if file doesn't exist
    print("Using curated list of NRP.ai documentation pages...")
    print("Warning: For complete documentation coverage, run extract_urls.py first!")

    fallback_urls = [
        # User Documentation - Start
        "https://nrp.ai/documentation/userdocs/start/getting-started/",
        "https://nrp.ai/documentation/userdocs/start/using-nautilus/",
        "https://nrp.ai/documentation/userdocs/start/hierarchy/",
        "https://nrp.ai/documentation/userdocs/start/policies/",
        "https://nrp.ai/documentation/userdocs/start/resources/",
        "https://nrp.ai/documentation/userdocs/start/glossary/",
        "https://nrp.ai/documentation/userdocs/start/faq/",
        "https://nrp.ai/documentation/userdocs/start/support/",

        # User Documentation - Tutorials
        "https://nrp.ai/documentation/userdocs/tutorial/introduction/",
        "https://nrp.ai/documentation/userdocs/tutorial/docker/",
        "https://nrp.ai/documentation/userdocs/tutorial/basic/",
        "https://nrp.ai/documentation/userdocs/tutorial/basic2/",
        "https://nrp.ai/documentation/userdocs/tutorial/scheduling/",
        "https://nrp.ai/documentation/userdocs/tutorial/jobs/",
        "https://nrp.ai/documentation/userdocs/tutorial/images/",
        "https://nrp.ai/documentation/userdocs/tutorial/storage/",
        "https://nrp.ai/documentation/userdocs/tutorial/debugging/",
        "https://nrp.ai/documentation/userdocs/tutorial/nrp-software/",

        # User Documentation - How-To Guides
        "https://nrp.ai/documentation/userdocs/howto/storage/",
        "https://nrp.ai/documentation/userdocs/howto/persistent-volumes/",
        "https://nrp.ai/documentation/userdocs/howto/jupyter/",
        "https://nrp.ai/documentation/userdocs/howto/monitoring/",
        "https://nrp.ai/documentation/userdocs/howto/gpu/",
        "https://nrp.ai/documentation/userdocs/howto/distributed/",

        # Admin Documentation
        "https://nrp.ai/documentation/admindocs/ai/managing_models/",
        "https://nrp.ai/documentation/admindocs/start/intro/",
        "https://nrp.ai/documentation/admindocs/start/architecture/",
    ]

    print(f"\nUsing {len(fallback_urls)} URLs from fallback list")
    return sorted(fallback_urls)


def create_index(batch_size=5):
    """Create vector store index from documentation URLs, processing in batches."""
    # Get all documentation URLs with anchors
    urls = get_all_doc_urls_with_anchors()
    print(f"\n{'='*60}")
    print(f"Found {len(urls)} URLs to index (pages + anchors)")
    print(f"{'='*60}\n")

    # Process in batches
    all_doc_splits = []
    # Increased chunk size and overlap to preserve code examples and context
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=500,  # Larger chunks to keep code examples intact
        chunk_overlap=50  # Overlap to preserve context across chunks
    )

    num_batches = (len(urls) + batch_size - 1) // batch_size
    print(f"Processing {len(urls)} URLs in {num_batches} batches of {batch_size}...\n")

    for batch_num in range(num_batches):
        start_idx = batch_num * batch_size
        end_idx = min(start_idx + batch_size, len(urls))
        batch_urls = urls[start_idx:end_idx]

        print(f"Batch {batch_num + 1}/{num_batches} ({len(batch_urls)} URLs)")
        print("-" * 60)

        # Load documents in current batch
        batch_docs = []
        for i, url in enumerate(batch_urls, 1):
            try:
                print(f"  [{start_idx + i}/{len(urls)}] Loading {url}")
                # Verify URL exists before loading
                check = requests.head(url, timeout=5, allow_redirects=True)
                if check.status_code == 404:
                    print(f"    ! 404 Not Found, skipping")
                    continue
                loader = WebBaseLoader(url)
                loaded_docs = loader.load()
                batch_docs.extend(loaded_docs)
                print(f"    OK Loaded {len(loaded_docs)} document(s)")
            except requests.exceptions.HTTPError as e:
                if '404' in str(e):
                    print(f"    ! 404 Not Found, skipping")
                else:
                    print(f"    X Error: {e}")
            except Exception as e:
                print(f"    X Error: {e}")

        # Split batch documents
        if batch_docs:
            batch_splits = text_splitter.split_documents(batch_docs)
            all_doc_splits.extend(batch_splits)
            print(f"  OK Batch {batch_num + 1}: {len(batch_docs)} docs -> {len(batch_splits)} chunks")
        else:
            print(f"  X Batch {batch_num + 1}: No documents loaded")

        print()

    print(f"{'='*60}")
    print(f"OK Total: {len(all_doc_splits)} chunks from {len(urls)} URLs")
    print(f"{'='*60}\n")

    # Create vector store
    if not all_doc_splits:
        print("ERROR: No documents to index!")
        return None, None

    print("Creating vector store with HuggingFace embeddings (using sentence-transformers)...")
    print("(This may take a while...)\n")

    # Use HuggingFace embeddings as fallback (works offline and is more reliable)
    # Using a lightweight model that works well for documentation
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )

    # Alternative: Use NRP.ai if needed
    # embeddings = OpenAIEmbeddings(
    #     openai_api_key=NRP_API_KEY,
    #     openai_api_base=NRP_BASE_URL,
    #     model=EMBEDDING_MODEL,
    #     chunk_size=100
    # )

    vectorstore = Chroma.from_documents(
        documents=all_doc_splits,
        collection_name="rag-chroma",
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    retriever = vectorstore.as_retriever()

    print(f"\n{'='*60}")
    print("OK Index created successfully!")
    print(f"OK Vector store: ./chroma_db")
    print(f"OK Collection: rag-chroma")
    print(f"OK Total chunks: {len(all_doc_splits)}")
    print(f"OK Retriever ready for queries")
    print(f"{'='*60}\n")

    return vectorstore, retriever


if __name__ == "__main__":
    vectorstore, retriever = create_index()
