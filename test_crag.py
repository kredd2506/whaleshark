"""Test the full CRAG system with a single question."""
import os
os.chdir('d:/GSoC/whaleshark')

# Import nrp-llm as a module by loading it
import importlib.util
spec = importlib.util.spec_from_file_location("nrp_llm", "nrp-llm.py")
nrp_llm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nrp_llm)

from pprint import pprint

# Get references from loaded module
app = nrp_llm.app
load_retriever = nrp_llm.load_retriever

# Load retriever and set global
print("Loading retriever...")
nrp_llm.retriever = load_retriever()
print("OK Retriever loaded\n")

# Test question
question = "How do I get started with NRP.ai?"

print("=" * 60)
print(f"Testing CRAG with question: {question}")
print("=" * 60)
print()

# Run through CRAG graph
inputs = {"question": question}

for output in app.stream(inputs):
    for key, value in output.items():
        print(f"Node: {key}")

print("\n" + "=" * 60)
print("FINAL ANSWER:")
print("=" * 60)
pprint(value.get("generation", "No generation found"))
print()
