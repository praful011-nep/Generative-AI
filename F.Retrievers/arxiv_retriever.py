from langchain_community.retrievers import ArxivRetriever

# Create the retriever
retriever = ArxivRetriever(
    load_max_docs=2,
    load_all_available_meta=True
)

# Query arXiv
docs = retriever.invoke("large language models")

# Print retrieved research papers
for doc in docs:
    print(f"Title: {doc.metadata.get('Title', 'N/A')}")
    print(f"Authors: {doc.metadata.get('Authors', 'N/A')}")
    print(f"URL: {doc.metadata.get('Entry ID', 'N/A')}")
    print(f"Abstract: {doc.page_content}")
    print("\n")