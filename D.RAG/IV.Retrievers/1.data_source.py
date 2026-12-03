from langchain_community.retrievers import ArxivRetriever

'''
    ----------------------------------- Data Source Retriever -----------------------------------

    - Retrieves relevant information from external data sources based on a user query rather than personal vector database.
    - Connects to APIs of sources such as research databases, websites, and search engines .
    - Returns the retrieved information as Document objects.
    - Commonly used in RAG to fetch external information for LLMs.
'''

'''
    ----------------------------------- ArxivRetriever -----------------------------------

    - Retrieves research papers from arXiv, an online repository of scientific papers.
    - Searches papers related to the given query and returns their abstracts and metadata.
'''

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