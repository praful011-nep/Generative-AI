from langchain_community.retrievers import ArxivRetriever

# Create the retriever
retriever = ArxivRetriever(
    load_max_docs=2,
    load_all_available_meta=True
)

