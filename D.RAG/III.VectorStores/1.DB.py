import warnings #ignore warnings for clear output
warnings.filterwarnings('ignore')

# Import Chroma vector store and Hugging Face embedding
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

#Import Document class
from langchain_core.documents import Document

# List of Document objects
docs = [
    Document(page_content="Python is widely used in Artificial Intelligence.", metadata={"source": "AI_book"}),
    Document(page_content="Pandas is used for data analysis in Python.", metadata={"source": "DataScience_book"}),
    Document(page_content="Neural networks are used in deep learning.", metadata={"source": "DL_book"}),
]

# Initialize an embedding model to convert text into numerical vectors
embedding_model = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
)
'''
    ----------------------------------- Vector Stores -----------------------------------

    - Vector Stores are specialized databases used to store and manage numerical vector representations (embeddings) of documents.
    
    - They convert text into numerical vectors using an embedding model and store them along with the original text and metadata.

    - They allow efficient similarity searches to find documents that are semantically relevant to a given query.

    - They are commonly used in RAG applications to retrieve relevant information and provide it to LLMs as context.

    - Vector Stores store embeddings along with document content and metadata, allowing relevant information to be retrieved during similarity searches.    
'''

# Create a Chroma vector store from the documents
'''
    - documents -> List of Document objects to be stored.
    - embedding -> Embedding model used to convert text into numerical vectors.
    - persist_directory -> Local directory where the vector database is stored for future use.
'''
vectorstore = Chroma.from_documents(
    documents = docs,
    embedding=embedding_model,
    persist_directory="chroma_db"
)
'''
    ----------------------------------- ChromaDB Directory -----------------------------------

    - chroma.sqlite3 -> Stores document information, metadata, and database details.
    - Binary files -> Store vector index data used for similarity searching.
    - ChromaDB manages the storage of embeddings and original document content internally.
'''
# Conduct a similarity search
# k=2 retrives 2 embeddings that are similar of given query
result = vectorstore.similarity_search("What is used for dat analysis?",k=2)
# NOTE: Re-running from_documents() may insert duplicate documents into an existing ChromaDB directory if new IDs are generated.

for r in result:
    print(r.page_content)
    print(r.metadata)

retirever = vectorstore.as_retriever()
docs = retirever.invoke("Explain deep learning")

for d in docs:
    print(d.page_content)
