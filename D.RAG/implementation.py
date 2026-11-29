'''
            IMPLEMENTATION OF CONCEPTS USED
'''
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
import warnings 
warnings.filterwarnings('ignore')
from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import WebBaseLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

load_dotenv()

# Document Object
datatxt = TextLoader(
    r"C:\Users\prafu\Music\Generative-AI\D.RAG\Document_Loaders\RAG noted GROQ.txt",
    encoding='utf-8'
)

datapddf = PyPDFLoader(r"C:\Users\prafu\Music\Generative-AI\D.RAG\Document_Loaders\Chapter9IntroductiontoMLRegression1_985a1194-056b-43c1-af86-bfa0dca9969a_268917_.pdf")

url = 'https://www.gsmarena.com/google_pixel_11_pro_5g-14801.php'
dataurl = WebBaseLoader(url)

data= PyPDFLoader(r"C:\Users\prafu\Music\Generative-AI\D.RAG\Document_Loaders\deeplearning.pdf")

# Loaded Object content
docstxt = datatxt.load()
docspdf = datapddf.load()
docsurl = dataurl.load()
docs = data.load()

# NOTE: For deeplearning.pdf the entire pdf is not accepted by model due
#       to token limit (Chunking is done)
# Then embeddings are created of the chunks and stored in a database i.e. VectorDB 
# When a user gives query, the embedding of the query is checked with the Embedding of the vector database and the similar embedding sent to LLM
splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 200
)

chunks = splitter.split_documents(docs)

embedding_model = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
) 

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="chroma_db"
)

# Create a prompt template
template = ChatPromptTemplate.from_messages([
    ('system','Your are a AI that summarizes text.'),
    ('human','{data}')
])

# Insert document content in prompt
prompttxt = template.format_messages(data = docstxt[0].page_content)
promptpdf = template.format_messages(data = docspdf[0].page_content)
prompturl = template.format_messages(data = docsurl[0].page_content)
prompt = template.format_messages(data= docs)

# Initialize model using API key
model = ChatGroq(
    model="openai/gpt-oss-120b", 
    api_key=os.getenv("GROQ_API_KEY"), 
    timeout = 40
)

result = model.invoke(prompt)
print(result.content)
