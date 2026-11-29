import warnings 
warnings.filterwarnings('ignore')
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()
# Create a prompt template
template = ChatPromptTemplate.from_messages([
    ('system','Your are a AI that summarizes text.'),
    ('human','{data}')
])

# Initialize model using API key
model = ChatGroq(
    model="openai/gpt-oss-120b", 
    api_key=os.getenv("GROQ_API_KEY"), 
    timeout = 40
)