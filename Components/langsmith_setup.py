from langchain_chroma import Chroma
from langchain_core.runnables import RunnablePassthrough,RunnableParallel
from langchain_huggingface import ChatHuggingFace, HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langsmith import traceable
from dotenv import load_dotenv
import os
import shutil

load_dotenv()

os.environ["LANGSMITH_TRACING"] = "true"

@traceable(name="basic_chain_demo") 
def basic_tracing():
    """Basic Langsmith tracing"""

    llm = HuggingFaceEndpoint(
        repo_id="Qwen/Qwen3-4B-Instruct-2507",
        huggingfacehub_api_token=os.getenv("HUGGINGFACE_API_KEY"),
        max_new_tokens= 512,
        temperature= 0.7,
        task="text-generation",
    )

    model = ChatHuggingFace(llm=llm)

    prompt = ChatPromptTemplate.from_template(
        "Explain {topic} in very detailed with examples."
    )

    parser = StrOutputParser()
    chain = prompt | model | parser

    print("Basic tracing demo with langgraph")

    res = chain.invoke({
        "topic":"Function Transformer in Machine Learning"
    })

    print(f"Result:{res}")

@traceable(name="summarize_chain_demo",tags=["production","summary"]) 
def summary_tracing():
    """Summary Langsmith tracing"""

    llm = HuggingFaceEndpoint(
        repo_id="Qwen/Qwen3-4B-Instruct-2507",
        huggingfacehub_api_token=os.getenv("HUGGINGFACE_API_KEY"),
        max_new_tokens= 512,
        temperature= 0.7,
        task="text-generation",
    )

    model = ChatHuggingFace(llm=llm)

    prompt = ChatPromptTemplate.from_template(
        "Summarize this {topic}"
    )

    parser = StrOutputParser()
    chain = prompt | model | parser

    print("Basic tracing demo with langgraph")

    res = chain.invoke({
        "topic":"Power Transformer in Machine Learning"
    })

    print(f"Result:{res}")

@traceable(name="chain_demo_with_metadata",tags={"metadata","filtering"}) 
def metadata_tracing(name:str):
    """Metadata filtering Langsmith tracing"""

    llm = HuggingFaceEndpoint(
        repo_id="Qwen/Qwen3-4B-Instruct-2507",
        huggingfacehub_api_token=os.getenv("HUGGINGFACE_API_KEY"),
        max_new_tokens= 512,
        temperature= 0.7,
        task="text-generation",
    )

    model = ChatHuggingFace(llm=llm)
    print("Basic tracing demo with langgraph")

    res = model.invoke(f"Hello from {name}")

    print(f"Result:{res}")

if __name__=="__main__":
    basic_tracing()
    summary_tracing()
    metadata_tracing("Gaurang")
