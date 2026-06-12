from langchain_chroma import Chroma
from langchain_core.runnables import RunnablePassthrough,RunnableParallel
from langchain_huggingface import ChatHuggingFace, HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
import os
import shutil

load_dotenv()

embedding_model = HuggingFaceEmbeddings(
    model_name="intfloat/multilingual-e5-large"
)

def create_kb(pdf_path):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=200)
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    chunks = splitter.split_documents(docs)
    if(os.path.exists("./pipelinechroma_db")):
        shutil.rmtree("./pipelinechroma_db")
    
    vectorstore = Chroma.from_documents(
        documents=chunks,
        collection_name="kb_collection",
        embedding=embedding_model,
        persist_directory="./pipelinechroma_db"
    )
    return vectorstore

def basic_rag_pipeline(pdf_path, query):
    vectorstore = create_kb(pdf_path)
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})

    llm = HuggingFaceEndpoint(
        repo_id="Qwen/Qwen3-4B-Instruct-2507",
        huggingfacehub_api_token=os.getenv("HUGGINGFACE_API_KEY"),
        max_new_tokens= 512,
        temperature= 0.7,
        task="text-generation",
    )
    model = ChatHuggingFace(llm=llm)

    prompt = ChatPromptTemplate.from_template(
        """\
Answer the following question based on the following context. If you don't know the answer, say you don't know.

Question: {query}

Context:
{context}
"""
    )

    parser = StrOutputParser()

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"query":RunnablePassthrough(),"context":retriever | format_docs} | prompt | model | parser
    )
    debug_chain = RunnableParallel({
        "docs":retriever|format_docs,
        "answer":rag_chain
    })
    res = debug_chain.invoke(query)
    print(res)

def main():
    pdf_path = "./data/pdf/agentic-visual-paper.pdf"
    basic_rag_pipeline(pdf_path,"How many multi-view spatial reasoning examples across diverse spatial-relation categories are present in MMSI-Bench?")


if __name__ == "__main__":
    main()
