import os
import tempfile
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader,TextLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

def text_loader(file_path):
    loader = TextLoader(file_path)

    document = loader.load()

    for doc in document:
        print(doc)
        print(doc.page_content)

def pdf_loader(file_path):
    loader = PyPDFLoader(file_path)

    document = loader.load()
    print(f"size of document: {len(document)}")
    # for doc in document:
    #     print(doc)
    #     print(doc.page_content)
    print(document[0].page_content)

pdf_loader("./data/pdf/AstroProjectOutlier.pdf")
