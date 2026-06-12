import os
import numpy as np
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

embedding_model = HuggingFaceEmbeddings(
    model_name="intfloat/multilingual-e5-large"
)

docs = [
    "Python is a good programming language",
    "AI and Machine learning are the newest emerging technologies",
    "I have a fear of venomous snakes like Cobra and Python",
    "Amazon RainForest have the most numbe rof wild species"
]

def similarity_search(query):
    embed_doc_vec = embedding_model.embed_documents(docs)
    embed_query_vec = embedding_model.embed_query(query)

    def cosine_similarity(vec1,vec2):
        return np.dot(vec1,vec2)/len(vec1)*len(vec2)
    
    similarities = [cosine_similarity(doc_vec,embed_query_vec) for doc_vec in embed_doc_vec]

    ranked_docs = sorted(zip(docs,similarities),key =lambda x:x[1],reverse=True)

    for doc,similarity_score in ranked_docs:
        print(f"Dcouemnt: {doc}")
        print(f"Similartiy Score:{similarity_score}")

similarity_search("C++ and Java are famous coding languages")
    
