import shutil

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
import os

embedding_model = HuggingFaceEmbeddings(
    model_name="intfloat/multilingual-e5-large"
)

docs = [
    Document(
        page_content="passage: Paris is the capital of France.",
        metadata={"source": "geo.txt", "page": 1, "category": "geography"}
    ),
    Document(
        page_content="passage: Lyon is a city in France.",
        metadata={"source": "geo.txt", "page": 2, "category": "geography"}
    ),
    Document(
        page_content="passage: The largest mammal is the blue whale.",
        metadata={"source": "animals.txt", "page": 1, "category": "animals"}
    ),
    Document(
        page_content="passage: Cheetahs can run very fast.",
        metadata={"source": "animals.txt", "page": 2, "category": "animals"}
    ),
    Document(
        page_content="passage: Virat Kohli is a famous Indian cricketer.",
        metadata={"source": "sports.txt", "page": 1, "category": "sports"}
    ),
    Document(
        page_content="passage: Cristiano Ronaldo is the biggest footballer.",
        metadata={"source": "sports.txt", "page": 1, "category": "sports"}
    ),
]


if os.path.exists("./chroma_db"):
    shutil.rmtree("./chroma_db")
    
vectorstore = Chroma.from_documents(
    documents=docs,
    collection_name="new_collection",
    embedding=embedding_model,
    persist_directory="./chroma_db"
)

query = "query:Who is the faster animal on the planet?"

res = vectorstore.similarity_search_with_score(
    query=query,
    k=2,
    # filter={"category": "animals"}
)



print(res)

