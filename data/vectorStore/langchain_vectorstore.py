from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

embedding_model = HuggingFaceEmbeddings(
    model_name="intfloat/multilingual-e5-large"
)

documents = [
    "passage 1: What is agentic AI?",
    "passage 2: What is the capital of France?",
    "passage 3: What is the largest mammal?",
    "passage 4: What is the meaning of life?"
]

metadata = [
    {"source": "file1.txt"},
    {"source": "file2.txt"},
    {"source": "file3.txt"},
    {"source": "file4.txt"}
]

id_list = ["doc1", "doc2", "doc3", "doc4"]

vectorstore = Chroma(
    collection_name="my_collection",
    embedding_function=embedding_model,
    persist_drectory = "./chroma_db"
)

vectorstore.add_texts(
    texts=documents,
    metadatas=metadata,
    ids=id_list
)
query = "Paris is a beautiful city"

result = vectorstore.similarity_search_with_score(
    query=query,
    k=2
)
print(result)

