from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

embedding_model = HuggingFaceEmbeddings(
    model_name="intfloat/multilingual-e5-large"
    );

res = embedding_model.embed_query("What is agentic AI?")
print(f"length is{len(res)}")
print(res)

