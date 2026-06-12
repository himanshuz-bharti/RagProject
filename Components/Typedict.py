from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from typing import TypedDict,Annotated,Literal,Optional
import os
load_dotenv()

class Review(TypedDict):
    """Short Review of the smartphone"""
    summary:str
    pros:Annotated[list[str],"Write down all the positive review points"]
    cons:Annotated[Optional[list[str]],"Write down all the negative review points"]
    sentiment:Annotated[Literal["good","bad","okok"],"Return sentiment of the review"]

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen3-4B-Instruct-2507",
    huggingfacehub_api_token=os.getenv("HUGGINGFACE_API_KEY"),
    max_new_tokens= 512,
    temperature= 0.7,
    task="text-generation",
)

model = ChatHuggingFace(llm=llm)

structured_model=model.with_structured_output(Review,method="json_mode")

review = "THe phone is shitty woth garbage processor and bad battery. Camera quality is also subpar"

prompt = ChatPromptTemplate.from_template(
    """
Extract the review information.

Return JSON with exactly these keys:
- summary
- pros
- cons
- sentiment

Do not add any other keys.

Review:
{review}
"""
)

chain = prompt | structured_model
res = chain.invoke(review)
print(res)

