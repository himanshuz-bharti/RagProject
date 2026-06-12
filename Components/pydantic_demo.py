from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict,Annotated,Literal,Optional
from pydantic import BaseModel, Field
import os
load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0,
)

class Review(BaseModel):
    key_points:list[str]=Field(description='Write the key points discussed in the review')
    pros:list[str]=Field(description="Write all the pros discussed in the review")
    cons:list[str]=Field(description="Write all the cons discussed in the review")
    sentiments:Literal["positive", "negative", "neutral", "mixed"]=Field(description="Write the final sentiment of the review")
    

structured_model=model.with_structured_output(Review)

prompt = """
I've been using the OnePlus 13R (Snapdragon 8 Gen 3, 12GB RAM) for about a month, and it's been excellent so far. The 120Hz AMOLED display is bright and smooth, making everyday use feel premium. Performance is outstanding, with no lag even while gaming or multitasking heavily. Battery life is a major highlight—the 6000mAh battery easily lasts more than a day, and the 80W fast charging is incredibly convenient. The cameras perform well in daylight, though low-light photos could be better. Overall, it's a fantastic phone for the price and offers flagship-level performance without the flagship cost.
"""

res = structured_model.invoke(prompt)

print(res)