from langchain_classic.output_parsers.pydantic import PydanticOutputParser
from pydantic import BaseModel,Field
from langchain_google_genai import GoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from typing import Optional
import os

model = GoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.6,
)

class Person(BaseModel):
    name:str = Field(description="Name of the person")
    age:int = Field(default = 16,description="age of the person")
    nickname:Optional[str] = Field(default = None,description="nickname of the person")

parser = PydanticOutputParser(pydantic_object=Person)

prompt = PromptTemplate(
    template="Give name,age and nickname of a fictional character from {universe} universe \n {format_instructions}",
    input_variables=['universe'],
    partial_variables={
        'format_instructions':parser.get_format_instructions()
    }
)

chain = prompt | model | parser

res = chain.invoke({'universe':'marvel'})

print(res)

