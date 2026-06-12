from langchain_chroma import Chroma
from langchain_huggingface import ChatHuggingFace, HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from dotenv import load_dotenv
import os
load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0,
)

parser = JsonOutputParser()

prompt = PromptTemplate.from_template(
    "Give 5 facts about the topic:{topic} \n {format_instruction}",
    partial_variables={
        'format_instruction':parser.get_format_instructions()
    }
)

print(prompt)
chain = prompt | model | parser
res = chain.invoke({'topic':"sun"})

print(type(res))
print(res)



