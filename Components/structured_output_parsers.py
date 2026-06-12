from langchain_google_genai import GoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_classic.output_parsers.structured import StructuredOutputParser, ResponseSchema
import os

load_dotenv()
model = GoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0,
)

schema = [
    ResponseSchema(name='fact1',description='Fact 1 about the topic'),
    ResponseSchema(name='fact2',description='Fact 2 about the topic'),
    ResponseSchema(name='fact3',description='Fact 3 about the topic'),
    ResponseSchema(name='fact4',description='Fact 4 about the topic'),
    ResponseSchema(name='fact5',description='Fact 5 about the topic'),
]

parser = StructuredOutputParser.from_response_schemas(schema)

prompt = PromptTemplate.from_template(
    "Give 5 facts about the topic:{topic} \n {format_instruction}",
    partial_variables={
        'format_instruction':parser.get_format_instructions()
    }
)

chain = prompt | model | parser

result = chain.invoke({'topic':'Lion'})

print(result)
