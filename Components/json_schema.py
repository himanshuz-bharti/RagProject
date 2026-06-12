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

json_schema = {
    "title":"Stock Market",
    "type":"object",
    "properties":{
        "best_companies":{
            "type":"array",
            "items":{
                "type":"string"
            },
            "description":"best companies to invest in"
        },
        "worst_companies":{
            "type":"array",
            "items":{
                "type":"string"
            },
            "description":"worst companies to invest in"
        },
        "Assets":{
            "type":"array",
            "items":{
                "type":"string"
            },
            "description":"best assets to invest in"
        },
        "shouldbuycrypto":{
            "type":["string","null"],
            "description":"Should crypto be bought?"
        }
    },
    "required":["best_companies","worst_companies","Assets"]
}

prompt="""
The stock market has shown mixed performance over the past year, with technology and healthcare sectors leading gains while some traditional industries have struggled with slower growth and higher operating costs. Large-cap companies such as Apple, Microsoft, NVIDIA, Amazon, and Johnson & Johnson continue to attract investors due to their strong balance sheets, consistent earnings, and market leadership. Semiconductor companies have performed particularly well as demand for AI, cloud computing, and advanced electronics continues to increase.

On the other hand, several companies in the retail, commercial real estate, and traditional automotive sectors have faced challenges from changing consumer behavior, higher interest rates, and increased competition. Investors have become more selective, favoring businesses with sustainable profits rather than purely speculative growth stories.

For long-term investment, diversified assets such as index funds, blue-chip stocks, government bonds, and dividend-paying companies remain popular choices. Many analysts also view healthcare, cybersecurity, renewable energy, and infrastructure as sectors with strong growth potential over the next decade. Gold continues to serve as a hedge against economic uncertainty, while real estate remains attractive in regions experiencing strong population and economic growth.

Overall, market sentiment remains cautiously optimistic. Economic growth has moderated compared to previous years, but corporate earnings remain relatively strong. Investors are increasingly focused on quality businesses, diversification, and long-term fundamentals rather than short-term market fluctuations. A balanced portfolio spread across multiple sectors and asset classes is generally considered the most effective approach for managing risk while seeking steady returns.
"""

structured_model=model.with_structured_output(json_schema)
res = structured_model.invoke(prompt)

print(res)