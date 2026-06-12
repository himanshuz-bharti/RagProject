from langchain_chroma import Chroma
from langchain_huggingface import ChatHuggingFace, HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
import os
from dotenv import load_dotenv

load_dotenv()

embedding_model = HuggingFaceEmbeddings(
    model_name="Qwen/Qwen3-Embedding-0.6B"
)

document='''

#Company Policy

## Employee Benefits

All full-time staff members are eligible for comprehensive medical coverage after completing their probation period. The healthcare plan includes outpatient consultations, hospitalization expenses, prescription medications, and preventive wellness checkups.

Employees may also enroll their spouses and dependent children in the insurance program. Dental and vision care are available as optional add-ons.

The organization contributes to a retirement savings scheme and matches employee contributions up to a specified percentage.

## Remote Work Policy

Team members may perform their duties from home up to three days per week, subject to manager approval. Personnel working outside the office must maintain reliable internet connectivity and remain available during core collaboration hours.

Video conferencing tools should be used for virtual meetings whenever practical.

## Information Security Guidelines

Workers must never disclose confidential customer records or proprietary business information to unauthorized individuals.

Multi-factor authentication is mandatory for accessing internal platforms. Employees should avoid reusing passwords across multiple services and must immediately report suspected account compromise.

Sensitive files should be encrypted before transmission.

## Travel Reimbursement

Staff traveling for business purposes can claim expenses related to transportation, lodging, meals, and local transit.

Receipts are required for all reimbursement requests exceeding $25. Claims should be submitted within thirty days of returning from the trip.

Airfare should be booked using approved corporate travel providers whenever possible.

## Artificial Intelligence Research

Modern machine learning systems often rely on neural networks trained using vast quantities of data.

Large language models can generate human-like text, answer questions, summarize documents, and assist with software development tasks.

Researchers continue to investigate methods for improving reasoning, factual accuracy, and computational efficiency.

## Climate and Environment

Global temperatures have risen significantly over the past century due to increasing concentrations of greenhouse gases.

Carbon dioxide emissions from industrial activity, transportation, and energy production contribute to atmospheric warming.

Renewable energy technologies such as solar panels and wind turbines help reduce dependence on fossil fuels.

## Customer Support Procedures

When a client reports a problem, support representatives should first gather diagnostic information before attempting a resolution.

Common troubleshooting steps include restarting the device, checking network connectivity, verifying account permissions, and reviewing system logs.

Escalations should include detailed notes describing previous investigative actions.

## Database Infrastructure

The analytics platform stores information in a distributed data warehouse optimized for large-scale reporting workloads.

Queries involving billions of records are accelerated through partitioning strategies, indexing techniques, and parallel execution.

Data engineers are responsible for maintaining ETL pipelines and ensuring data quality.

## Fitness and Health

Regular cardiovascular exercise improves heart health and endurance.

Activities such as jogging, swimming, cycling, and brisk walking can help reduce the risk of chronic disease.

Strength training supports muscle development and bone density.

## Electric Vehicles

Battery-powered automobiles have become increasingly popular due to advances in energy storage technology.

Charging infrastructure continues to expand, making long-distance travel more practical.

Many governments provide incentives for purchasing zero-emission transportation.
'''


recursive_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=['\n\n','\n','.','']
)

recursive_chunks = recursive_splitter.split_text(document)

semantic_splitter = SemanticChunker(
    embedding_model,
    breakpoint_threshold_type='percentile',
    breakpoint_threshold_amount=90
)

semantic_chunks = semantic_splitter.split_text(document)

# print(f"semantic chunk size:{len(semantic_chunks)}")
# for i,chunk in enumerate(semantic_chunks):
#     print(f"Chunk:{i+1}-{chunk}\n")

recursive_vector_store = Chroma.from_texts(
    texts = recursive_chunks,
    embedding = embedding_model,
    collection_name="recursive_chunks"
)

semantic_vector_store = Chroma.from_texts(
    texts = semantic_chunks,
    embedding = embedding_model,
    collection_name="semantic_chunks"
)


test_queries = [
    "Can spouses and children be included in insurance coverage?",
    "What internet requirements exist for people working from home?",
    "How should customer problems be diagnosed?",
    "What activities improve cardiovascular endurance?"
]

def test_retrieval(query,vectorstore,name):
    res = vectorstore.similarity_search(query,k=1)
    print(f"{name}-{query}\n")
    return res[0].page_content

print(f"\n{'='*40}")
print("Retrieval tests\n")

for query in test_queries:
    recrusive_retrieval=test_retrieval(query,recursive_vector_store,'RECURSIVE')
    semantic_retrieval=test_retrieval(query,semantic_vector_store,'SEMANTIC')
    
    print(f"\n{'='*40}")
    print(f"Recursive retrieval-{recrusive_retrieval}\n")
    print(f"\n{'='*40}")
    print(f"Semantic retrieval-{semantic_retrieval}\n")


