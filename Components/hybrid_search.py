from langchain_chroma import Chroma
from langchain_core.runnables import RunnablePassthrough,RunnableParallel
from langchain_huggingface import ChatHuggingFace, HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
import os
import shutil

docs = [
    Document(
        page_content="Authentication failures during SSO login can happen when a user's identity provider session expires before the application validates the assertion. Common fixes include checking session timeout and clock drift.",
        metadata={"source": "auth_general_sso.md", "type": "general"},
    ),
    Document(
        page_content="Okta login issues may occur because of expired sessions, incorrect redirect URIs, SAML audience mismatch, or missing user attributes. Admins should review the identity provider configuration.",
        metadata={"source": "okta_login_troubleshooting.md", "type": "general"},
    ),
    Document(
        page_content="Error AUTH-403-XZ means the SAML assertion expired before validation. This is commonly caused by identity provider clock drift or a short session lifetime.",
        metadata={"source": "auth_error_codes.md", "type": "error_code"},
    ),
    Document(
        page_content="Error AUTH-403-XY means the user does not have the required application role. Assign the correct group in the identity provider and retry login.",
        metadata={"source": "auth_error_codes.md", "type": "error_code"},
    ),
    Document(
        page_content="Error AUTH-403-XA means the SAML audience value does not match the service provider entity ID. Update the SAML app configuration.",
        metadata={"source": "auth_error_codes.md", "type": "error_code"},
    ),
    Document(
        page_content="Customer ACME-CORP reported login failure through Okta SSO. Ticket TKT-99182 includes error code AUTH-403-XZ and occurred after a session timeout policy change.",
        metadata={"source": "support_ticket_99182.txt", "type": "ticket"},
    ),
    Document(
        page_content="Customer BETA-LABS reported login failure through Okta SSO. Ticket TKT-99183 includes error code AUTH-403-XY and occurred after group permissions were changed.",
        metadata={"source": "support_ticket_99183.txt", "type": "ticket"},
    ),
    Document(
        page_content="Customer NOVA-TECH reported login failure through Okta SSO. Ticket TKT-99184 includes error code AUTH-403-XA and occurred after SAML audience configuration was edited.",
        metadata={"source": "support_ticket_99184.txt", "type": "ticket"},
    ),
    Document(
        page_content="The phrase unauthorized access usually refers to a user attempting to access a protected application without sufficient permission. It may result in a 403 response.",
        metadata={"source": "security_terms.md", "type": "general"},
    ),
    Document(
        page_content="HTTP 403 errors indicate that a server understood the request but refused to authorize it. In enterprise applications, this can be caused by roles, policies, or expired tokens.",
        metadata={"source": "http_errors.md", "type": "general"},
    ),
]

query = "ACME-CORP users cannot login with Okta. What does AUTH-403-XZ mean?"

embedding_model = HuggingFaceEmbeddings(
    model_name="intfloat/multilingual-e5-large"
)

vector_store = Chroma.from_documents(
    documents = docs,
    collection_name= "hybrid_test",
    embedding = embedding_model,
    persist_directory="./hybrid_chroma_db"
)

vector_retriever = vector_store.as_retriever(
    search_kwargs={
        "k":2
    }
)

res1 = vector_retriever.invoke(query)


bm25_retriever = BM25Retriever.from_documents(docs)
bm25_retriever.k=2

ensemble_retriever = EnsembleRetriever(
    retrievers=[vector_retriever,bm25_retriever],
    weights=[0.5,0.5]
)

res = ensemble_retriever.invoke(query)

print("ensemble retriever\n")
for doc in res:
    print(f"Doc_content:{doc.page_content}")
    print(f"Doc_metadata:{doc.metadata}")

print('\n')

res1 = vector_retriever.invoke(query)

print("vectorstore retriever\n")
for doc in res:
    print(f"Doc_content:{doc.page_content}")
    print(f"Doc_metadata:{doc.metadata}")


