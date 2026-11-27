from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
# from data_moving_pinecone import vectorstore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

TEXT_MODEL = "gpt-5.6-luna"
VISION_MODEL = "gpt-5.6-luna"
# ########################################################################################
import os
from dotenv import load_dotenv
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore

load_dotenv()   # reads PINECONE_API_KEY and OPENAI_API_KEY from .env

# Must match the names you used when uploading
PINECONE_INDEX_NAME = "southwire-multimodal-rag"
PINECONE_NAMESPACE  = "southwire_first_namespace"
EMBEDDING_MODEL     = "text-embedding-3-small"   # MUST be the same model used for upload

# 1. Connect to the existing Pinecone index
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(PINECONE_INDEX_NAME)
# print(index.describe_index_stats())     # quick check: shows vector counts per namespace

# 2. Embeddings (used to embed your questions)
embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

# 3. Vector store on top of the existing index (does NOT re-upload anything)
vectorstore = PineconeVectorStore(
    index=index,
    embedding=embeddings,
    namespace=PINECONE_NAMESPACE,
)

# 4. Retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})   # top 5 chunks

# 5. Test it
# docs = retriever.invoke("What is the voltage rating of the cable?")
# for d in docs:
#     print(d.metadata["source"], "| page", d.metadata["page"], "|", d.metadata["modality"])
#     print(d.page_content[:200], "\n")

# ########################################################################################

text_llm = ChatOpenAI(
    model=TEXT_MODEL,
    temperature=1,
)

# 13. Create the Pinecone retriever

# retriever = vectorstore.as_retriever(
#     search_kwargs = {"k": 5}
# )

# 15. Create the LangChain text RAG chain
rag_prompt = ChatPromptTemplate.from_template(
    """
You are a helpful assistant answering questions about the
Southwire cables and it's details mentioned in the context.

Use ONLY the retrieved context below.

If the answer is not available in the context, say:
"I could not find that information in the report."

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""
) # Mention page numbers when possible.

text_rag_chain = (
    rag_prompt
    | text_llm
    | StrOutputParser()
)

# print("Text RAG chain is ready.")

# 16. Format retrieved context
def format_context(retrieved_docs):
    parts = []

    for doc in retrieved_docs:   
        page = doc.metadata.get("page")
        modality = doc.metadata.get("modality")
        
        parts.append(
            f"[Page {page} | {modality.upper()}]\n"
            f"{doc.page_content}"
        )

    return "\n\n".join(parts)

def ask_rag(question, show_sources=True, show_images=False):

    # 1. Retrieve from Pinecone 
    retrieved_docs = retriever.invoke(question) 

    # 2. Create context
    context = format_context(retrieved_docs) 

    answer = text_rag_chain.invoke(
        {
            "context": context,
            "question": question,
        }
    )

    return {
        "question": question,
        "answer": answer,
        "contexts": [doc.page_content for doc in retrieved_docs]
    }
    
# result = ask_rag("Maximum parallel conductors in one SIMpull Barrel? and also give me the spec number.")

# print(f"Question: \n {result['question']}")
# print(f"Answer: \n {result['answer']}")


