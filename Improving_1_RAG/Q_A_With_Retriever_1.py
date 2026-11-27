# --- Silence noisy warnings/logs (must come BEFORE the langchain imports) ---
import warnings
import logging
warnings.filterwarnings("ignore", category=DeprecationWarning)

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_community.document_compressors import FlashrankRerank

# Hide "INFO:httpx:HTTP Request ..." lines (set AFTER imports, since a library turns INFO logging on)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("flashrank").setLevel(logging.WARNING)
# from data_moving_pinecone import vectorstore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker


TEXT_MODEL = "gpt-4.1-mini"
VISION_MODEL = "gpt-5.6-luna"

import os, re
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
# base_retriever = vectorstore.as_retriever(search_kwargs={"k": 20})   # Step 1: shortlist of 20 from Pinecone

# base_retriever = vectorstore.as_retriever(
#     search_type="mmr",
#     search_kwargs={"k": 20, "fetch_k": 50, "lambda_mult": 0.7},
# )



# retriever = ContextualCompressionRetriever(
#     base_compressor=FlashrankRerank(top_n=5),   # Step 2: re-score those 20, keep the best 5
#     base_retriever=base_retriever,
# )
retriever = vectorstore.as_retriever(search_kwargs={"k": 8})


text_llm = ChatOpenAI(
    model=TEXT_MODEL,
    temperature=0,
)



# 15. Create the LangChain text RAG chain
rag_prompt = ChatPromptTemplate.from_template(
    """
You are a technical assistant for Southwire cable products.

Answer the QUESTION using ONLY the CONTEXT below.

Rules:
- Start your answer by directly answering the question in the first sentence.
- Reuse the key terms from the question in your answer.
- Include exact values, units, and spec numbers as written in the context.
- Be concise: 1-4 sentences, or a short list if the question asks for several items.
- If the context contains partial information, answer with what is available.
- Only if the context has NOTHING relevant, reply exactly:
  "I could not find that information in the provided documents."
- Do not add information that is not in the context.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""
)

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
        source = doc.metadata.get("source")
        modality = doc.metadata.get("modality")
        
        parts.append(
            f"[ {source} | Page {page} | {modality.upper()}]\n"
            f"{doc.page_content}"
        )

    return "\n\n".join(parts)

def ask_rag(question, show_sources=True, show_images=False):

    # 1. Retrieve from Pinecone & also using filter with meta data
    # retrieved_docs = retriever.invoke(question) 
    # m = re.search(r"\bSPEC\s?\d{5}\b", question, re.IGNORECASE)
    VALID_SPECS = {"10000","10003","10004","10005","10006","10010","10012","10015",
               "10020","10025","10026","10028","10033","10036","10037","10040",
               "10041","10050","10051","10054"}

    spec_ids = [s for s in re.findall(r"(?<![\d.])(\d{5})(?!\.?\d)", question)
            if s in VALID_SPECS]
    
    spec_ids = list(dict.fromkeys(spec_ids))
    # print("specs_List----")
    # print(spec_ids)
    speck_chunks = []
    
    if spec_ids:
        # spec = m.group().upper().replace(" ", "")
        for id in spec_ids:
            filtered = vectorstore.as_retriever(search_kwargs={"k": 20, "filter": {"spec_id": id}})
        # filtered = vectorstore.as_retriever(search_kwargs={"k": 20, "filter": {"spec_id": spec}})
            # reranked = ContextualCompressionRetriever(
            #     base_compressor=FlashrankRerank(top_n=5),
            #     base_retriever=filtered,
            # )
        
            # docs = reranked.invoke(question)
            docs = filtered.invoke(question)
            speck_chunks.extend(docs) # appending all docs in to the speck_chunks b/c if user query have more than one spec numbers at that time i am looping the retriver so will get chunks per speck number i am appending it.
        # print("speck_chunks-------------")
        # print(speck_chunks)
        if not speck_chunks:                      # safety net: spec not found in metadata
            speck_chunks = retriever.invoke(question)
    else:
        speck_chunks = retriever.invoke(question)


    # 2. Create context
    context = format_context(speck_chunks) 

    answer = text_rag_chain.invoke(
        {
            "context": context,
            "question": question,
        }
    )

    return {
        "question": question,
        "answer": answer,
        "contexts": [item.page_content for item in speck_chunks]
    }
    
# result = ask_rag("could you please compare specs 10000 and 10010?")

# print(f"Question: \n {result['question']}")
# print(f"Answer: \n {result['answer']}")







