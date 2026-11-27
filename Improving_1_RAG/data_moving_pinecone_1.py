import os
import io
import time
import base64
import hashlib
from pathlib import Path
from getpass import getpass
from dotenv import load_dotenv
load_dotenv()

import pymupdf
import pandas as pd

from PIL import Image
from IPython.display import display
from itertools import groupby


from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from openai import OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

from pinecone import Pinecone, ServerlessSpec

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_pinecone import PineconeVectorStore

from datasets import Dataset

from pathlib import Path


TEXT_MODEL = "gpt-5.6-luna"
VISION_MODEL = "gpt-5.6-luna"
EMBEDDING_MODEL = "text-embedding-3-small"

PINECONE_INDEX_NAME = "southwire-multimodal-rag"
PINECONE_NAMESPACE = "southwire_first_namespace"
IMAGE_DIR = Path("Extracted_PDF_Image_Source")
extracted_xrefs = set()
all_pdf_chunks = []

# Conntecting GPT
openAI_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

text_llm = ChatOpenAI(
    model=TEXT_MODEL,
    temperature=1,
)


# 5. Helper: convert image to base64
def image_to_data_uri(image_path):
    image_path = Path(image_path)

    with Image.open(image_path) as img:
        img = img.convert("RGB") # Converts the image to plain RGB colour. PDF images can be in other colour formats: RGBA, CMYK
        img.thumbnail((1600, 1600)) # compressing the image b/c vision models charge based by Image Size

        buffer = io.BytesIO() # BytesIO is a file that exists only in memory.
        img.save(buffer, format="JPEG", quality=85) # The image is saved there as a JPEG instead of to disk. quality=85 compresses the image a lot while keeping text and numbers in charts readable.

    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8") # buffer.getvalue() gets the raw JPEG bytes. and NOTE  turns those bytes into safe text characters (A–Z a–z 0–9 + /). JSON can't hold raw binary data, so this step is needed. NOTE .decode("utf-8") turns the result from bytes into a normal Python str.
    return f"data:image/jpeg;base64,{encoded}"



# 6. Helper: summarize images, charts, and diagrams
def summarize_visual(image_path, page_number, pdf_name):
    image_data = image_to_data_uri(image_path)

    prompt = f"""
This visual was extracted from page {page_number} of the {pdf_name}.

Describe the useful business information visible in the visual.

If it is a chart or graph:
- mention important values
- mention highest/lowest values
- mention the main trend

If it is a diagram:
- identify important components
- explain the flow or relationships

If it is a normal business image:
- describe the useful factual information

Keep the description concise and factual.
"""

    response = openAI_client.chat.completions.create(
        model=VISION_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": image_data},
                    },
                ],
            }
        ],
        temperature=1,
        max_completion_tokens=500,
    )

    return response.choices[0].message.content.strip()

# Unique Image Unique hash ID
def image_id(image_bytes):
    return "img-" + hashlib.md5(image_bytes).hexdigest()

# 7. Extract text, tables, and visuals from the PDF
def table_to_dataframe(page, table):
    rows = []
    for row in table.rows:
        rows.append([
            " ".join(page.get_textbox(pymupdf.Rect(cell)).split()) if cell else ""
            for cell in row.cells
        ])
    return pd.DataFrame(rows[1:], columns=rows[0])

def extract_multimodal_documents(pdf_path):
    # pdf = fitz.open(str(pdf_path)) # Soon it will deprecated
    pdf_name = pdf_path.stem
    pdf = pymupdf.open(str(pdf_path))

    documents = []
    
    for page_index in range(len(pdf)):
        page = pdf[page_index]
        page_number = page_index + 1

        print(f"Processing page {page_number}...")
        spec_id = pdf_path.stem.split("_")[1]          # e.g. "SPEC10025"
        doc_title = pdf[0].get_text("text").strip().split("\n")[0]   # first line of page 1, usually the product name

        def with_header(content, kind):
            return f"Document: {spec_id} - {doc_title} | Page {page_number} | {kind}\n\n{content}"


        # -------------------------------------------------
        # 1. TEXT
        # -------------------------------------------------
        # text = page.get_text("text").strip()
        # splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)

        # if text:
        #     for chunk in splitter.split_text(text):
        #         documents.append(
        #             Document(
        #                 page_content=with_header(chunk, "Text"),
        #                 metadata={
        #                     "page": page_number,
        #                     "modality": "text",
        #                     "source": pdf_path.name,
        #                 },
        #             )
        #         )

        # # -------------------------------------------------
        # # 2. TABLES
        # # -------------------------------------------------
        # try:
        #     tables = page.find_tables().tables
            
        
        #     for table_number, table in enumerate(tables, start=1):
        #         # df = table.to_pandas()
        #         df = table_to_dataframe(page, table)               
        #         if not df.empty:
        #             table_text = df.to_markdown(index=False)

        #             documents.append(
        #                 Document(
        #                     page_content=with_header(table_text, "Table"),
        #                     metadata={
        #                         "page": page_number,
        #                         "modality": "table",
        #                         "table_number": table_number,
        #                         "source": pdf_path.name,
        #                     },
        #                 )
        #             )

        # except Exception as error:
        #     print("Table extraction warning:", error)
        ##########################################################################################
        
        # -------------------------------------------------
        # 1. FIND TABLES FIRST (we need their positions)
        # -------------------------------------------------
        try:
            tables = page.find_tables().tables
        except Exception as error:
            print("Table extraction warning:", error)
            tables = []

        table_rects = [pymupdf.Rect(t.bbox) for t in tables]

        
        # -------------------------------------------------
        # 2. TEXT (without the words that sit inside tables)
        # -------------------------------------------------
        words = page.get_text("words")   # (x0, y0, x1, y1, word, block_no, line_no, word_no)
        kept_words = [
            w for w in words
            if not any(pymupdf.Rect(w[:4]).intersects(r) for r in table_rects)
        ]
        lines = [
            " ".join(w[4] for w in grp)
            for _, grp in groupby(kept_words, key=lambda w: (w[5], w[6]))
        ]
        text = "\n".join(lines).strip()
        
        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)

        if text:
            for chunk in splitter.split_text(text):
                documents.append(
                    Document(
                        page_content=with_header(chunk, "Text"),
                        metadata={
                            "page": page_number,
                            "modality": "text",
                            "source": pdf_path.name,
                            "spec_id": spec_id[-5:]
                        },
                    )
                )

        # -------------------------------------------------
        # 3. TABLES (stored once, as clean markdown)
        # -------------------------------------------------
        for table_number, table in enumerate(tables, start=1):
            try:
                df = table_to_dataframe(page, table)
                # if not df.empty:
                    # table_text = df.to_markdown(index=False)
                    # documents.append(
                        # Document(
                            # page_content=with_header(table_text, "Table"),
                            # metadata={
                                # "page": page_number,
                                # "modality": "table",
                                # "table_number": table_number,
                                # "source": pdf_path.name,
                                # "spec_id": spec_id[-5:]
                            # },
                        # )
                    # )
                if not df.empty:
                    ROWS_PER_CHUNK = 15
                    for start in range(0, len(df), ROWS_PER_CHUNK):
                        part = df.iloc[start:start + ROWS_PER_CHUNK]
                        table_text = part.to_markdown(index=False)   # column header repeats in every chunk
                        documents.append(
                            Document(
                                page_content=with_header(table_text, "Table"),
                                metadata={
                                    "page": page_number,
                                    "modality": "table",
                                    "table_number": table_number,
                                    "rows": f"{start + 1}-{start + len(part)}",
                                    "source": pdf_path.name,
                                    "spec_id": spec_id[-5:]
                                },
                            )
                        )

            except Exception as error:
                print("Table conversion warning:", error)

        # -------------------------------------------------
        # 4. IMAGES / CHARTS / DIAGRAMS
        # -------------------------------------------------
        for image_number, image_info in enumerate(page.get_images(full=True), start=1,):
            xref = image_info[0] # xref is The image's internal ID number in the PDF    
            
            # Do not process an identical embedded image twice.
            image_data = pdf.extract_image(xref)
            image_bytes = image_data["image"]
            image_extension = image_data["ext"]
            
            unique_image_ID = image_id(image_bytes)
            
            if unique_image_ID in extracted_xrefs:
                continue

            extracted_xrefs.add(unique_image_ID)
            image_name_prefix = pdf_name.split("_")[1]
            image_path = (
                IMAGE_DIR
                / f"{image_name_prefix}_page_{page_number}_image_{image_number}.{image_extension}"
            )

            image_path.write_bytes(image_bytes)

            try:
                summary = summarize_visual(
                    image_path=image_path,
                    page_number=page_number,
                    pdf_name= pdf_name
                )

                documents.append(
                    Document(
                        page_content=with_header(summary, "Image"),
                        metadata={
                            "page": page_number,
                            "modality": "visual",
                            "image_path": str(image_path),
                            "source": pdf_path.name,
                            "spec_id": spec_id[-5:]
                        },
                    )
                )

            except Exception as error:
                print(
                    f"Vision warning on page {page_number}:",
                    error,
                )
                

    pdf.close()
    return documents 
    


# Fetching the Folder and each and Every pdf file
BASE_DIR = Path(__file__).resolve().parent.parent

pdf_folders = sorted({p.parent for p in BASE_DIR.rglob("*.pdf")})[0]
for pdf_path in pdf_folders.glob("*.pdf"):
    # print(pdf_path)        # full path to the PDF
    # print(pdf_path.name)   # just the file name, e.g. "manual.pdf"
    
    documents = extract_multimodal_documents(pdf_path) 
    print(f"{pdf_path.name} total chunks {len(documents)}-----")
    # print(documents)
    # for inner in documents:
        # print('below is the documents inner element')
        # print(inner)
        # all_pdf_chunks.extend(inner)
    all_pdf_chunks.extend(documents)
    

 
print(f"total chunks {len(all_pdf_chunks)}-----")
# print(all_pdf_chunks)

# 8. Inspect extracted content 

rows = []

# print("printing all_pdf_chunks-----") 
# print(all_pdf_chunks) 

for doc in all_pdf_chunks:
    
    
    rows.append(
        {
            "page": doc.metadata["page"],
            "modality": doc.metadata["modality"],
            "preview": doc.page_content[:140].replace("\n", " "),
        }
    )

summary_df = pd.DataFrame(rows)

# display(summary_df)

print("Documents by modality:")
display(summary_df["modality"].value_counts())

# Output:-
        # total chunks 156-----
        # Documents by modality:
        # modality
        # table     67
        # text      63
        # visual    26
        # Name: count, dtype: int64



# 9. Create  embeddings
embeddings = OpenAIEmbeddings(
    model=EMBEDDING_MODEL
)

# Detect the exact vector dimension automatically.
EMBEDDING_DIMENSION = len(embeddings.embed_query("dimension check"))



# 10. Create the Pinecone serverless index
pc = Pinecone(
    api_key=os.environ["PINECONE_API_KEY"]
)

if not pc.has_index(PINECONE_INDEX_NAME):
    print("Creating Pinecone index...")

    pc.create_index(
        name=PINECONE_INDEX_NAME,
        dimension=EMBEDDING_DIMENSION,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1",
        ),
    )

#     # Wait until Pinecone reports that the index is ready.
    while not pc.describe_index(PINECONE_INDEX_NAME).status["ready"]:
        print("Waiting for Pinecone index...")
        time.sleep(2)

    print("Pinecone index created.")
else:
    print("Pinecone index already exists.")

index = pc.Index(PINECONE_INDEX_NAME)

print("Connected to:", PINECONE_INDEX_NAME)

# 1. Clean the demo namespace
try:
    index.delete(
        delete_all=True,
        namespace=PINECONE_NAMESPACE,
    )

    print("Cleared namespace:", PINECONE_NAMESPACE)

except Exception as error:
    print(
        "Namespace was probably empty. Continuing...",
        error,
    )


# 2. Store LangChain documents in Pinecone
vectorstore = PineconeVectorStore(
    index_name=PINECONE_INDEX_NAME,
    embedding=embeddings,
    namespace=PINECONE_NAMESPACE,
)

vectorstore.add_documents(all_pdf_chunks)

# print("Documents uploaded to Pinecone.")



# Documents by modality:
# modality
# text      131
# table      98
# visual     26