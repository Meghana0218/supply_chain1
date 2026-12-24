

import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from data_preprocessing import load_clean_data

EMBEDDING_MODEL = "all-MiniLM-L6-v2"


CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def load_documents(documents):

    current = documents[documents["Status"] == "Current"]

    result = []
    for _, row in current.iterrows():

        text = f"{row['Title']}. {row['Product_or_Supplier']}. {row['Document_Text']}"


        metadata = {
            "Document_ID": row["Document_ID"],
            "Title": row["Title"],
            "Document_Type": row["Document_Type"],
            "Product_or_Supplier": row["Product_or_Supplier"],
            "Effective_Date": str(row["Effective_Date"].date()),
        }
        result.append(Document(page_content=text, metadata=metadata))
    return result


def split_into_chunks(documents):
    """Split long documents. The documents we have now are short, so each stays whole."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    return splitter.split_documents(documents)


def build_index(documents):

    chunks = split_into_chunks(load_documents(documents))


    client = chromadb.EphemeralClient(Settings(anonymized_telemetry=False))
    index = client.get_or_create_collection(
        name="documents",
        embedding_function=SentenceTransformerEmbeddingFunction(EMBEDDING_MODEL),
        configuration={"hnsw": {"space": "cosine"}},  # compare meaning, not text length
    )
    index.upsert(
        ids=[f"chunk-{number}" for number in range(1, len(chunks) + 1)],
        documents=[chunk.page_content for chunk in chunks],
        metadatas=[chunk.metadata for chunk in chunks],
    )
    return index


if __name__ == "__main__":
    demand, deliveries, documents = load_clean_data()
    index = build_index(documents)
    print(f"Chunks in the index: {index.count()}, from {len(documents)} documents")

    question = "What do the latest S201 communications say about P101?"
    result = index.query(query_texts=[question], n_results=3)
    print(f"\nClosest documents to: {question}")
    for source in result["metadatas"][0]:
        print(f"  {source['Document_ID']}  {source['Effective_Date']}  {source['Title']}")
