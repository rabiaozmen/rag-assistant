
import os
from dotenv import load_dotenv
from pinecone import Pinecone

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_pinecone import PineconeVectorStore

from embedding import NomicEmbeddings

load_dotenv()

# 1. PDF'yi yükle
PDF_PATH = "data/Uygulamali-Aciklanabilir-Yapay-Zeka-6xdj73.pdf"

loader = PyPDFLoader(PDF_PATH)
documents = loader.load()

print(f"Toplam sayfa: {len(documents)}")

# 2. PDF'yi chunk'lara ayır
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(documents)

print(f"Toplam chunk: {len(chunks)}")

# 3. Embedding modelini hazırla
embeddings = NomicEmbeddings()

# 4. Pinecone bağlantısını kur
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

index_name = os.environ["INDEX_NAME"]
index = pc.Index(index_name)

vector_store = PineconeVectorStore(
    index=index,
    embedding=embeddings
)

# 5. Chunk'ları Pinecone'a yükle
batch_size = 50

for start in range(0, len(chunks), batch_size):
    batch = chunks[start:start + batch_size]

    ids = [
        f"explainable-ai-{i}"
        for i in range(start, start + len(batch))
    ]

    vector_store.add_documents(
        documents=batch,
        ids=ids
    )

    print(f"Kaydedildi: {min(start + batch_size, len(chunks))} / {len(chunks)}")

print("PDF başarıyla Pinecone'a kaydedildi!")
