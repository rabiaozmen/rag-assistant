import os

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

# .env dosyasındaki değişkenleri yükle
load_dotenv()

# Pinecone bağlantısı
pc = Pinecone(
    api_key=os.environ["PINECONE_API_KEY"]
)

# Index adını al
index_name = os.environ["INDEX_NAME"]

# Index mevcut değilse oluştur
existing_indexes = pc.list_indexes().names()

if index_name not in existing_indexes:
    pc.create_index(
        name=index_name,
        dimension=768,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )
    print(f"Index '{index_name}' created!")
else:
    print(f"Index '{index_name}' already exists!")

# Index durumunu kontrol et
index_description = pc.describe_index(index_name)
print("Index ready:", index_description.status.ready)