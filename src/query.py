
import os
from dotenv import load_dotenv
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore

from embedding import NomicEmbeddings

load_dotenv()

# 1. Embedding modelini hazırla
embeddings = NomicEmbeddings()

# 2. Pinecone bağlantısını kur
pc = Pinecone(
    api_key=os.environ["PINECONE_API_KEY"]
)

index_name = os.environ["INDEX_NAME"]
index = pc.Index(index_name)

# 3. Vector Store bağlantısını oluştur
vector_store = PineconeVectorStore(
    index=index,
    embedding=embeddings
)

# 4. Kullanıcıdan soru al
question = input("PDF hakkında sorunuzu yazın: ")

# 5. Pinecone'da benzer metin parçalarını ara
results = vector_store.similarity_search(
    question,
    k=4
)

# 6. Bulunan parçaları göster
for i, doc in enumerate(results, start=1):
    print(f"\n--- Sonuç {i} ---")
    print(doc.page_content)
    print("Sayfa:", doc.metadata.get("page"))
