
import os
import time

from dotenv import load_dotenv
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore
from langchain_ollama import ChatOllama
from sentence_transformers import CrossEncoder

from .embedding import NomicEmbeddings


load_dotenv()

# 1. Modelleri ve bağlantıları hazırla
embeddings = NomicEmbeddings()

reranker = CrossEncoder(
    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
)

pc = Pinecone(
    api_key=os.environ["PINECONE_API_KEY"]
)

index_name = os.environ["INDEX_NAME"]
index = pc.Index(index_name)

vector_store = PineconeVectorStore(
    index=index,
    embedding=embeddings
)

llm = ChatOllama(
    model="qwen3:1.7b",
    temperature=0,
    reasoning=False,
    num_predict=500,
    num_ctx=4096,
    keep_alive="10m"
)

RERANK_THRESHOLD = 0.0


# 2. Ana RAG fonksiyonu
def answer_question(question):

    # Retrieval
    start = time.time()

    scored_results = vector_store.similarity_search_with_score(
        question,
        k=10
    )

    retrieval_time = time.time() - start

    candidates = [
        doc for doc, score in scored_results
    ]

    # Reranking
    pairs = [
        [question, doc.page_content]
        for doc in candidates
    ]

    start = time.time()

    rerank_scores = reranker.predict(pairs)

    reranking_time = time.time() - start

    reranked_results = sorted(
        zip(candidates, rerank_scores),
        key=lambda item: float(item[1]),
        reverse=True
    )

    # Relevance Control
    accepted_results = [
        (doc, score)
        for doc, score in reranked_results
        if float(score) >= RERANK_THRESHOLD
    ]

    if not accepted_results:
        return {
            "answer": (
                "Bu PDF içerisinde sorunuzla ilgili "
                "yeterli bilgi bulunamadı."
            ),
            "sources": [],
            "retrieval_time": retrieval_time,
            "reranking_time": reranking_time,
            "generation_time": 0
        }

    # En iyi 3 belgeyi seç
    results = [
        doc
        for doc, score in accepted_results[:3]
    ]

    # Context oluştur
    context = "\n\n".join(
        [
            f"Kaynak sayfa: "
            f"{doc.metadata.get('page_label', doc.metadata.get('page'))}\n"
            f"{doc.page_content}"
            for doc in results
        ]
    )

    # Prompt oluştur
    prompt = f"""
Sen, açıklanabilir yapay zekâ konusunda yardımcı olan
bir PDF asistanısın.

Aşağıdaki PDF parçalarını kullanarak kullanıcının
sorusunu cevapla.

Kurallar:
- Yalnızca verilen PDF kaynaklarına dayan.
- Kaynaklarda bulunmayan bilgileri cevap olarak verme.
- Kaynaklar soruyu doğrudan cevaplamıyorsa bunu açıkça belirt.
- Kendi genel bilgini kaynak bilgisi gibi sunma.
- Aynı bilgiyi birden fazla kez açıklama.
- Tekrar eden bilgileri birleştir.
- Tutarlı, açık ve gereksiz uzunlukta olmayan bir cevap ver.
- Cevabın sonunda kaynak sayfalarını belirt.

CONTEXT:
{context}

KULLANICI SORUSU:
{question}
"""

    # Generation
    start = time.time()

    response = llm.invoke(prompt)

    generation_time = time.time() - start

    # Kaynak sayfaları
    sources = []

    for doc in results:
        page = doc.metadata.get(
            "page_label",
            doc.metadata.get("page")
        )

        sources.append(page)

    # Sonuçları döndür
    return {
        "answer": response.content,
        "sources": sources,
        "retrieval_time": retrieval_time,
        "reranking_time": reranking_time,
        "generation_time": generation_time
    }
