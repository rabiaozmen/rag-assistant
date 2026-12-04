from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings


class NomicEmbeddings(Embeddings):

    def __init__(self):
        self.model = OllamaEmbeddings(
            model="nomic-embed-text-v2-moe"
        )

    def embed_documents(self, texts):
        prefixed_texts = [
            f"search_document: {text}" for text in texts
        ]
        return self.model.embed_documents(prefixed_texts)

    def embed_query(self, text):
        prefixed_text = f"search_query: {text}"
        return self.model.embed_query(prefixed_text)