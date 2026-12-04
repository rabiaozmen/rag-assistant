
import streamlit as st

from src.rag import answer_question


st.set_page_config(
    page_title="PDF RAG Assistant",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 PDF RAG Assistant")

st.write(
    "PDF belgeleriniz hakkında sorularınızı sorabilirsiniz."
)

question = st.text_input(
    "Sorunuzu yazın:"
)

if st.button("Gönder"):

    if question:

        with st.spinner("PDF inceleniyor ve cevap hazırlanıyor..."):

            result = answer_question(question)

        st.subheader("Cevap")

        st.write(result["answer"])

        if result["sources"]:

            with st.expander("Kullanılan kaynaklar"):
                for page in result["sources"]:
                    st.write(f"PDF Sayfası: {page}")

        with st.expander("İşlem süreleri"):
            st.write(
                f"Retrieval: {result['retrieval_time']:.2f} saniye"
            )
            st.write(
                f"Reranking: {result['reranking_time']:.2f} saniye"
            )
            st.write(
                f"Generation: {result['generation_time']:.2f} saniye"
            )

    else:
        st.warning("Lütfen bir soru girin.")
