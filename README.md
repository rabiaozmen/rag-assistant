# PDF RAG Assistant

A Retrieval-Augmented Generation (RAG) application that allows users to ask questions about PDF documents and receive context-aware answers using Large Language Models.

## Overview

This project implements a PDF-based RAG pipeline that retrieves relevant document chunks, reranks them using a Cross-Encoder model, filters irrelevant results, and generates answers using a locally running LLM.

The application provides an interactive web interface built with Streamlit.

## Features

- **Document Retrieval:** Retrieves relevant text chunks from Pinecone Vector Database.
- **Semantic Search:** Uses Nomic Embeddings to represent text as vectors.
- **Reranking:** Uses Cross-Encoder to improve the relevance of retrieved documents.
- **Relevance Filtering:** Filters retrieved documents using a configurable reranking threshold.
- **LLM Generation:** Generates answers using Qwen3 through Ollama.
- **Source Tracking:** Displays the PDF pages used to generate answers.
- **Web Interface:** Provides an interactive interface using Streamlit.

## Architecture

The application follows this pipeline:

1. User submits a question through Streamlit.
2. The question is converted into an embedding.
3. Pinecone retrieves the top 10 relevant document chunks.
4. Cross-Encoder reranks the retrieved chunks.
5. A relevance threshold filters out irrelevant documents.
6. The top 3 relevant chunks are selected.
7. The selected chunks are combined into a context.
8. Qwen3 generates an answer based on the retrieved context.
9. The answer and source pages are displayed in Streamlit.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| LangChain | RAG components and integrations |
| Pinecone | Vector database |
| Nomic Embeddings | Text embedding |
| Sentence Transformers | Cross-Encoder reranking |
| Ollama | Local LLM execution |
| Qwen3 | Answer generation |
| Streamlit | Web interface |
| uv | Python package and project management |

## Project Structure

```text
rag-assistant/
│
├── src/
│   ├── __init__.py
│   ├── embedding.py
│   ├── create_index.py
│   ├── ingest.py
│   ├── query.py
│   ├── generate.py
│   ├── rag.py
│   └── tavily_test.py
│
├── data/
├── app.py
├── .env
├── .gitignore
├── pyproject.toml
├── uv.lock
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/rag-assistant.git
cd rag-assistant
```

### 2. Install dependencies

```bash
uv sync
```

### 3. Configure environment variables

Create a `.env` file in the project root:

```env
PINECONE_API_KEY=your_pinecone_api_key
INDEX_NAME=your_pinecone_index_name
```

### 4. Configure Ollama

Install Ollama and download the Qwen3 model:

```bash
ollama pull qwen3:1.7b
```

Make sure Ollama is running locally.

### 5. Run the application

```bash
uv run streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

## Future Improvements

- Conversation history and multi-turn chat.
- PDF upload functionality.
- Improved retrieval evaluation.
- Agent-based retrieval using LangChain or LangGraph.
- Web search integration with Tavily.
- Support for multiple PDF documents.

## Author

Developed as a personal project to explore Retrieval-Augmented Generation, LLM integration, semantic search, and AI application development.
