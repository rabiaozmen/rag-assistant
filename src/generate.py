from langchain_ollama import ChatOllama

# Qwen modelini hazırla
llm = ChatOllama(
    model="qwen3:1.7b",
    temperature=0
)

# Test sorusu
response = llm.invoke(
    "Açıklanabilir yapay zekâ nedir?"
)

print(response.content)