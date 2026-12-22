from langchain_ollama import ChatOllama


def get_local_model(model_name: str = "qwen3.5:9b", temperature: float = 0.0) -> ChatOllama:
    return ChatOllama(
        model=model_name,
        temperature=temperature,
    )


if __name__ == "__main__":
    llm = get_local_model()
    response = llm.invoke("Explain RAG in three sentences.")
    print(response.content)