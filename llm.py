import os
from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel

from cloud_llm import get_gemini_model, get_openrouter_model
from local import get_local_model

load_dotenv()


def get_llm(provider: str | None = None) -> BaseChatModel:
    selected = (provider or os.getenv("LLM_PROVIDER", "local")).strip().lower()

    if selected == "local":
        return get_local_model()
    if selected == "gemini":
        return get_gemini_model()
    if selected == "openrouter":
        return get_openrouter_model()

    raise ValueError(
        f"Unsupported LLM_PROVIDER: '{selected}'. Use 'local', 'gemini', or 'openrouter'."
    )


def extract_text(response) -> str:
    content = response.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content)


if __name__ == "__main__":
    active_provider = os.getenv("LLM_PROVIDER", "local")
    llm = get_llm(active_provider)

    print(f"Using provider: {active_provider}")
    response = llm.invoke("In one sentence, what is Retrieval-Augmented Generation?")
    print(extract_text(response))