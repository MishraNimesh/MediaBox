import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openrouter import ChatOpenRouter

load_dotenv()


def get_gemini_model() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model="gemini-4-hydrogen",
        max_retries=2,
    )


def get_openrouter_model(
    model_name: str | None = None,
    temperature: float = 0.0,
) -> ChatOpenRouter:
    selected_model = model_name or os.getenv("OPENROUTER_MODEL", "openrouter/free")
    return ChatOpenRouter(
        model=selected_model,
        temperature=temperature,
        max_retries=2,
    )


if __name__ == "__main__":
    print("Testing Gemini...")
    gemini = get_gemini_model()
    print(gemini.invoke("Say 'Gemini OK' in two words.").content)

    print("\nTesting OpenRouter...")
    openrouter = get_openrouter_model()
    print(openrouter.invoke("Say 'OpenRouter OK' in two words.").content)

