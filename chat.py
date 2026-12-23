import os
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from llm import extract_text, get_llm

SYSTEM_PROMPT = (
    "You are MediaBox, a helpful and concise AI assistant. "
    "Answer clearly and honestly. If you do not know something, say so."
)


def build_chat_chain(provider: str):
    llm = get_llm(provider)
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="history"),
    ])
    # LCEL (LangChain Expression Language): pipe prompt output directly into llm
    return prompt | llm


def run_chat() -> None:
    provider = os.getenv("LLM_PROVIDER", "local")
    chain = build_chat_chain(provider)
    history: list[HumanMessage | AIMessage] = []

    print(f"Chat started using provider: {provider}")
    print("Commands: 'exit'/'quit' to stop, '/clear' to reset memory\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if user_input.lower() == "/clear":
            history.clear()
            print("Memory cleared.\n")
            continue
        if not user_input:
            continue

        history.append(HumanMessage(content=user_input))
        print("AI: ", end="", flush=True)

        reply_parts: list[str] = []
        try:
            for chunk in chain.stream({"history": history}):
                text = extract_text(chunk)
                reply_parts.append(text)
                print(text, end="", flush=True)
            print("\n")
            history.append(AIMessage(content="".join(reply_parts)))
        except Exception as exc:
            history.pop()  # Keep memory clean if the call failed
            print(f"\n[Error] {exc}\n")


if __name__ == "__main__":
    run_chat()
