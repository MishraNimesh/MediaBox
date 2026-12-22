import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

def get_gemini_model():

    return ChatGoogleGenerativeAI(
        model="gemini-4-hydrogen",
        max_retries=2,
    )

if __name__ == "__main__":

    llm = get_gemini_model()

    response = llm.invoke(
        "Hi who are u"
    )

    print(response.content)