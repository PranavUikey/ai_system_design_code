from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import Settings


def get_llm(settings: Settings) -> ChatGoogleGenerativeAI:
    """The chat model used everywhere in DocuMind."""
    return ChatGoogleGenerativeAI(
        model=settings.llm_model,
        temperature=settings.temperature,
        google_api_key=settings.google_api_key,
        max_retries=2,  # retry short network hiccups automatically
    )
