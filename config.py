import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "day22-langsmith-rag")
LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")


def configure_langsmith() -> None:
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = LANGSMITH_API_KEY or ""
    os.environ["LANGCHAIN_PROJECT"] = LANGSMITH_PROJECT
    os.environ["LANGCHAIN_ENDPOINT"] = LANGSMITH_ENDPOINT


def require_env() -> None:
    missing = []

    required = {
        "OPENAI_API_KEY": OPENAI_API_KEY,
        "OPENAI_BASE_URL": OPENAI_BASE_URL,
        "LANGSMITH_API_KEY": LANGSMITH_API_KEY,
    }

    for name, value in required.items():
        if not value or value.startswith("your-"):
            missing.append(name)

    if missing:
        raise RuntimeError(
            "Missing required environment variables: "
            + ", ".join(missing)
            + ". Please update your .env file."
        )


if __name__ == "__main__":
    require_env()
    configure_langsmith()

    print("Config loaded successfully")
    print(f"LangSmith project : {LANGSMITH_PROJECT}")
    print(f"OpenAI endpoint   : {OPENAI_BASE_URL}")
    print(f"Default LLM model : {OPENAI_MODEL}")
    print(f"Embedding model   : {EMBEDDING_MODEL}")
