import os
from pathlib import Path
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

# Factory module that loads `.env` credentials and initializes LangChain chat models
# across Ollama, Anthropic and Gemini via `init_chat_model`.

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

PROVIDER_MAP = {
    "ollama": "ollama",
    "anthropic": "anthropic",
    "gemini": "google_genai",
}


def get_llm(model_name: str, provider: str = "ollama", temperature: float = 0.0):
    provider = provider.lower().strip()
    if provider not in PROVIDER_MAP:
        raise ValueError(
            f"Unsupported provider '{provider}'. Choose from: {', '.join(PROVIDER_MAP)}."
        )

    kwargs = {"max_retries": 6}

    if provider == "anthropic":
        api_key = (os.getenv("ANTHROPIC_API_KEY") or "").strip()
        if not api_key:
            raise ValueError(f"ANTHROPIC_API_KEY is missing or empty in {ENV_PATH}")
        kwargs["api_key"] = api_key
        kwargs["max_tokens"] = 4096
    else:
        kwargs["temperature"] = temperature

    if provider == "gemini":
        api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
        if api_key:
            kwargs["api_key"] = api_key

    return init_chat_model(
        model=model_name,
        model_provider=PROVIDER_MAP[provider],
        **kwargs,
    )