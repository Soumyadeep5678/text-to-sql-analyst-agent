"""Model factories. Both pipelines use the same underlying model so the benchmark compares
architectures, not models. CrewAI routes through its own LLM class; LangGraph through LangChain."""

from sql_analyst.config import Settings


def langchain_chat(settings: Settings):
    if settings.llm_provider == "azure":
        from langchain_openai import AzureChatOpenAI

        return AzureChatOpenAI(
            azure_deployment=settings.azure_openai_chat_deployment,
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
            temperature=0,
        )
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=settings.openai_model, api_key=settings.openai_api_key, temperature=0)


def crewai_llm(settings: Settings):
    from crewai import LLM

    if settings.llm_provider == "azure":
        return LLM(
            model=f"azure/{settings.azure_openai_chat_deployment}",
            api_key=settings.azure_openai_api_key,
            base_url=settings.azure_openai_endpoint,
            api_version=settings.azure_openai_api_version,
            temperature=0,
        )
    return LLM(model=settings.openai_model, api_key=settings.openai_api_key, temperature=0)


def require_key(settings: Settings) -> None:
    key = settings.azure_openai_api_key if settings.llm_provider == "azure" else settings.openai_api_key
    if not key:
        raise SystemExit(
            f"No API key for provider {settings.llm_provider!r}. Set OPENAI_API_KEY "
            "(or AZURE_OPENAI_* with LLM_PROVIDER=azure) in .env."
        )
