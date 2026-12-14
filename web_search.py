import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv


PROJECT_DIRECTORY = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIRECTORY / ".env")

TAVILY_SEARCH_URL = "https://api.tavily.com/search"


class WebSearchError(Exception):
    """Errore previsto durante una ricerca web."""


class WebSearchConfigurationError(WebSearchError):
    """La configurazione del provider non è completa."""


@dataclass(frozen=True)
class WebSearchResult:
    title: str
    url: str
    content: str
    score: float | None = None

    def as_source(self):
        return {
            "label": self.title,
            "url": self.url,
            "type": "web",
        }


class WebSearchProvider(Protocol):
    def search(self, query: str, max_results: int = 5) -> list[WebSearchResult]: ...


class TavilySearchProvider:
    def __init__(self, api_key=None, timeout=20.0):
        self.api_key = os.getenv("TAVILY_API_KEY") if api_key is None else api_key
        self.timeout = timeout

    def search(self, query: str, max_results: int = 5):
        if not self.api_key:
            raise WebSearchConfigurationError(
                "TAVILY_API_KEY non è configurata nel file .env."
            )

        try:
            response = httpx.post(
                TAVILY_SEARCH_URL,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "query": query,
                    "search_depth": "basic",
                    "max_results": max_results,
                    "include_answer": False,
                    "include_raw_content": False,
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise WebSearchError(
                "La ricerca web non è disponibile in questo momento."
            ) from error

        results = []
        for item in response.json().get("results", []):
            title = str(item.get("title") or "Fonte web").strip()
            url = str(item.get("url") or "").strip()
            content = str(item.get("content") or "").strip()

            parsed_url = urlparse(url)

            if (
                parsed_url.scheme not in {"http", "https"}
                or not parsed_url.netloc
                or not content
            ):
                continue

            results.append(
                WebSearchResult(
                    title=title,
                    url=url,
                    content=content,
                    score=item.get("score"),
                )
            )

        if not results:
            raise WebSearchError("La ricerca web non ha restituito contenuti utilizzabili.")

        return results


def get_web_search_provider():
    # Rilegge il file per consentire di configurare la chiave durante lo sviluppo
    # senza dover riavviare il server FastAPI.
    load_dotenv(PROJECT_DIRECTORY / ".env", override=True)
    provider_name = os.getenv("WEB_SEARCH_PROVIDER", "tavily").casefold()

    if provider_name == "tavily":
        return TavilySearchProvider()

    raise WebSearchConfigurationError(
        f"Provider di ricerca web non supportato: {provider_name}."
    )


def search_web(query, max_results=5):
    return get_web_search_provider().search(query, max_results=max_results)


def build_web_context(results):
    context_parts = []

    for result in results:
        context_parts.append(
            "\n".join([
                f"Fonte web: {result.title}",
                f"URL: {result.url}",
                f"Contenuto: {result.content}",
            ])
        )

    return "\n\n".join(context_parts)
