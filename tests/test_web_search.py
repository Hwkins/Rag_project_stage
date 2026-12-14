from unittest.mock import Mock, patch

import pytest

from web_search import (
    TavilySearchProvider,
    WebSearchConfigurationError,
    build_web_context,
)


def test_tavily_requires_an_api_key():
    with pytest.raises(WebSearchConfigurationError):
        TavilySearchProvider(api_key="").search("domanda")


def test_tavily_results_are_normalized_for_the_rag():
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {
        "results": [
            {
                "title": "Documentazione di prova",
                "url": "https://example.com/docs",
                "content": "Contenuto verificabile.",
                "score": 0.91,
            },
            {"title": "Risultato vuoto", "url": "", "content": ""},
            {
                "title": "URL non sicuro",
                "url": "javascript:alert(1)",
                "content": "Da scartare.",
            },
        ]
    }

    with patch("web_search.httpx.post", return_value=response) as post:
        results = TavilySearchProvider(api_key="test-key").search(
            "domanda",
            max_results=3,
        )

    assert len(results) == 1
    assert results[0].as_source() == {
        "label": "Documentazione di prova",
        "url": "https://example.com/docs",
        "type": "web",
    }
    assert "Contenuto verificabile" in build_web_context(results)
    assert post.call_args.kwargs["json"]["max_results"] == 3
