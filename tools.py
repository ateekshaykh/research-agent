"""
Tools the research agent can call: web search and page-content extraction.
Both are free and require no API keys.
"""

from ddgs import DDGS
import trafilatura


def web_search(query: str, max_results: int = 5) -> list[dict]:
    """
    Search the web with DuckDuckGo and return a list of results.
    Each result is {"title": str, "url": str, "snippet": str}.
    """
    results = []
    try:
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append(
                    {
                        "title": r.get("title", ""),
                        "url": r.get("href", ""),
                        "snippet": r.get("body", ""),
                    }
                )
    except Exception as e:
        return [{"title": "", "url": "", "snippet": f"search_error: {e}"}]
    return results


def fetch_page(url: str, max_chars: int = 6000) -> str:
    """
    Download a URL and extract its main readable text (strips nav, ads, etc.).
    Returns a truncated plain-text string, or an error message starting
    with 'fetch_error:' if the page couldn't be retrieved or parsed.
    """
    try:
        downloaded = trafilatura.fetch_url(url)
        if not downloaded:
            return f"fetch_error: could not download {url}"
        text = trafilatura.extract(downloaded, include_comments=False, include_tables=False)
        if not text:
            return f"fetch_error: no extractable article text at {url}"
        return text[:max_chars]
    except Exception as e:
        return f"fetch_error: {e}"
