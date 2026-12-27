import os
import re
from urllib.parse import urlsplit

import requests
import trafilatura
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain.tools import tool
from readability import Document
from tavily import TavilyClient

load_dotenv()

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
MAX_RESULTS = 5
MIN_ARTICLE_CHARS = 200


def _source_url(value):
    """Keep the first spelling of a URL, ignoring fragments and default ports for deduplication."""
    if not isinstance(value, str) or re.search(r"[\s\\\x00-\x1f]", value):
        return None
    try:
        parts = urlsplit(value)
        if (parts.scheme not in ("http", "https") or not parts.hostname
                or parts.username is not None or parts.port == 0):
            return None
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError:
        return None
    key = (parts.scheme, parts.hostname, port, parts.path or "/", parts.query)
    return key, parts._replace(fragment="").geturl()


@tool(return_direct=True, response_format="content_and_artifact")
def web_search(query: str) -> tuple[str, dict]:
    """Search the web for recent and reliable information. Return titles, URLs and snippets."""
    results = tavily.search(query=query, max_results=MAX_RESULTS)
    out, sources = [], []
    skipped = {"invalid": 0, "duplicate": 0}
    seen = set()
    for result in (results.get("results") or [])[:MAX_RESULTS]:
        parsed = _source_url(result.get("url")) if isinstance(result, dict) else None
        if not parsed or parsed[0] in seen:
            skipped["duplicate" if parsed else "invalid"] += 1
            continue
        key, url = parsed
        seen.add(key)
        source = urlsplit(url).hostname.removeprefix("www.")
        title = " ".join(str(result.get("title") or source).split())
        snippet = " ".join(str(result.get("content") or "").split())
        if len(snippet) > 300:
            snippet = snippet[:300].rsplit(" ", 1)[0] + "…"
        sources.append({
            "url": url, "title": title, "snippet": snippet,
            **{k: result[k] for k in ("score", "published_date", "author") if k in result},
        })
        out.append(
            f"{len(out) + 1}. **{title}**\n"
            f"   - **URL**: [{source}]({url})\n"
            f"   - **Snippet**: {snippet}"
        )

    # Plain tool calls still return Markdown. ToolMessage.artifact keeps the URL
    # list separate from untrusted titles and snippets for the reader.
    return "\n\n".join(out), {"sources": sources, "skipped": skipped}


@tool
def scrape_url(url: str) -> str:
    """ 
    Scrape and extract clean readable content from URL.
    Uses multiple executions strategies for better reliability.
    """

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
            "AppleWebKit/537.36 (KHTML, like Gecko)"
            "Chrome/124.0 Safari/537.36"
        ),
        "Accept-language": "en-US,en;q=0.9",
        "Referer": "https://www.google.com/",
    }

    try:
        #-- Fetch page --------------------
        response = requests.get(
            url,
            headers=headers,
            timeout=15
        )

        response.raise_for_status()

        html = response.text.lstrip("\ufeff").strip()
        if not html:
            return ""

        #---------------------------------------------------
        # Strategy 1 -> trafilatura (Best for articles/blogs)
        #---------------------------------------------------

        extracted = trafilatura.extract(
            html,
            include_comments=False,
            include_tables=False
        )

        if extracted and len(extracted.strip()) >= MIN_ARTICLE_CHARS:
            cleaned = re.sub(r'\s+', ' ', extracted)
            return cleaned[:5000]


        #---------------------------------------------------
        # Strategy 2 -> readability
        #---------------------------------------------------

        # Readability logs a traceback for empty documents, including comments
        # or a doctype alone. Reuse this parse for the full-page fallback.
        page = BeautifulSoup(html, "html.parser")
        if not page.get_text(strip=True):
            return ""

        doc = Document(html)
        clean_html = doc.summary()

        soup = BeautifulSoup(clean_html, "html.parser")

        for tag in soup([
            "script",
            "style",
            "nav",
            "footer",
            "header",
            "aside",
            "form"
        ]):
            tag.decompose()

        text = soup.get_text(separator=" ", strip=True)

        if text and len(text.strip()) >= MIN_ARTICLE_CHARS:
            cleaned = re.sub(r'\s+', ' ', text)
            return cleaned[:5000]


        #---------------------------------------------------
        # Strategy 3 -> fallback full page extraction
        #---------------------------------------------------
        
        for tag in page([
            "script",
            "style",
            "nav",
            "footer",
            "header",
            "aside",
            "form"
        ]):
            tag.decompose()

        text = page.get_text(separator=" ", strip=True)

        cleaned = re.sub(r'\s+', ' ', text)

        if cleaned:
            return cleaned[:5000]

        return "Could not extract meaningful content from the page."

    except requests.exceptions.Timeout:
        return "Request timed out while scraping the URL."

    except requests.exceptions.HTTPError as error:
        status = getattr(error.response, "status_code", None)
        return f"HTTP error {status}" if isinstance(status, int) else "HTTP error"
    except requests.exceptions.RequestException:
        return "Could not scrape URL due to a network or URL error."
    except Exception:
        return "Could not scrape URL due to an extraction error."
