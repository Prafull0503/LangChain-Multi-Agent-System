from langchain.tools import tool
import requests
from dotenv import load_dotenv
import os
from urllib.parse import urlsplit
from rich import print
from tavily import TavilyClient
from bs4 import BeautifulSoup
from readability import Document
import trafilatura
import re

load_dotenv()

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool(return_direct=True)
def web_search(query: str) -> str:
    """Search the web for recent and reliable information on a topic. Returns Titles, URLs and Content"""

    results = tavily.search(query=query, max_results=5)

    out = []

    for r in results["results"]:
        url = r["url"]
        source = (urlsplit(url).hostname or url).removeprefix("www.")
        title = " ".join(r["title"].split())
        snippet = " ".join(r["content"].split())
        if len(snippet) > 300:
            snippet = snippet[:300].rsplit(" ", 1)[0] + "…"
        out.append(
            f"{len(out) + 1}. **{title}**\n"
            f"   - **URL**: [{source}]({url})\n"
            f"   - **Snippet**: {snippet}"
        )

    return "\n\n".join(out)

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

        html = response.text

        #---------------------------------------------------
        # Strategy 1 -> trafilatura (Best for articles/blogs)
        #---------------------------------------------------

        extracted = trafilatura.extract(
            html,
            include_comments=False,
            include_tables=False
        )

        if extracted and len(extracted.strip()) > 200:
            cleaned = re.sub(r'\s+', ' ', extracted)
            return cleaned[:5000]


        #---------------------------------------------------
        # Strategy 2 -> readability
        #---------------------------------------------------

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

        if text and len(text.strip()) > 200:
            cleaned = re.sub(r'\s+', ' ', text)
            return cleaned[:5000]


        #---------------------------------------------------
        # Strategy 3 -> fallback full page extraction
        #---------------------------------------------------
        
        soup = BeautifulSoup(html, "html.parser")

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

        cleaned = re.sub(r'\s+', ' ', text)

        if cleaned:
            return cleaned[:5000]

        return "Could not extract meaningful content from the page."

    except requests.exceptions.Timeout:
        return "Request timed out while scraping the URL."

    except requests.exceptions.HTTPError as e:
        return f"HTTP error occurred: {str(e)}"
    
    except Exception as e:
        return f"Could not scrape URL: {str(e)}"
    
