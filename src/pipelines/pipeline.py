"""Shared Fieldnotes workflow for the CLI and Streamlit."""

import logging
import re
from copy import deepcopy

from langchain_core.messages import ToolMessage
from pydantic import ValidationError

logger = logging.getLogger(__name__)
MIN_SCORE = 7
MAX_REVISIONS = 2


class PipelineError(RuntimeError):
    """A safe message for the UI and console, without raw provider errors."""

    partial_state: dict | None = None


def _provider_error(error, step):
    # Preserve actionable guidance without displaying URLs, prompts or provider exceptions.
    details = str(error).lower()
    if any(word in details for word in ("429", "quota", "rate limit", "resource_exhausted")):
        return "API limit reached. Check your Gemini and Tavily quotas before retrying."
    if any(word in details for word in ("401", "403", "api key", "api_key", "unauthorized")):
        return "Check GOOGLE_API_KEY and TAVILY_API_KEY in .env, then restart the app."
    if "404" in details or "model_not_found" in details:
        return "Resource unavailable. Check the selected Gemini model or article URL."
    if isinstance(error, TimeoutError) or "timeout" in details or "timed out" in details:
        return "The request timed out. Check your connection and try again."
    stage = ("Search", "Article extraction", "Report generation", "Review")[step - 1]
    return f"{stage} failed. Check your connection, API keys and quotas."


def _search(topic, state):
    from src.agents.agents import build_search_agent
    from src.tools.tools import web_search

    result = build_search_agent().invoke({
        "messages": [{
            "role": "user",
            "content": f"Call web_search once to find recent, reliable sources about: {topic}",
        }]
    }, config={"recursion_limit": 6})
    response = next(
        (m for m in reversed(result["messages"]) if isinstance(m, ToolMessage)), None
    )
    if response is None:
        # The model skipped the tool. Request a ToolMessage so metadata is retained.
        state["direct_search"] = True
        response = web_search.invoke({
            "type": "tool_call", "name": "web_search", "id": "direct", "args": {"query": topic}
        })
    if response.status == "error":
        raise PipelineError(_provider_error(response.text, 1))
    artifact = response.artifact or {}
    if isinstance(artifact, list):  # Search tools returning the original source list.
        artifact = {"sources": artifact}
    sources = artifact.get("sources", [])
    state["skipped_urls"] = artifact.get("skipped", {})
    state["source_count"] = len(sources)
    logger.info("Search returned %d unique source URLs", len(sources))
    if not sources:
        raise PipelineError("No usable source URLs returned. Try a more specific topic.")
    return response.text, sources


_FAILURE = re.compile(
    r"could not (?:scrape|extract)|request timed out|http error|page not found|"
    r"^(?:error[: ]+\d|error:|forbidden\b|failed to scrape|"
    r"(?:403|404|429|50[0234])\b)",
    re.IGNORECASE,
)
_STOP_WORDS = set("""
    a about an and are as at be by can do does for from has have how in into is it of on
    or that the their this to was what when where which who why will with would impact
    effects future latest recent research report tell me please
""".split())


def _terms(text):
    text = text.casefold().replace("artificial intelligence", "ai")
    text = re.sub(r"\b(?:electric vehicles?|evs)\b", "ev", text)
    words = re.findall(r"[^\W_]+", text)
    return {
        word.removesuffix("s") if len(word) > 3 else word
        for word in words if word not in _STOP_WORDS
    }


def _rejection_reason(article, topic_terms):
    from src.tools.tools import MIN_ARTICLE_CHARS

    if not isinstance(article, str) or not article.strip():
        return "empty response"
    # Report only known error categories, never arbitrary tool or page text.
    if article.startswith("Request timed out"):
        return "request timed out"
    if article.startswith("HTTP error"):
        match = re.match(r"HTTP error (\d{3})\b", article)
        return f"HTTP {match[1]}" if match else "HTTP error"
    if article.startswith("Could not scrape URL due to a network"):
        return "network or URL error"
    if article.startswith(("Could not extract", "Could not scrape URL due to an extraction")):
        return "article extraction failed"
    if re.search(r"could not get (?:any )?relevant data|no relevant (?:data|content)", article, re.I):
        return "no relevant data returned"
    if re.search(r"access denied|verify you are human|enable javascript and cookies", article, re.I):
        return "page blocked or requires verification"
    if _FAILURE.search(article):
        return "scraping error or blocked page"
    terms = _terms(article)
    if len(article.strip()) < MIN_ARTICLE_CHARS or len(terms) < 12:
        return "insufficient text"
    if not topic_terms or len(topic_terms & terms) < min(2, len(topic_terms)):
        return "insufficient topic overlap"
    return None


def _read(topic, sources, state, progress):
    from src.tools.tools import scrape_url

    terms = _terms(topic)
    keywords = {word for word in terms if not word.isdecimal()} or terms
    for index, source in enumerate(sources, start=1):
        progress(2)
        logger.info("Scraping URL %d/%d%s", index, len(sources), " (fallback)" if index > 1 else "")
        attempt = {"url": source["url"], "title": source["title"]}
        try:
            article = scrape_url.invoke({"url": source["url"]})
            reason = _rejection_reason(article, keywords)
        except Exception:
            reason = "scraper failed"
        if reason:
            state["url_attempts"].append({**attempt, "status": "rejected", "reason": reason})
            logger.warning("Rejected URL %d: %s", index, reason)
            continue
        state["url_attempts"].append({**attempt, "status": "accepted", "characters": len(article.strip())})
        logger.info("URL %d scraped and validated (%d characters)", index, len(article))
        return source, article.strip()
    raise PipelineError(
        "No readable, relevant article was found after trying all sources. "
        "Try a more specific topic or retry later."
    )


def without_links(text: str) -> str:
    """Keep descriptive link labels, removing URLs and standalone web citations."""
    text = re.sub(r"(?im)^[ \t]*\[[^\]\n]+\]:[ \t]*<?https?://.*$", "", text)
    text = re.sub(r"(?i)</?a\b[^>]*>", "", text)
    text = re.sub(
        r"!?\[([^\]\n]*)\]\((?:[^()\n]|\([^()\n]*\))*\)",
        lambda m: "" if m[1].isdigit() else m[1], text,
    )
    url = r"(?:https?://|www\.)(?:[^\s<>\[\]()]|\([^\s()]*\))+"
    text = re.sub(rf"(?i)[ \t]*[\[<(]{url}[\])>]", "", text)
    text = re.sub(rf"(?i){url}(?<![.,;:!?])", "", text)
    text = re.sub(r"[ \t]+([.,;:!?])", r"\1", text)
    return text.strip()


def format_report(report: str, source: dict | None) -> str:
    """Use the actual article title for the final Sources section, including old drafts."""
    heading = re.search(r"(?im)^#{1,6}[ \t]+sources:?[ \t]*$", report)
    if heading and source and not re.search(r"(?m)^#{1,6} ", report[heading.end():]):
        report = report[:heading.end()] + "\n- " + source["title"]
    return without_links(report)


def _format_feedback(review):
    # Keep fractional scores below the cutoff from rounding up to a displayed pass.
    score = str(review.score).removesuffix(".0")
    sections = [f"Score: {score}/10"]
    for label, items in (
        ("Strengths", review.strengths),
        ("Weaknesses", review.weaknesses),
        ("Areas to Improve", review.suggestions),
        ("Unsupported Claims", review.unsupported_claims),
        ("Missing Evidence", review.missing_evidence),
    ):
        bullets = "\n".join(f"- {item}" for item in items) or "- None identified."
        sections.append(f"{label}:\n{bullets}")
    sections.append(f"One line verdict: {review.verdict}")
    return "\n\n".join(sections)


def _write_and_review(topic, state, progress):
    from src.agents.agents import CriticEvaluation, critic_chain, writer_chain

    source = state["source"]
    metadata = "\n".join(
        f"{key}: {source[key]}" for key in ("title", "url", "author", "published_date")
        if source.get(key)
    )
    research = f"{metadata}\nArticle:\n{state['scraped_content']}"
    history = state["revision_history"]
    evidence_gaps = []
    revision = ""
    limitation = ""
    for attempt in range(MAX_REVISIONS + 1):
        state["revision_count"] = attempt
        if attempt:
            logger.info("Revision attempt %d/%d", attempt, MAX_REVISIONS)
        progress(3)
        try:
            report = writer_chain.invoke({"topic": topic, "research": research, "revision": revision})
            report = format_report(report, source) if isinstance(report, str) else ""
            if not report:
                raise PipelineError("The writer returned an empty report. Please retry.")
        except Exception as error:
            if not history:
                raise
            state["revision_failure"] = str(error) if isinstance(error, PipelineError) else _provider_error(error, 3)
            limitation = "The writer could not complete a revision. Showing the best reviewed draft."
            logger.warning("Revision %d failed", attempt)
            break

        state["report"] = report
        progress(4)
        draft = {"revision": attempt, "report": report, "score": None, "evaluation": None}
        history.append(draft)
        try:
            raw = critic_chain.invoke({"topic": topic, "research": research, "report": report})
            review = CriticEvaluation.model_validate_json(raw)
        except Exception as error:
            logger.warning("No valid critic evaluation for draft %d", attempt + 1)
            draft["review_failure"] = (
                "The critic returned an invalid or incomplete evaluation."
                if isinstance(error, ValidationError) else _provider_error(error, 4)
            )
            limitation = (
                "The critic could not evaluate the revision. Showing the best earlier review and draft."
                if attempt else "The critic did not return a valid evaluation. Quality is unconfirmed."
            )
            draft["feedback"] = "No valid critic score or feedback is available."
            break

        logger.info("Critic score for draft %d: %s/10", attempt + 1, review.score)
        draft.update(
            score=review.score, evaluation=review.model_dump(), feedback=_format_feedback(review)
        )
        evidence_gaps.extend(review.missing_evidence)
        if review.score >= MIN_SCORE:
            break
        revision = f"Previous draft:\n{report}\n\nCritic feedback:\n{draft['feedback']}"
    else:
        limitation = (
            f"No draft reached {MIN_SCORE}/10 after {MAX_REVISIONS} revisions. "
            "Showing the highest-scoring draft."
        )

    # Keep each score and its feedback paired with the draft that earned them.
    best = max(history, key=lambda d: d["score"] if d["score"] is not None else -1)
    # A revision can narrow a claim but cannot add new evidence.
    if evidence_gaps:
        gaps = without_links(" ".join(dict.fromkeys(evidence_gaps)))
        if gaps:
            limitation = f"{limitation} Evidence gaps flagged during review — {gaps}".strip()
    state.update(
        report=best["report"], score=best["score"], evaluation=best["evaluation"],
        feedback=best["feedback"], selected_revision=best["revision"], quality_limitation=limitation,
    )


def run_research_pipeline(topic: str, on_progress=None) -> dict:
    """Search once, read in result order and revise against a fixed body of evidence."""
    state = {"url_attempts": [], "revision_history": []}
    step = 1

    def progress(number):
        nonlocal step
        step = number
        if on_progress:
            on_progress(step, deepcopy(state))

    try:
        progress(1)
        state["search_results"], sources = _search(topic, state)
        state["source"], state["scraped_content"] = _read(topic, sources, state, progress)
        _write_and_review(topic, state, progress)
    except Exception as error:
        logger.error("Research failed at step %d", step)
        if isinstance(error, ImportError):
            raise
        failure = error if isinstance(error, PipelineError) else PipelineError(_provider_error(error, step))
        failure.partial_state = state
        raise failure from None

    logger.info("Research complete: %d revisions, score=%s, limited=%s",
                state["revision_count"], state["score"], bool(state["quality_limitation"]))
    return state
