# Fieldnotes | LangChain Multi-Agent System

Fieldnotes turns a research topic into a Markdown report and a separate critique. Reports and downloads list the article title under **Sources**. The source URL stays in **Search results** and **Article text**. A LangChain agent uses Google Gemini and Tavily to search the web. The reader tries candidate articles in order. Gemini writes and reviews the report using the same validated article throughout.

Use the **Streamlit app** to inspect the evidence, read the critique, and download the report. The **Python pipeline** exposes the selected source, structured review, and revision history.

## Architecture and workflow

```mermaid
flowchart TD
    Topic["Research topic from Streamlit or Python"] --> Search["Search agent and Tavily"]
    Search --> URLs{"Any untried valid URLs in the ordered list?"}
    Search -->|API failure| Error["Show an error and stop before writing"]
    URLs -->|No| Error
    URLs -->|Yes| Read["Scrape the next unique URL"]
    Read --> Validate{"Enough usable text about the topic?"}
    Validate -->|No or scrape failed| URLs
    Validate -->|Yes| Evidence["Keep article, URL and metadata"]
    Evidence --> Write["Write a report from the saved evidence"]
    Write --> Critic["Review the draft against the topic and evidence"]
    Critic --> Score{"Valid score of at least 7/10?"}
    Score -->|Yes| Output["Return report and matching review"]
    Score -->|Below 7| Retry{"Fewer than two revisions?"}
    Retry -->|Yes| Revise["Revise using the prior draft, feedback and saved evidence"]
    Revise --> Critic
    Retry -->|No| Best["Return best draft and disclose limitations"]
    Score -->|Invalid review| Best
    Revise -->|Revision failed| Best
```

## Quick start

### 1. Install the dependencies

Use Python 3.11 for the setup below. Run these commands in a terminal on macOS or Linux.

```bash
git clone https://github.com/Prafull0503/LangChain-Multi-Agent-System.git
cd LangChain-Multi-Agent-System
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, use `py -3.11 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` for the environment creation and activation steps.

### 2. Configure the API keys

Get a Gemini key from [Google AI Studio](https://aistudio.google.com/apikey) and a search key from [Tavily](https://app.tavily.com/). Create a file named `.env` beside `app.py` and replace both placeholders.

```dotenv
GOOGLE_API_KEY=your_google_api_key
TAVILY_API_KEY=your_tavily_api_key
```

Git ignores `.env`. Keep your keys private. The default configuration uses Gemini and does not require an OpenAI key.

### 3. Run the app

From the project root, start Streamlit.

```bash
python -m streamlit run app.py
```

Enter a topic such as *The impact of AI on the job market in 2026* and select **Run research**. Review the **Search results** and **Article text** tabs alongside the **Report** and **Critic feedback**. Select **Download report** to save the report as a Markdown file.

## Run from the terminal

Edit `topic` in [main.py](main.py) to change the example question. The script prints each stage’s output.

```bash
python main.py
```

To reuse the results in another Python script, call the pipeline directly.

```python
from src.pipelines.pipeline import run_research_pipeline

result = run_research_pipeline("How is AI changing entry-level hiring in 2026?")
report = result["report"]
feedback = result["feedback"]
```

## How the pipeline works

| Stage | What it does | Result key |
| --- | --- | --- |
| Search agent | Requests up to five Tavily results. Each numbered entry includes a title, source link, and snippet. | `search_results` |
| Reader | Tries unique HTTP(S) URLs in order and keeps the first sufficiently relevant article, up to 5,000 characters. | `scraped_content`, `source` |
| Writer chain | Uses the accepted source to write an introduction, key findings, conclusion, and sources. | `report` |
| Critic chain | Compares a draft with the topic and evidence and returns a score, strengths, weaknesses, suggestions, unsupported claims, evidence gaps and verdict. | `score`, `evaluation`, `feedback` |

### Source selection

The search tool returns the existing Markdown for display and separate source records through LangChain's `ToolMessage.artifact`. If the model skips the tool, the pipeline calls it directly. Duplicate URLs share a single attempt even when the hostname case, default port or page fragment differs. Distinct paths and queries stay separate.

The reader invokes `scrape_url` directly for each candidate, with a 15-second request timeout. It skips network and extraction failures, error pages, and text with fewer than 200 characters or 12 distinct content terms. It requires two matching topic terms, or one for a single-term topic. This lexical check can miss synonyms or accept incidental matches. The writer and critic receive only the selected article and its source information. Snippets remain visible for inspection. If no article passes, the pipeline raises `PipelineError` before generating a report.

### Review and revision

Gemini returns JSON that the pipeline validates with Pydantic. A score of **7/10 or higher** ends review. A lower score triggers a revision using the prior draft, feedback and original evidence. Each run allows up to **three drafts and three reviews**. The reader never runs again during revision.

`revision_count` counts attempted revisions. `revision_history` pairs each generated draft with its evaluation. If all scores fall below 7, the highest-scoring draft and its own feedback are returned. A failed revision or invalid review stops the loop and preserves the best reviewed draft. If the initial review fails, `score` and `evaluation` are `None` and the draft is explicitly unscored. Check `quality_limitation` for these conditions and any missing evidence flagged during review. The app displays this warning and includes it in the Markdown download.

The critic assesses the available article and cannot independently verify its claims. Check the source before relying on the report.

### Run details

Click **Run details** next to **Download report** to see the fallback count, critic scores and review warnings. The panel lists sources in attempt order, with URL numbers matching **Search results**. It shows skipped invalid or duplicate entries, rejection reasons, the article used and an excerpt when a fallback succeeds. If reading fails, open **Run details** below the error to see the failed attempts and why the critic was skipped.

Scores belong to drafts. The panel marks the selected draft and shows each revision's feedback and wording changes. A minus sign marks removed text and a plus sign marks new text. These comparisons use the saved text and make no additional API calls.

Running the same topic again starts a fresh search. Fieldnotes compares the selected scores, article text and reports with the most recent matching report among the five saved in this browser session. Retrying a failed run directly also shows its previous failure. Changing capitalization or extra spaces does not change the topic match.

Python callers can inspect `url_attempts`, `skipped_urls`, `revision_history` and `selected_revision`. A `PipelineError` carries the available results in `partial_state`. The optional progress callback receives a new step 2 snapshot before each URL attempt.

## Testing

Run the offline suite from the project root with the project environment activated. It uses Python's standard test runner, mocked Gemini, Tavily and HTTP responses, and Streamlit's AppTest.

```bash
python -m unittest discover -s tests -v
```

For a manual check with real API calls, start Streamlit and submit a topic. Verify that **Article text** identifies a URL from **Search results**. Compare the report and critic feedback with that article, then check that the report and Markdown download contain the source title without links. Choose **New research** and reopen the report from **History**. Use the mocked tests to reproduce timeouts, low scores and malformed responses without spending API quota.

The `src.pipelines.pipeline` logger records source counts, attempt numbers, rejection reasons, scores, revisions and completion at INFO level. Fieldnotes keeps prompts, raw provider errors, URLs and credentials out of these logs.

## Project structure

| File | Purpose |
| --- | --- |
| [app.py](app.py) | Streamlit interface, progress updates, downloads and session history |
| [main.py](main.py) | Example topic, terminal entry point and console output |
| [src/pipelines/pipeline.py](src/pipelines/pipeline.py) | Shared workflow, article validation, sequential fallback and revision control |
| [src/agents/agents.py](src/agents/agents.py) | Gemini model, agent builders, and writer and critic prompts |
| [src/tools/tools.py](src/tools/tools.py) | Tavily search and article extraction with Trafilatura, Readability, and Beautiful Soup |
| [tests/test_pipeline.py](tests/test_pipeline.py) | Offline pipeline, CLI and Streamlit checks |

## Troubleshooting

- **Import errors** — Activate the project environment and run `python -m pip install -r requirements.txt`. The code uses LangChain 1.x APIs. Select the same interpreter in your editor.
- **Gemini model unavailable** — Check that your API key has access to `gemini-3.5-flash-lite`. To switch models, edit the `ChatGoogleGenerativeAI` configuration in [agents.py](src/agents/agents.py).
- **No search results** — Check the Tavily key and quota, then try a more specific topic.
- **Article extraction failed** — Some sites block automated requests or require JavaScript. Try a topic that leads to a publicly readable article.

## License

Released under the [Apache License 2.0](LICENSE).
