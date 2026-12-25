# Fieldnotes | LangChain Multi-Agent System

Fieldnotes turns a research topic into a report with source links and a separate critique. Two LangChain agents search the web and read a selected article. A writer chain drafts the report, and a critic chain reviews it. Google Gemini powers all four stages, and Tavily provides the search results.

Use the **Streamlit app** to inspect the sources and download a Markdown report, or run the **Python pipeline** to work with each stage’s output in code.

## Architecture and workflow

```mermaid
flowchart TD
    Topic["Research topic · Streamlit or Python"] --> Search["1. Search agent"]
    Search -->|Search query| Tavily["web_search · Tavily"]
    Tavily --> Sources["Up to 5 titles, URLs and snippets"]
    Sources --> Reader["2. Reader agent"]
    Reader -->|One selected URL| Scraper["scrape_url · Article extraction"]
    Scraper --> Evidence["Article text or reader summary"]
    Sources -->|All search results| Writer["3. Writer chain"]
    Evidence --> Writer
    Writer --> Report["Research report"]
    Report --> Critic["4. Critic chain"]
    Critic --> Feedback["Score and feedback"]
    Report --> Output["Report and feedback"]
    Feedback --> Output

    classDef stage fill:#14594b,stroke:#0c4036,color:#fff
    class Search,Reader,Writer,Critic stage
```

The writer uses both the full search list and a closer reading of one article. The critic reviews the draft once and returns feedback separately, leaving the original report unchanged.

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
| Reader agent | Selects one relevant URL and calls `scrape_url` to extract up to 5,000 characters of article text. | `scraped_content` |
| Writer chain | Combines the search results and reader output into a report with an introduction, key findings, conclusion, and sources. | `report` |
| Critic chain | Scores the report out of 10 and identifies strengths, areas for improvement, and a verdict. | `feedback` |

The search tool formats Tavily results directly. If the model skips the search tool, the pipeline calls it explicitly. This keeps source URLs available to the reader.

The Streamlit app stores the scraper’s extracted text in `scraped_content`. The terminal pipeline stores the reader agent’s final text, which may summarize the article. Only one article is selected for detailed reading. The critic sees the report alone, so check factual claims against the linked sources.

## Project structure

| File | Purpose |
| --- | --- |
| [app.py](app.py) | Streamlit interface, progress updates, session history, and the app’s pipeline |
| [main.py](main.py) | Example topic and terminal entry point |
| [src/pipelines/pipeline.py](src/pipelines/pipeline.py) | Reusable Python pipeline and console output |
| [src/agents/agents.py](src/agents/agents.py) | Gemini model, agent builders, and writer and critic prompts |
| [src/tools/tools.py](src/tools/tools.py) | Tavily search and article extraction with Trafilatura, Readability, and Beautiful Soup |

## Troubleshooting

- **Import errors** — Activate the project environment and run `python -m pip install -r requirements.txt`. The code uses LangChain 1.x APIs. Select the same interpreter in your editor.
- **Gemini model unavailable** — Check that your API key has access to `gemini-3.5-flash-lite`. To switch models, edit the `ChatGoogleGenerativeAI` configuration in [agents.py](src/agents/agents.py).
- **No search results** — Check the Tavily key and quota, then try a more specific topic.
- **Article extraction failed** — Some sites block automated requests or require JavaScript. Try a topic that leads to a publicly readable article.

## License

Released under the [Apache License 2.0](LICENSE).
