from src.pipelines.pipeline import PipelineError, run_research_pipeline

topic = "The impact of AI on the job market in 2026"


def show_progress(step, state):
    if step == 2 and not state.get("url_attempts"):
        print("\nSearch Results:\n", state["search_results"])
    if step == 3 and not state["revision_count"]:
        print("\nScraped Content:\n", state["scraped_content"])
    stage = ("Search", "Read", "Write", "Review")[step - 1]
    print(f"\nStep {step} - {stage}...")


if __name__ == "__main__":
    try:
        result = run_research_pipeline(topic, on_progress=show_progress)
    except PipelineError as error:
        raise SystemExit(str(error)) from None
    print("\nFinal Report\n", result["report"])
    print("\nCritic Report\n", result["feedback"])
    if result["quality_limitation"]:
        print("\nQuality limitation —", result["quality_limitation"])
