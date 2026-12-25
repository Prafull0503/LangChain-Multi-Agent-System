from langchain_core.messages import ToolMessage

from src.tools.tools import web_search
from src.agents.agents import (
    build_search_agent,
    build_reader_agent,
    writer_chain,
    critic_chain
)


def run_research_pipeline(topic: str) -> dict:
    state = {}

    # Step 1 - Search Agent
    print("\n" + "=" * 50)
    print("Step 1 - Search Agent is working...")
    print("=" * 50)

    search_agent = build_search_agent()

    search_result = search_agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": (
                    f"Call web_search once to find recent, reliable sources about: {topic}"
                ),
            }
        ]
    })

    last_message = search_result["messages"][-1]
    if isinstance(last_message, ToolMessage):
        if last_message.status == "error":
            raise RuntimeError(f"Search failed: {last_message.text}")
        state["search_results"] = last_message.text
    else:
        # The model may answer without calling the search tool.
        state["search_results"] = web_search.invoke({"query": topic})

    if not state["search_results"]:
        raise ValueError("No search results found for this topic.")

    print("\nSearch Results:\n", state["search_results"], sep="")

    # Step 2 - Reader Agent
    print("\n" + "=" * 50)
    print("Step 2 - Reader Agent is scraping top resources...")
    print("=" * 50)

    reader_agent = build_reader_agent()
    reader_result = reader_agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": (
                    f"Based on the following search results about '{topic}', "
                    f"pick the most relevant URL and scrape it for deeper content.\n\n"
                    f"Search Results:\n{state['search_results']}"
                ),
            }
        ]
    })

    state["scraped_content"] = reader_result["messages"][-1].text
    print("\nScraped Content:\n", state["scraped_content"])

    # Step 3 - Writer Chain
    print("\n" + "=" * 50)
    print("Step 3 - Writer is drafting the report...")
    print("=" * 50)

    research_combined = (
        f"SEARCH RESULTS:\n{state['search_results']}\n\n"
        f"DETAILED SCRAPED CONTENT:\n{state['scraped_content']}"
    )

    state["report"] = writer_chain.invoke({
        "topic": topic,
        "research": research_combined,
    })

    print("\nFinal Report\n", state["report"])

    # Step 4 - Critic Chain
    print("\n" + "=" * 50)
    print("Step 4 - Critic is reviewing the report...")
    print("=" * 50)

    state["feedback"] = critic_chain.invoke({
        "report": state["report"],
    })

    print("\nCritic Report\n", state["feedback"])

    return state
