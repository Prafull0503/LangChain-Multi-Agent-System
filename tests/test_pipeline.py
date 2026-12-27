"""Offline workflow tests. Keep LangChain, the search tool and Streamlit in the loop."""

import json
import os
import runpy
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, call, patch

import requests
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from streamlit.testing.v1 import AppTest

OFFLINE = {
    "PYTHON_DOTENV_DISABLED": "1",
    "GOOGLE_API_KEY": "unused-test-key",
    "TAVILY_API_KEY": "unused-test-key",
    "LANGSMITH_TRACING": "false",
    "LANGCHAIN_TRACING_V2": "false",
}
with patch.dict(os.environ, OFFLINE):
    from src.agents.agents import ChatGoogleGenerativeAI
    from src.pipelines.pipeline import PipelineError, run_research_pipeline
    from src.tools.tools import tavily, web_search

TOPIC = "The future of solar energy"
ROOT = Path(__file__).resolve().parents[1]
FIRST = "https://example.org/first"
SECOND = "https://example.org/second"
ARTICLE = (
    "Solar energy systems generate electricity during daylight hours. "
    "Battery storage allows households to use power after sunset. "
    "A study of rooftop panels compared seasonal production across different regions "
    "and found that local conditions affected the results."
)
IRRELEVANT = (
    "A local orchestra staged a benefit concert at the community theater. "
    "The audience enjoyed an evening of string quartets and piano solos. "
    "Students from the neighborhood music school performed before the final act."
)
REPORT = "## Introduction\nSolar energy\n## Key Findings\nStorage\n## Conclusion\nLimits\n## Sources\n- Study"


def result(url):
    return {"url": url, "title": "Study", "content": "Unverified snippet",
            "published_date": "2025-02-01", "score": 0.9}


def reply(text, **kwargs):
    return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text, **kwargs))])


def evaluation(score, **changes):
    fields = dict(score=score, strengths=["Clear"], weaknesses=["Limited scope"],
                  suggestions=["Explain the sample"], unsupported_claims=[], verdict="Review complete")
    return reply(json.dumps({**fields, **changes}))


def page():
    return Mock(text=f"<html><body><article><p>{ARTICLE}</p></article></body></html>")


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, OFFLINE))
        self.model = self.enterContext(patch.object(ChatGoogleGenerativeAI, "_generate"))
        self.search = self.enterContext(patch.object(tavily, "search"))
        self.search.return_value = {"results": [result(FIRST), result(SECOND)]}
        self.get = self.enterContext(patch("src.tools.tools.requests.get", return_value=page()))
        self.script(reply(REPORT), evaluation(7))

    def script(self, *responses):
        search_call = reply("", tool_calls=[
            {"name": "web_search", "id": "search", "args": {"query": TOPIC}}
        ])
        self.model.side_effect = [search_call, *responses]

    def prompt(self, index):
        return self.model.call_args_list[index].args[0][-1].text

    def test_normal_research_accepts_seven_and_keeps_source(self):
        steps = []
        state = run_research_pipeline(TOPIC, lambda step, data: steps.append(step))
        self.assertEqual(steps, [1, 2, 3, 4])
        self.assertEqual(state["score"], 7)
        self.assertEqual(state["report"], REPORT)
        self.assertIn("Score: 7/10", state["feedback"])
        self.assertEqual(state["revision_count"], 0)
        self.assertEqual(len(state["revision_history"]), 1)
        self.assertFalse(state["quality_limitation"])
        self.assertEqual(state["source"]["url"], FIRST)
        self.assertEqual(state["source"]["published_date"], "2025-02-01")
        self.assertIn(ARTICLE, state["scraped_content"])
        self.assertIn(SECOND, state["search_results"])
        self.search.assert_called_once_with(query=TOPIC, max_results=5)
        self.get.assert_called_once()
        self.assertEqual(self.get.call_args.kwargs["timeout"], 15)
        self.assertEqual(self.model.call_count, 3)
        for index in (1, 2):
            self.assertIn(ARTICLE, self.prompt(index))
            self.assertIn(FIRST, self.prompt(index))
            self.assertNotIn(SECOND, self.prompt(index))
            self.assertNotIn("Unverified snippet", self.prompt(index))
        self.assertIn(REPORT, self.prompt(2))
        self.assertEqual(self.model.call_args.kwargs["response_mime_type"], "application/json")

    def test_search_tool_keeps_markdown_and_skipped_tool_runs_once(self):
        self.assertIn(f"[example.org]({FIRST})", web_search.invoke({"query": TOPIC}))
        self.search.reset_mock()
        self.model.side_effect = [reply("No tool call"), reply(REPORT), evaluation(10)]
        self.assertEqual(run_research_pipeline(TOPIC)["score"], 10)
        self.search.assert_called_once()

    def test_inline_links_removed_from_drafts_before_review_and_revision(self):
        draft = (
            f"## Introduction\nAdoption rose [https://wp.me/pbdcHW-i8x]. "
            f"See [the study]({FIRST}) for details ({FIRST}).\n\n"
            f"## Sources\n- Study — {FIRST}"
        )
        expected = "## Introduction\nAdoption rose. See the study for details.\n\n## Sources\n- Study"
        revised = f"Growth continued <{FIRST}>. Adoption reached 7.5% {SECOND}.\n\n## Sources\n{FIRST}"
        self.script(reply(draft), evaluation(6, missing_evidence=[f"No survey [{FIRST}]."]),
                    reply(revised), evaluation(8))
        state = run_research_pipeline(TOPIC)
        self.assertEqual(state["revision_history"][0]["report"], expected)
        self.assertEqual(self.prompt(2).split("Report:\n")[-1], expected)
        self.assertIn(expected, self.prompt(3))
        self.assertEqual(state["report"], "Growth continued. Adoption reached 7.5%.\n\n## Sources\n- Study")
        self.assertNotIn("http", state["quality_limitation"])
        self.assertEqual(state["source"]["url"], FIRST)
        self.assertIn(FIRST, state["search_results"])

    def test_search_error_is_safe_and_stops_before_scraping(self):
        self.search.side_effect = RuntimeError("private-credential")
        with self.assertLogs("src.pipelines.pipeline") as logs, self.assertRaises(PipelineError) as error:
            run_research_pipeline(TOPIC)
        self.assertNotIn("private-credential", str(error.exception) + str(logs.output))
        self.get.assert_not_called()
        self.assertEqual(self.model.call_count, 1)

    def test_empty_or_invalid_search_results(self):
        for results in ([], [result("ftp://example.org"), result("https://user:secret@example.org"),
                             result("https://example.org:bad"), {}, None]):
            self.script()
            self.search.return_value = {"results": results}
            with self.assertRaisesRegex(PipelineError, "No usable source"):
                run_research_pipeline(TOPIC)
        self.get.assert_not_called()
        self.assertEqual(self.model.call_count, 2)

    def test_duplicates_invalid_urls_and_timeout_then_success(self):
        self.search.return_value = {"results": [
            result("https://[bad"), result(FIRST),
            result("https://EXAMPLE.org:443/first#anchor"), result(FIRST), result(SECOND)
        ]}
        self.get.side_effect = [requests.Timeout("private-credential"), page()]
        with self.assertLogs("src.pipelines.pipeline", level="INFO") as logs:
            state = run_research_pipeline(TOPIC)
        self.assertIn("fallback", str(logs.output))
        self.assertNotIn("private-credential", str(logs.output))
        self.assertEqual([c.args[0] for c in self.get.call_args_list], [FIRST, SECOND])
        self.assertEqual(state["source"]["url"], SECOND)
        self.assertEqual(state["search_results"].count(FIRST), 1)
        self.assertEqual(state["skipped_urls"], {"duplicate": 2, "invalid": 1})
        self.assertEqual([item["url"] for item in state["url_attempts"]], [FIRST, SECOND])
        self.assertEqual(state["url_attempts"][0]["reason"], "request timed out")
        self.assertEqual(state["url_attempts"][1]["status"], "accepted")
        self.assertIn(SECOND, self.prompt(1))
        self.assertNotIn(FIRST, self.prompt(1))

    def test_empty_http_documents_skip_readability_and_try_next_url(self):
        self.search.return_value = {"results": [
            result(FIRST), result(FIRST + "/blank"), result(FIRST + "/comment"),
            result(FIRST + "/doctype"), result(SECOND),
        ]}
        self.get.side_effect = [
            Mock(text=""), Mock(text=" \t\n"), Mock(text="<!-- empty -->"),
            Mock(text="<!DOCTYPE html>"), page(),
        ]
        with self.assertNoLogs("readability", level="ERROR"), self.assertLogs(
            "src.pipelines.pipeline", level="WARNING"
        ) as logs:
            state = run_research_pipeline(TOPIC)
        self.assertEqual(state["source"]["url"], SECOND)
        self.assertEqual(self.get.call_count, 5)
        self.assertEqual(sum("empty response" in msg for msg in logs.output), 4)

    def test_unusable_page_then_success(self):
        for invalid in ("", "Solar energy.", IRRELEVANT, "Could not get any relevant data " + ARTICLE,
                        "Access denied " + ARTICLE, RuntimeError("private-credential")):
            with self.subTest(invalid=invalid), patch("src.tools.tools.scrape_url") as scraper:
                self.script(reply(REPORT), evaluation(9))
                scraper.invoke.side_effect = [invalid, ARTICLE]
                state = run_research_pipeline(TOPIC)
                self.assertEqual(state["source"]["url"], SECOND)
                self.assertEqual(scraper.invoke.call_args_list, [call({"url": FIRST}), call({"url": SECOND})])

    def test_all_fail_before_writing(self):
        blocked = Mock()
        blocked.raise_for_status.side_effect = requests.HTTPError("private-credential")
        self.get.side_effect = [blocked, requests.ConnectionError("private-credential")]
        updates = []
        with self.assertRaisesRegex(PipelineError, "all sources") as failure:
            run_research_pipeline(TOPIC, lambda step, data: updates.append((step, data)))
        self.assertEqual([step for step, _ in updates], [1, 2, 2])
        self.assertEqual([len(data["url_attempts"]) for _, data in updates], [0, 0, 1])
        self.assertEqual(len(failure.exception.partial_state["url_attempts"]), 2)
        self.assertNotIn("private-credential", str(failure.exception.partial_state))
        self.assertEqual(self.get.call_count, 2)
        self.assertEqual(self.model.call_count, 1)

    def test_revision_keeps_evidence_and_addresses_critique(self):
        self.script(reply("First draft"), evaluation(5, unsupported_claims=["A forecast"],
                                                    missing_evidence=["No long-term data."]),
                    reply("Revised draft"), evaluation(8))
        steps = []
        state = run_research_pipeline(TOPIC, lambda step, data: steps.append(step))
        self.assertEqual(steps, [1, 2, 3, 4, 3, 4])
        self.assertEqual((state["report"], state["score"], state["revision_count"]), ("Revised draft", 8, 1))
        self.assertIn("No long-term data.", state["quality_limitation"])
        for text in (ARTICLE, FIRST, "First draft", "A forecast", "Explain the sample", "No long-term data."):
            self.assertIn(text, self.prompt(3))
        self.assertIn("Revised draft", self.prompt(4))
        self.search.assert_called_once()
        self.get.assert_called_once()
        self.assertEqual(self.model.call_count, 5)

    def test_three_low_scores_select_best_report_with_matching_review(self):
        self.script(reply("First"), evaluation(0), reply("Best"), evaluation(6.5, verdict="Best verdict"),
                    reply("Last"), evaluation(4))
        state = run_research_pipeline(TOPIC)
        self.assertEqual([d["score"] for d in state["revision_history"]], [0, 6.5, 4])
        self.assertEqual(state["revision_count"], 2)
        self.assertEqual(state["report"], "Best")
        self.assertEqual(state["score"], 6.5)
        self.assertEqual(state["evaluation"]["verdict"], "Best verdict")
        self.assertIn("Best verdict", state["feedback"])
        self.assertIn("7/10", state["quality_limitation"])
        self.assertEqual(self.model.call_count, 7)
        self.search.assert_called_once()
        self.get.assert_called_once()

    def test_fractional_score_below_cutoff_is_not_displayed_as_passing(self):
        self.script(reply("Initial"), evaluation(6.9999999), reply("Revised"), evaluation(7))
        state = run_research_pipeline(TOPIC)
        self.assertIn("Score: 6.9999999/10", state["revision_history"][0]["feedback"])
        self.assertEqual(state["revision_count"], 1)
        self.assertEqual(state["score"], 7)

    def test_malformed_or_failed_review_cannot_pass(self):
        for bad in (reply("garbage"), reply('{"score":9}'), evaluation(-1), evaluation(11),
                    evaluation(True), evaluation("8"), evaluation(8, strengths="yes"),
                    evaluation(8, verdict=" "), evaluation(float("nan")), TimeoutError()):
            with self.subTest(response=bad):
                self.script(reply(REPORT), bad)
                state = run_research_pipeline(TOPIC)
                self.assertIsNone(state["score"])
                self.assertTrue(state["quality_limitation"])
                self.assertEqual(state["report"], REPORT)
                self.assertEqual(state["revision_count"], 0)

    def test_later_failure_preserves_reviewed_draft(self):
        for responses in ((reply(""),), (RuntimeError(),), (reply("Unrated"), reply("{}"))):
            with self.subTest(responses=responses):
                self.script(reply("Reviewed"), evaluation(6), *responses)
                state = run_research_pipeline(TOPIC)
                self.assertEqual((state["report"], state["score"]), ("Reviewed", 6))
                self.assertTrue(state["quality_limitation"])

    def test_empty_initial_report_skips_critic(self):
        self.script(reply("   "))
        with self.assertRaisesRegex(PipelineError, "empty report"):
            run_research_pipeline(TOPIC)
        self.assertEqual(self.model.call_count, 2)

    def test_cli_shows_selected_report_and_score(self):
        self.get.return_value.text = (
            "<p>AI and the job market in 2026. Employers in several sectors are changing how "
            "they advertise entry-level roles. The survey examined which skills applicants "
            "need to use artificial intelligence tools and how companies provide training.</p>"
        )
        self.script(reply("Job market report"), evaluation(7))
        output = StringIO()
        with redirect_stdout(output):
            runpy.run_path(str(ROOT / "main.py"), run_name="__main__")
        self.assertIn("Job market report", output.getvalue())
        self.assertIn("Score: 7/10", output.getvalue())

    def run_app(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
        self.assertFalse(any('class="fn-working"' in item.value for item in app.markdown))
        app.text_input[0].set_value(TOPIC)
        next(b for b in app.button if b.label == "Run research").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(any('class="fn-working"' in item.value for item in app.markdown))
        return app

    def test_research_bot_matches_stage_and_revision(self):
        from app import show_activity

        slot = Mock()
        for step, tool in enumerate(("fn-lens", "fn-scan", "fn-pencil", "fn-check"), 1):
            show_activity(slot, step)
            markup = slot.markdown.call_args.args[0]
            self.assertIn('role="status"', markup)
            self.assertIn('class="fn-bot"', markup)
            self.assertIn(tool, markup)
            self.assertNotIn("Revision", markup)
        for step in (3, 4):
            show_activity(slot, step, revision=2)
            self.assertIn("Revision 2", slot.markdown.call_args.args[0])

    def test_streamlit_failed_search_shows_safe_quota_guidance(self):
        self.search.side_effect = RuntimeError("429 quota private-credential")
        app = self.run_app()
        self.assertIn("API limit reached", app.error[0].value)
        self.assertNotIn("private-credential", app.error[0].value)
        self.assertFalse(app.session_state["history"])
        self.assertFalse(app.get("download_button"))
        self.assertEqual(app.expander[0].label, "Run details")
        self.assertFalse(app.expander[0].proto.expanded)
        self.assertIn("Critic skipped", app.expander[0].caption[0].value)

    def test_run_details_pair_fallback_and_scores_with_actual_draft_changes(self):
        self.get.side_effect = [requests.Timeout("private-credential"), page()]
        self.script(reply("Battery costs fell. The study is regional."), evaluation(5),
                    reply("Battery costs were not reported. The study is regional."), evaluation(8))
        app = self.run_app()
        actions = next(c for c in app.get("flex_container") if c.key == "report_actions")
        self.assertEqual([item.label for item in actions.children.values()], ["Download report", "Run details"])
        panel = actions.expander[0]
        self.assertFalse(panel.proto.expanded)
        self.assertEqual(panel.caption[0].value, "1 URL fallback · Critic 5/10 → 8/10")
        lines = "\n".join(item.value for item in panel.markdown)
        self.assertIn("request timed out", lines)
        self.assertIn("URL 2 · Fallback 1", lines)
        self.assertIn("Revision 1 · 8/10**  :green-badge[Selected]", lines)
        self.assertEqual(panel.code[0].value, "- Battery costs fell.\n+ Battery costs were not reported.")
        self.assertEqual(self.get.call_count, 2)
        self.assertEqual(self.model.call_count, 5)
        self.search.assert_called_once()

    def test_failed_reader_keeps_partial_details_and_no_critic_score(self):
        blocked = Mock()
        blocked.raise_for_status.side_effect = requests.HTTPError(
            "secret-token", response=Mock(status_code=403)
        )
        self.get.side_effect = [blocked, Mock(text="")]
        app = self.run_app()
        panel = app.expander[0]
        self.assertIn("Critic skipped", panel.caption[0].value)
        self.assertNotIn("/10", panel.caption[0].value)
        rows = "\n".join(item.value for item in panel.markdown)
        self.assertIn("HTTP 403", rows)
        self.assertIn("empty response", rows)
        self.assertNotIn("secret-token", rows)
        self.assertFalse(app.session_state["current"]["data"]["revision_history"])
        self.assertEqual(self.model.call_count, 1)
        self.get.side_effect = [page()]
        self.script(reply(REPORT), evaluation(8))
        next(b for b in app.button if b.label == "Run research").click().run()
        self.assertFalse(app.exception)
        self.assertIn("8/10", app.expander[0].caption[0].value)
        self.assertTrue(any("HTTP 403" in item.value for item in app.expander[0].text))

    def test_run_details_distinguish_invalid_review_from_writer_failure(self):
        self.script(reply("Earlier"), evaluation(0), reply("Next"), reply("invalid"))
        app = self.run_app()
        self.assertIn("0/10 → No score", app.expander[0].caption[0].value)
        self.assertTrue(any("invalid or incomplete" in item.value for item in app.expander[0].text))
        self.assertEqual(app.session_state["current"]["data"]["selected_revision"], 0)
        self.script(reply("Draft"), evaluation(4), RuntimeError("private-credential"))
        app = self.run_app()
        self.assertIn("4/10", app.expander[0].caption[0].value)
        self.assertTrue(any("Writer failed" in item.value for item in app.expander[0].markdown))
        self.assertNotIn("private-credential", str(app.session_state["current"]))

    def test_repeat_topic_compares_sources_and_scores_without_another_search(self):
        app = self.run_app()
        new_page = Mock(text=f"<article>{ARTICLE} New evidence about storage capacity.</article>")
        self.get.side_effect = [requests.Timeout(), new_page]
        self.script(reply("A newer report."), evaluation(9))
        app.text_input[0].set_value(TOPIC.upper())
        next(b for b in app.button if b.label == "Run research").click().run()
        self.assertFalse(app.exception)
        panel = app.expander[0]
        self.assertTrue(any("7/10 → 9/10" in item.value for item in panel.caption))
        self.assertTrue(any("Source changed" in item.value for item in panel.text))
        self.assertIn("+ New evidence about storage capacity.", panel.code[0].value)
        self.assertIn("+ A newer report.", panel.code[1].value)
        app.button(key="past_1").click().run()
        self.assertNotIn("fallback", app.expander[0].caption[0].value)
        self.assertFalse(app.expander[0].code)
        app.button(key="past_0").click().run()
        self.assertIn("fallback", app.expander[0].caption[0].value)
        self.assertEqual(self.search.call_count, 2)
        self.assertEqual(self.model.call_count, 6)

    def test_streamlit_existing_report_and_download_hide_links(self):
        from app import display_results

        record = {"topic": TOPIC, "data": {
            "report": f"Growth [{FIRST}].\n\n## Sources\n- Study — {FIRST}",
            "source": result(FIRST),
            "quality_limitation": f"Missing survey [{SECOND}].",
        }}
        with patch("app.st") as ui:
            ui.tabs.return_value = [ui.container.return_value]
            display_results(record)
        expected = "Growth.\n\n## Sources\n- Study"
        ui.markdown.assert_called_once_with(expected)
        self.assertEqual(ui.download_button.call_args.args[1],
                         expected + "\n\n**Quality limitation** — Missing survey.")
        self.assertEqual(record["data"]["source"]["url"], FIRST)

    def test_evidence_warning_only_inside_run_details(self):
        gap = "Missing state-level data."
        self.script(reply(REPORT), evaluation(5, missing_evidence=[gap]),
                    reply(REPORT), evaluation(9, missing_evidence=[gap]))
        app = self.run_app()
        panel = app.expander[0]
        self.assertEqual(len(app.warning), 1)
        self.assertEqual(len(panel.warning), 1)
        self.assertEqual(panel.warning[0].value, f"Evidence gaps flagged during review — {gap}")
        self.assertFalse(any(gap in item.value for item in panel.text))

    def test_streamlit_low_score_shows_warning_and_best_draft(self):
        self.script(reply("First"), evaluation(6), reply("Second"), evaluation(3),
                    reply("Last"), evaluation(4))
        app = self.run_app()
        self.assertIn("7/10", app.expander[0].warning[0].value)
        self.assertEqual(app.session_state["current"]["data"]["report"], "First")
        self.assertIn("6/10 → 3/10 → 4/10", app.expander[0].caption[0].value)
        selected = [m.value for m in app.expander[0].markdown if "[Selected]" in m.value]
        self.assertEqual(len(selected), 1)
        self.assertIn("Initial draft · 6/10", selected[0])
        self.assertEqual(len(app.get("download_button")), 1)

    def test_streamlit_report_history_download_and_theme(self):
        self.script(reply("First"), evaluation(4), reply(REPORT), evaluation(9))
        app = self.run_app()
        self.assertFalse(app.error)
        self.assertFalse(app.warning)
        self.assertEqual([tab.label for tab in app.tabs],
                         ["Report", "Critic feedback", "Search results", "Article text"])
        self.assertEqual(app.session_state["current"]["data"]["report"], REPORT)
        self.assertEqual(len(app.get("download_button")), 1)
        self.assertEqual(len(app.session_state["history"]), 1)
        app.button(key="fn_light").click().run()
        self.assertTrue(app.session_state["dark_mode"])
        next(b for b in app.button if b.label == "New research").click().run()
        app.button(key="past_0").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["current"]["data"]["score"], 9)
        self.assertEqual(self.model.call_count, 5)
        self.search.assert_called_once()
        self.get.assert_called_once()
