"""Run from the directory containing src/ and .env with python -m streamlit run app.py."""
import re
from difflib import unified_diff
from pathlib import Path
from textwrap import shorten
from urllib.parse import urlsplit

import streamlit as st
from dotenv import load_dotenv

from src.pipelines.pipeline import MIN_SCORE, PipelineError, format_report, run_research_pipeline, without_links

load_dotenv(Path(__file__).resolve().with_name(".env"))


# Presentation. Only static artwork and trusted labels are inserted into HTML.
STYLE = """
<style>
:root {
 --fn-mode:light;
 --fn-page:#f8f9f5;
 --fn-ink:#192e2c;
 --fn-heading:#173c33;
 --fn-muted:#52655e;
 --fn-soft:#62736c;
 --fn-border:#d8e0d9;
 --fn-field:#f8faf7;
 --fn-surface:#ffffff;
 --fn-action:#11654f;
 --fn-action-ink:#ffffff;
 --fn-action-hover:#084934;
 --fn-accent:#116854;
 --fn-hover:#ecf5ef;
 --fn-edge:#7caa97;
 --fn-pill:#365b50;
 --fn-stage:#ffffffb5;
 --fn-green-bg:#e3f3e9;
 --fn-green:#146953;
 --fn-blue-bg:#e6effb;
 --fn-blue:#416b96;
 --fn-gold-bg:#fbefd7;
 --fn-gold:#966219;
 --fn-violet-bg:#eee8fd;
 --fn-violet:#744e9a;
 --fn-error-bg:#fff5ee;
 --fn-error:#9b3b29;
 --fn-warning-bg:#fff6de;
 --fn-warning:#684109;
}
/* The button's key identifies the current mode across Streamlit reruns. */
:root:has(.st-key-fn_dark) {
 --fn-mode:dark;
 --fn-page:#0e1918;
 --fn-ink:#e8f3ef;
 --fn-heading:#f0f8f5;
 --fn-muted:#b1c7bd;
 --fn-soft:#a6bfb5;
 --fn-border:#324a43;
 --fn-field:#101e1b;
 --fn-surface:#172724;
 --fn-action:#87e1bc;
 --fn-action-ink:#0c3428;
 --fn-action-hover:#a9efd2;
 --fn-accent:#88e4bf;
 --fn-hover:#28433c;
 --fn-edge:#7bcbae;
 --fn-pill:#c4e5d9;
 --fn-stage:#172724;
 --fn-green-bg:#203f34;
 --fn-green:#85e8be;
 --fn-blue-bg:#20394e;
 --fn-blue:#a6d3ff;
 --fn-gold-bg:#463721;
 --fn-gold:#f4c879;
 --fn-violet-bg:#39304c;
 --fn-violet:#d6bbff;
 --fn-error-bg:#402b2a;
 --fn-error:#ffc7b7;
 --fn-warning-bg:#3e341e;
 --fn-warning:#ffe4a5;
}
[data-testid="stAppViewContainer"], .stApp {background:var(--fn-page);color:var(--fn-ink);color-scheme:var(--fn-mode)}
header[data-testid="stHeader"] {background:transparent;height:0;visibility:hidden}
.stMainBlockContainer {max-width:1080px;padding:2rem 3rem 4rem}
[data-testid="stMain"] {font-family:Arial,sans-serif}
.stApp p,.stApp label,.stApp h2,.stApp h3,.stApp h4 {color:var(--fn-ink)}
.topic-notice {
 position:fixed;z-index:10000;bottom:24px;left:50%;transform:translateX(-50%);
 width:max-content;max-width:90vw;padding:14px 20px;border-radius:14px;
 background:var(--fn-warning-bg);color:var(--fn-warning);border:1px solid #dfbb6b;
 box-shadow:0 6px 24px #2923111f;font:600 15px/1.4 Arial,sans-serif;
 pointer-events:none;animation:topic-fade 3s ease forwards}
@keyframes topic-fade {
 0% {opacity:0} 6%,82% {opacity:1} 100% {opacity:0;visibility:hidden}
}
.wordmark {display:flex;align-items:center;gap:10px;color:var(--fn-heading);
 font: bold 27px Georgia,serif;letter-spacing:-1px;height:42px;transform:translateY(-6px)}
.wordmark span {font: 500 13px Arial,sans-serif;letter-spacing:0;color:var(--fn-soft);
 border-left:1px solid var(--fn-border);margin-left:9px;padding-left:18px}
.hero {display:flex;align-items:center;justify-content:space-between;
 margin:1px 0 4px;border-top:1px solid var(--fn-border);padding:28px 0 8px}
.hero h1 {font:normal clamp(40px,5vw,63px)/1.03 Georgia,serif;letter-spacing:-2.4px;
 color:var(--fn-heading);margin:0;padding:0 0 16px}
.hero i {color:var(--fn-accent)}
.hero p {font: 16px/1.55 Arial,sans-serif;color:var(--fn-muted);margin:0;max-width:465px}
.hero svg {width:36%;max-width:355px;height:auto}
.fn-working {display:flex;align-items:center;justify-content:space-between;gap:12px;
 margin:1px 0 4px;border-top:1px solid var(--fn-border);padding:28px 0 8px}
.fn-working strong {display:block;font:normal clamp(32px,4.1vw,52px)/1.1 Georgia,serif;
 letter-spacing:-1.6px;color:var(--fn-heading)}
.fn-working i {color:var(--fn-accent)}
.fn-working small {display:block;margin-top:12px;color:var(--fn-muted);font:16px/1.45 Arial,sans-serif}
.fn-working svg {width:36%;max-width:355px;height:auto;flex:none}
.fn-dots {display:inline-flex;gap:.085em;margin-left:.09em;color:var(--fn-accent)}
.fn-dots b {width:.085em;height:.085em;border-radius:50%;background:currentColor;
 animation:fn-hop 1.5s ease-in-out infinite}
.fn-dots b:nth-child(2) {animation-delay:.16s}
.fn-dots b:nth-child(3) {animation-delay:.32s}
.fn-bot {animation:fn-hover 3s ease-in-out infinite}
.fn-eyes,.fn-spark,.fn-tool {transform-box:fill-box;transform-origin:center}
.fn-eyes {animation:fn-blink 4.4s ease-in-out infinite}
.fn-spark {animation:fn-glow 2.3s ease-in-out infinite alternate}
.fn-lens {animation:fn-search 3s ease-in-out infinite}
.fn-scan {animation:fn-read 2.5s ease-in-out infinite}
.fn-pencil {transform-origin:left bottom;animation:fn-write 1.9s ease-in-out infinite}
.fn-check {stroke-dasharray:40;animation:fn-check 2.4s ease-in-out infinite}
@keyframes fn-hop {0%,45%,100% {transform:none} 22% {transform:translateY(-.14em)}}
@keyframes fn-hover {50% {transform:translateY(-6px)}}
@keyframes fn-blink {0%,43%,49%,100% {transform:scaleY(1)} 46% {transform:scaleY(.08)}}
@keyframes fn-glow {from {opacity:.45;transform:scale(.8)} to {opacity:1;transform:scale(1.08)}}
@keyframes fn-search {50% {transform:translate(-34px,6px) rotate(-12deg)}}
@keyframes fn-read {50% {transform:translateY(20px)}}
@keyframes fn-write {25% {transform:translate(9px,-4px) rotate(6deg)}
 50% {transform:translate(17px,0)} 75% {transform:translate(26px,-7px) rotate(7deg)}}
@keyframes fn-check {0%,12% {stroke-dashoffset:40} 50%,90% {stroke-dashoffset:0} 100% {stroke-dashoffset:-40}}
@media (prefers-reduced-motion:reduce) {
 .fn-working * {animation:none!important}
}
[data-testid="stForm"] {border:1px solid var(--fn-border);background:var(--fn-surface);border-radius:20px;
 box-shadow:0 6px 24px #1b392c09;padding:24px 26px}
[data-testid="stForm"] [data-testid="stTextInputRootElement"] {background:var(--fn-field);
 border:1px solid var(--fn-border);border-radius:12px;min-height:54px}
[data-testid="stForm"] [data-testid="stTextInputRootElement"]:focus-within {border-color:#14644f;box-shadow:0 0 0 2px var(--fn-green-bg)}
.stTextInput input {color:var(--fn-heading)!important;-webkit-text-fill-color:var(--fn-heading);font-size:16px}
.stTextInput input::placeholder {color:var(--fn-muted);-webkit-text-fill-color:var(--fn-muted);opacity:1}
.stApp button[kind="primaryFormSubmit"], .stApp [data-testid="stForm"] button {
 background:var(--fn-action);color:var(--fn-action-ink);border:none;border-radius:12px;min-height:54px;font-weight:600}
.stApp [data-testid="stForm"] button:hover {background:var(--fn-action-hover)}
.stApp [data-testid="stForm"] button p {color:var(--fn-action-ink);font-weight:600}
.stApp button[kind="secondary"], .stApp [data-testid="stPopover"] button {
 background:transparent;border:1px solid var(--fn-border);border-radius:12px;color:var(--fn-pill)}
.stApp button[kind="secondary"]:hover,.stApp [data-testid="stPopover"] button:hover {
 background:var(--fn-hover);border-color:var(--fn-edge)}
.st-key-examples button[kind="secondary"] {border-radius:30px;min-height:32px;padding:4px 14px}
.st-key-examples button p {font-size:13px;color:var(--fn-pill)}
.st-key-examples {padding-top:0}
.kicker {display:flex;align-items:center;height:32px;font:13px Arial;color:var(--fn-soft);margin-right:4px;transform:translateY(-6px)}
.label {font:600 14px Arial;color:var(--fn-heading);margin-bottom:9px}
.section {margin:24px 0 18px;display:flex;justify-content:space-between;align-items:center}
.section b {font: 24px Georgia,serif;color:var(--fn-heading);letter-spacing:-.6px}
.section span {font:13px Arial;color:var(--fn-muted)}
.steps {display:grid;grid-template-columns:repeat(4,1fr);gap:14px}
.stage {padding:19px 18px 22px;border:1px solid var(--fn-border);border-radius:16px;
 background:var(--fn-stage);position:relative}
.stage strong {display:block;font:600 16px Arial;margin:18px 0 6px;color:var(--fn-heading)}
.stage small {font:14px/1.35 Arial;color:var(--fn-muted)}
.stage .n {position:absolute;right:18px;top:21px;font:13px monospace;color:var(--fn-muted)}
.stage .ico {display:grid;place-items:center;width:40px;height:40px;border-radius:12px;
 background:var(--fn-green-bg);color:var(--fn-green)}
.stage:nth-child(2) .ico {background:var(--fn-blue-bg);color:var(--fn-blue)}
.stage:nth-child(3) .ico {background:var(--fn-gold-bg);color:var(--fn-gold)}
.stage:nth-child(4) .ico {background:var(--fn-violet-bg);color:var(--fn-violet)}
.stage.active {background:var(--fn-green-bg);border-color:#1d8062;box-shadow:inset 0 -3px #1d8062}
.stage.active .n {color:var(--fn-green)}.stage.done .n {color:var(--fn-green);font:bold 18px Arial}
.stage.failed {border-color:#bf5a44;background:var(--fn-error-bg)}
.stApp [data-baseweb="tab"] {color:var(--fn-pill)}
.stApp [data-baseweb="tab-highlight"],.stApp [data-baseweb="tab-highlight"] div {background:var(--fn-action)!important}
.stApp [data-testid="stTabs"] {margin-top:8px}
.stApp [data-testid="stMarkdownContainer"] li {color:var(--fn-ink)}
/* Keep source panels readable in either workspace theme.
   Streamlit can set text colors on nested elements inside st.text. */
.stApp :is(.st-key-search_results, .st-key-scraped_content) {
 background:var(--fn-surface)!important;border:1px solid var(--fn-border)!important;border-radius:14px;
 color-scheme:var(--fn-mode);scrollbar-color:#859e93 var(--fn-field)}
.stApp :is(.st-key-search_results, .st-key-scraped_content) * {
 color:var(--fn-ink)!important;-webkit-text-fill-color:currentColor!important;
 overflow-wrap:anywhere;line-height:1.65}
.stApp :is(.st-key-search_results, .st-key-scraped_content) :is(pre,code) {
 background:var(--fn-field)!important;white-space:pre-wrap;font-size:15px}
.stApp .st-key-scraped_content [data-testid="stText"] * {
 font:16px/1.7 Arial,sans-serif;white-space:pre-wrap}
.stApp .st-key-search_results :is(a,a *) {color:var(--fn-accent)!important;text-decoration:underline}
.stApp .st-key-search_results ol>li {margin-bottom:1em}
.stApp [data-testid="stAlert"] p {color:inherit}
.stApp [data-testid="stCaptionContainer"] p {color:var(--fn-soft)}
.st-key-run_details details {border-color:var(--fn-border);background:var(--fn-surface);border-radius:12px}
.st-key-run_details details:not([open]) {width:fit-content}
.st-key-report_actions [data-testid="stDownloadButton"] button {min-height:40px}
/* Match the expander header to Fieldnotes even when Streamlit uses the opposite theme. */
.stApp .st-key-run_details summary {background:var(--fn-surface);min-height:38px;padding:6px 12px}
.stApp .st-key-run_details details[open] > summary,
.stApp .st-key-run_details summary:is(:hover,:focus-visible,:active) {background:var(--fn-hover)}
.stApp .st-key-run_details summary:focus-visible {box-shadow:inset 0 0 0 2px var(--fn-accent)}
.stApp .st-key-run_details summary,
.stApp .st-key-run_details summary * {
 color:var(--fn-heading)!important;-webkit-text-fill-color:currentColor}
.stApp .st-key-run_details summary p {font-weight:600}
/* Streamlit sets its own color on the inner text span and dims the caption wrapper. */
.stApp .st-key-run_details [data-testid="stText"],
.stApp .st-key-run_details [data-testid="stText"] * {
 color:var(--fn-ink)!important;-webkit-text-fill-color:currentColor;
 white-space:pre-wrap;overflow-wrap:anywhere;font:15px/1.55 Arial,sans-serif}
.stApp .st-key-run_details [data-testid="stCaptionContainer"] {opacity:1}
.stApp .st-key-run_details [data-testid="stCaptionContainer"],
.stApp .st-key-run_details [data-testid="stCaptionContainer"] * {
 color:var(--fn-muted)!important;-webkit-text-fill-color:currentColor}
.st-key-run_details hr {margin:.4rem 0;border-color:var(--fn-border)}
.stApp [data-testid="stMarkdownContainer"] a {color:var(--fn-accent)}
.stApp [data-testid="stMarkdownContainer"] {overflow-wrap:anywhere}
.stApp [data-testid="stTab"] {padding-top:12px}

.stApp [data-testid="stTextInputRootElement"] > div,
.stApp [data-testid="stTextInputRootElement"] input {
 background:var(--fn-field);caret-color:var(--fn-ink)}
.stApp [data-testid="stMarkdownContainer"] :is(h1,h2,h3,h4,h5,h6,ul,ol,table,td,th,blockquote),
.stApp [data-testid="stHeading"] :is(h1,h2,h3,h4,h5,h6) {color:var(--fn-ink)}
.stApp [data-testid="stMarkdownContainer"] :is(th,td) {border-color:var(--fn-border)}
.stApp [data-testid="stMarkdownContainer"] :is(th,code) {
 background:var(--fn-hover);color:var(--fn-ink)}
.stApp [data-testid="stTabs"] [aria-selected="true"] p {color:var(--fn-accent);font-weight:600}
.stApp [data-testid="stAlert"] [role="alert"] {background:var(--fn-error-bg);color:var(--fn-error)}
.stApp [data-testid="stAlert"] [role="alert"] p {color:var(--fn-error)}
.stApp [data-testid="stDownloadButton"] button,
[data-testid="stPopoverBody"] button {
 background:var(--fn-surface);border:1px solid var(--fn-border);color:var(--fn-ink)}
[data-testid="stPopoverBody"], [data-testid="stPopoverBody"] p {
 color:var(--fn-ink);background-color:var(--fn-surface)}
[data-testid="stPopoverBody"] button:hover, .stApp [data-testid="stDownloadButton"] button:hover {
 background:var(--fn-hover);border-color:var(--fn-edge)}
[data-testid="stPopoverBody"] button p {background:transparent}
.st-key-header_controls {gap:10px!important}
.stApp :is(.st-key-fn_light,.st-key-fn_dark) button {
 min-width:90px;background:var(--fn-surface);color:var(--fn-accent)}
.stApp :is(.st-key-fn_light,.st-key-fn_dark) button p {color:var(--fn-accent)}
:root:has(.st-key-fn_dark) .hero svg circle[fill="#e1eee3"] {fill:#234238}
:root:has(.st-key-fn_dark) .hero svg ellipse {fill:#284139}
:root:has(.st-key-fn_dark) .hero svg pattern circle {fill:#598675}
@media(max-width:440px){
 .st-key-topbar,.st-key-header_controls {gap:5px!important}
 .stApp :is(.st-key-fn_light,.st-key-fn_dark) button {min-width:0;padding:5px 8px}
 .st-key-header_controls [data-testid="stPopover"] button {padding:5px 7px}
}
@media(max-width:750px){
 .stMainBlockContainer {padding:1.4rem 1rem 3rem}
 .hero svg,.wordmark span {display:none}
 .fn-working {padding:16px 0 4px;gap:6px}
 .fn-working strong {font-size:clamp(24px,5vw,34px);letter-spacing:-.8px}
 .fn-working small {font-size:14px;margin-top:8px}
 .fn-working svg {width:40%}
 .hero h1 {letter-spacing:-1.6px}.hero {padding:26px 0 10px}
 [data-testid="stForm"] {padding:18px}
 .steps {grid-template-columns:repeat(2,1fr);gap:10px}
 .stage {padding:14px}.stage strong{margin-top:12px}
 .wordmark {font-size:22px;gap:5px}
 .section b{font-size:21px}
 .section span {font-size:12px}
}
</style>
"""

LOGO = """
<div class="wordmark">
<svg width="34" height="36" viewBox="0 0 34 36" fill="none">
<rect x="1" y="1" width="32" height="34" rx="9" fill="#11654f"/>
<path d="M8 10l9 3 9-3v15l-9 3-9-3Z" fill="#f8faf4"/>
<path d="M17 13v15" stroke="#11654f" stroke-width="1.6"/>
<circle cx="17" cy="8" r="2.5" fill="#ffd67b"/></svg>
Fieldnotes<span>Research workspace</span></div>
"""

HERO = """
<div class="hero"><div>
<h1>What are you<br><i>researching?</i></h1>
<p>Explore web sources, draft a research report and get AI feedback on its strengths and gaps.</p>
</div>
<svg viewBox="0 0 350 210" fill="none" aria-hidden="true">
<defs><pattern id="dots" width="9" height="9" patternUnits="userSpaceOnUse">
<circle cx="2" cy="2" r="1" fill="#8bb7a4"/></pattern></defs>
<circle cx="190" cy="107" r="93" fill="#e1eee3"/>
<path d="M37 101a63 63 0 0 1 126 0v59H37Z" fill="url(#dots)"/>
<path d="M67 103C-59 214 336 148 324 55Q316 28 261 45" stroke="#639783" stroke-dasharray="4 5"/>
<ellipse cx="194" cy="184" rx="123" ry="9" fill="#d9e7df"/>
<g stroke="#194e41" stroke-width="2.2" stroke-linejoin="round">
<g transform="rotate(-12 155 110)"><rect x="89" y="41" width="130" height="135" rx="6" fill="#589b82"/>
<rect x="96" y="35" width="130" height="135" rx="6" fill="#c3e5ce"/></g>
<g transform="rotate(8 182 100)"><path d="M122 29Q122 23 128 23H220L248 51V167Q248 173 242 173H128Q122 173 122 167Z" fill="#fffef7"/>
<path d="M220 23V51H248" fill="#b7dec9"/>
<path d="M139 48h59" stroke-width="6"/><path d="M139 66h88M139 77h75M139 88h88M139 99h55M139 148h76" stroke="#86a79b"/>
<path d="M139 136l17-13 13 5 24-20" stroke-width="3.5" stroke="#d79436"/></g>
<g transform="rotate(-4 235 114)"><path d="M262 137l42 39q7 9-6 14l-43-42" fill="#176951" stroke-width="3"/>
<circle cx="230" cy="111" r="47" fill="#74b298" stroke-width="3"/>
<circle cx="230" cy="111" r="39" fill="#f7fcf7"/>
<path d="M203 104l52 10m-53 3 40 8m-29-33 36 7" stroke="#609584" stroke-width="4"/>
<path d="M246 138q13-7 14-20" stroke="#badacb" stroke-width="4"/></g></g>
<path d="M62 26Q64 45 81 46Q64 48 62 66Q59 48 43 46Q59 45 62 26M293 23Q294 36 307 37Q294 38 293 51Q292 38 279 37Q292 36 293 23" fill="#e5a83e"/>
<circle cx="44" cy="152" r="5" fill="#176951"/><circle cx="317" cy="118" r="4" fill="#75b69b"/>
</svg></div>
"""

# The browser animates the illustration while the pipeline waits for each response.
BOT = """
<svg viewBox="0 0 350 210" fill="none" aria-hidden="true" stroke-linecap="round" stroke-linejoin="round">
<circle cx="178" cy="106" r="95" fill="var(--fn-green-bg)"/>
<ellipse cx="174" cy="191" rx="113" ry="8" fill="var(--fn-border)"/>
<path d="M71 127C-45 82 168 9 293 61S236 196 70 158" stroke="var(--fn-edge)" stroke-dasharray="4 6" stroke-width="1.6"/>
<path class="fn-spark" d="M67 48q2 15 15 16-13 2-15 16-2-14-15-16 13-1 15-16M284 24q1 10 10 11-9 2-10 11-1-9-10-11 9-1 10-11" fill="#e5a83e"/>
<circle cx="43" cy="129" r="4" fill="var(--fn-edge)"/><circle cx="306" cy="94" r="4" fill="#70ae96"/>
<g stroke="#184c40" stroke-width="2.6">
<g class="fn-bot">
<path d="M132 161v-22q0-23 23-23h44q23 0 23 23v22" fill="#8fc6ab"/>
<path d="M176 49V29"/><circle cx="176" cy="25" r="8" fill="#ffcf68"/>
<rect x="98" y="74" width="156" height="32" rx="12" fill="#559a7f"/>
<rect x="110" y="42" width="132" height="87" rx="34" fill="#a1d2b5"/>
<rect x="110" y="42" width="132" height="79" rx="34" fill="#fffef4"/>
<rect x="122" y="57" width="108" height="56" rx="23" fill="#164f43"/>
<path d="M134 73q4-8 14-8h12" stroke="#508679" stroke-width="3"/>
<g class="fn-eyes" fill="#c1f6d5" stroke="none">
<rect x="146" y="77" width="10" height="17" rx="5"/><rect x="196" y="77" width="10" height="17" rx="5"/>
</g>
<path d="M169 93q7 8 14 0" stroke="#c1f6d5" stroke-width="3"/>
<path d="M140 98h6m60 0h6" stroke="#ffc885" stroke-width="3.5"/>
</g>
<path d="M91 137q49-9 85 9 36-18 85-9l11 46q-48-4-96 11-48-15-96-11Z" fill="#33816b"/>
<path d="M99 127q43-3 77 18 34-21 77-18l8 49q-42-3-85 13-43-16-85-13Z" fill="#fffdf1"/>
<path d="M176 146v42"/>
<path d="M112 139q28 0 52 12m-54-2q28 0 54 12m-56-2q22 0 40 7m40-15q25-12 52-12m-52 22q25-12 54-12m-54 22q19-9 37-10" stroke="#8db3a1" stroke-width="3"/>
<path d="M120 176v19l6-5 6 6v-19" fill="#ffcf68" stroke-width="1.8"/>
<rect x="80" y="144" width="26" height="23" rx="10" fill="#fffef4" transform="rotate(14 93 155)"/>
<rect x="246" y="144" width="26" height="23" rx="10" fill="#fffef4" transform="rotate(-14 259 155)"/>
{tool}
</g></svg>
"""

ACTIVITIES = {
    1: ("Searching the <i>web</i>", "Looking for relevant sources.",
        '<g class="fn-tool fn-lens"><path d="M247 144l25 24" stroke-width="12"/>'
        '<path d="M247 144l25 24" stroke="#eab653" stroke-width="7"/>'
        '<circle cx="227" cy="124" r="28" fill="#7dc3ab"/>'
        '<circle cx="227" cy="124" r="22" fill="#e7f9ee" fill-opacity=".84"/>'
        '<path d="M214 119q3-8 12-9" stroke="white" stroke-width="4"/></g>'),
    2: ("Reading <i>sources</i>", "Checking the article for relevant evidence.",
        '<path class="fn-scan" d="M111 139q28 0 53 12" stroke="#f1b338" stroke-width="6" opacity=".8"/>'),
    3: ("Writing your <i>report</i>", "Turning the evidence into key findings.",
        '<g class="fn-tool fn-pencil"><path d="M197 163l4-17 43-53q6-6 12 0t0 10l-43 53Z" fill="#ffcf68"/>'
        '<path d="M201 146l12 10-16 7Z" fill="#fff4d8"/><path d="M239 100l12 10"/></g>'),
    4: ("Reviewing the <i>draft</i>", "Checking claims against the source.",
        '<circle cx="240" cy="134" r="25" fill="#21775e"/>'
        '<path class="fn-check" d="M227 134l9 9 17-19" stroke="#fffef4" stroke-width="5"/>'),
}


def show_activity(slot, step, revision=0):
    title, detail, tool = ACTIVITIES[step]
    if revision and step in (3, 4):
        title = "Revising your <i>report</i>" if step == 3 else "Reviewing the <i>changes</i>"
        action = "Applying feedback" if step == 3 else "Checking the revised draft"
        detail = f"Revision {revision} · {action}"
    slot.markdown(
        f'<div class="fn-working" role="status" aria-live="polite"><div><strong>{title}'
        '<span class="fn-dots" aria-hidden="true"><b></b><b></b><b></b></span></strong>'
        f'<small>{detail}</small></div>{BOT.format(tool=tool)}</div>',
        unsafe_allow_html=True,
    )


STAGES = [
    ("Search", "Find relevant sources", '<circle cx="10" cy="10" r="7"/><path d="m15 15 6 6"/>'),
    ("Read", "Extract article text", '<path d="M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5Q17 3 12 6v14"/>'),
    ("Write", "Draft the report", '<path d="m4 16 13-13 4 4-13 13-5 1ZM14 6l4 4M13 21h8"/>'),
    ("Review", "Evaluate the draft", '<path d="m3 12 6 6L21 6M3 6l3 3M15 18l6-6"/>'),
]


def show_steps(slot, step=0, failed=False):
    label = "4 steps" if step == 0 else "Complete" if step == 5 else f"Step {step} of 4"
    cards = ""
    for number, (title, description, path) in enumerate(STAGES, 1):
        status, badge = "", f"0{number}"
        if number < step:
            status, badge = "done", "✓"
        elif number == step:
            status, badge = ("failed", "Failed") if failed else ("active", "Running")
        cards += (
            f'<div class="stage {status}"><span class="n">{badge}</span><div class="ico">'
            '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round">{path}</svg>'
            f'</div><strong>{title}</strong><small>{description}</small></div>'
        )
    slot.markdown(
        f'<div class="section"><b>Research workflow</b><span>{label}</span></div>'
        f'<div class="steps" aria-live="polite">{cards}</div>', unsafe_allow_html=True,
    )


def pick_topic(value):
    # A new form discards any unsent edits from the previous selection.
    st.session_state.topic_version += 1
    st.session_state.topic_seed = value
    st.session_state.current = None


def open_report(index):
    record = st.session_state.history[index]
    pick_topic(record["topic"])
    st.session_state.current = record


def error_message(error):
    # Never render full API exceptions. They may contain credentials or private prompts.
    if isinstance(error, PipelineError):
        return str(error)
    if isinstance(error, ModuleNotFoundError):
        if (error.name or "").split(".")[0] == "src":
            return "Place app.py beside your project's src folder and check the module names."
        return f"Missing module {error.name}. Install the project dependencies in this Python environment."
    if isinstance(error, ImportError):
        return "Check your LangChain versions and the imports in src/agents/agents.py."
    return f"{type(error).__name__}. Check the agent and tool configuration for this step."


def score_label(score):
    return "No score" if score is None else str(score).removesuffix(".0") + "/10"


def show_changes(label, before, after):
    """Compare the actual text, without asking a model to infer new facts."""
    def sentences(text):
        return [s.strip() for s in re.split(r"\n+|(?<=[.!?])\s+", text) if s.strip()]

    diff = unified_diff(sentences(before), sentences(after), n=0, lineterm="")
    changes = "\n".join(f"{line[0]} {line[1:]}" for line in list(diff)[2:] if line.startswith(("+", "-")))
    if not changes:
        st.caption(f"{label} · No text changes")
        return
    st.caption(f"{label} · − Previous wording   + New wording")
    st.code(changes, language="diff", wrap_lines=True,
            height=210 if len(changes) > 650 or changes.count("\n") > 6 else "content")


def source_label(source):
    # Keep the report link-free. URL numbers match the Search results tab.
    parts = urlsplit(source["url"])
    return f"{source['title']} · {parts.hostname}{parts.path}"


def show_source_attempts(data):
    attempts = data["url_attempts"]
    st.markdown("**Source attempts**")
    if data.get("direct_search"):
        st.caption("The search agent skipped the tool. Fieldnotes called Tavily directly.")
    skipped = data.get("skipped_urls", {})
    if any(skipped.values()):
        st.caption(f"Skipped before reading · {skipped['invalid']} invalid · {skipped['duplicate']} duplicate")
    if not attempts:
        st.caption("No URLs reached the reader.")
    for index, attempt in enumerate(attempts, 1):
        label = f"URL {index}" + (f" · Fallback {index - 1}" if index > 1 else "")
        if attempt["status"] == "accepted":
            status = f":green-badge[Used] · {attempt['characters']:,} characters"
        else:
            status = f":orange-badge[Rejected] · {attempt['reason']}"
        st.markdown(f"**{label}**  {status}")
        st.text(source_label(attempt))
    if len(attempts) > 1 and data.get("scraped_content"):
        st.caption("From the selected article")
        st.text(shorten(without_links(data["scraped_content"]), width=280, placeholder="…"))
    remaining = data.get("source_count", 0) - len(attempts)
    if remaining > 0 and data.get("source"):
        st.caption(f"Stopped at the first usable article · {remaining} more URLs left untried")


def show_reviews(data):
    drafts = data["revision_history"]
    st.markdown("**Drafts and critic scores**")
    if not drafts:
        st.caption("Critic skipped. No draft was available for review.")
        return
    st.caption(f"Passing score {MIN_SCORE}/10 · Revisions use the same source.")
    for index, draft in enumerate(drafts):
        number = draft["revision"]
        label = f"Revision {number}" if number else "Initial draft"
        selected = "  :green-badge[Selected]" if number == data["selected_revision"] else ""
        st.markdown(f"**{label} · {score_label(draft['score'])}**{selected}")
        review = draft["evaluation"]
        if review:
            st.text(review["verdict"])
            if draft["score"] < MIN_SCORE:
                for heading, key in (("Weaknesses", "weaknesses"), ("Suggested changes", "suggestions")):
                    if review[key]:
                        st.text(heading + "\n• " + "\n• ".join(review[key]))
            if review["unsupported_claims"]:
                st.text("Unsupported claims\n• " + "\n• ".join(review["unsupported_claims"]))
        else:
            st.text(draft.get("review_failure", draft["feedback"]))
        if index:
            show_changes("Changes from the previous draft", drafts[index - 1]["report"], draft["report"])
    if data.get("revision_failure"):
        st.markdown(f"**Revision {data['revision_count']}**  :orange-badge[Writer failed] · Critic skipped")
        st.text(data["revision_failure"])


def show_previous_run(previous, data):
    st.divider()
    st.markdown(f"**Compared with run {previous['number']} on this topic**")
    if previous.get("error"):
        st.text(f"Previous run stopped before review. {previous['error']}")
        for i, attempt in enumerate(previous.get("url_attempts") or [], 1):
            reason = attempt.get("reason", "used")
            st.text(f"URL {i} · {reason} · {source_label(attempt)}")
        return
    st.caption(f"Selected score · {score_label(previous['score'])} → {score_label(data.get('score'))}")
    if data.get("source"):
        if data["source"]["url"] != previous["source"]["url"]:
            st.text("Source changed. Previously used " + source_label(previous["source"]))
        else:
            st.caption("Same source URL")
        show_changes("Article text", previous["scraped_content"], data["scraped_content"])
    if data.get("report"):
        show_changes("Selected report", previous["report"], data["report"])


def previous_run(session, topic):
    """Retain one comparison, without recursively copying earlier history entries."""
    key = " ".join(topic.casefold().split())
    failed = session.current if session.current and session.current.get("error") else None
    for entry in (failed, *session.history):
        if not entry or "number" not in entry or " ".join(entry["topic"].casefold().split()) != key:
            continue
        fields = ("score", "source", "scraped_content", "report", "url_attempts")
        return {"number": entry["number"], "error": entry.get("error"),
                **{field: entry["data"].get(field) for field in fields}}
    return None


def show_run_details(record, limitation):
    data = record["data"]
    has_attempts = "url_attempts" in data  # Older session reports may only have a limitation.
    if not has_attempts and not limitation:
        return
    with st.expander("Run details", expanded=False, key="run_details"):
        if has_attempts:
            summary = []
            if record.get("error"):
                summary.append(f"{STAGES[record['step'] - 1][0]} failed")
            fallbacks = len(data["url_attempts"]) - 1
            if fallbacks > 0:
                summary.append(f"{fallbacks} URL fallback" + ("s" if fallbacks > 1 else ""))
            scores = " → ".join(score_label(d["score"]) for d in data["revision_history"])
            summary.append(f"Critic {scores}" if scores else "Critic skipped")
            st.caption(" · ".join(summary))
            show_source_attempts(data)
            st.divider()
            show_reviews(data)
        if limitation:
            st.warning(limitation.replace("![", r"\!["))
        if record.get("previous"):
            show_previous_run(record["previous"], data)


def display_results(record):
    data = record["data"]
    if record.get("error"):
        st.error(record["error"])
    if not data:
        return
    st.subheader(record["topic"].replace("![", r"\!["))
    limitation = without_links(data.get("quality_limitation", ""))
    with st.container(horizontal=True, key="report_actions"):
        if data.get("report"):
            # Older reports may still have inline URLs in this browser session.
            data = {**data, "report": format_report(data["report"], data.get("source"))}
            name = re.sub(r"[^A-Za-z0-9_-]+", "-", record["topic"]).strip("-")[:70] or "research"
            download = data["report"]
            if limitation:
                download += f"\n\n**Quality limitation** — {limitation}"
            st.download_button("Download report", download, file_name=name + ".md",
                               mime="text/markdown", icon=":material/download:", on_click="ignore")
        show_run_details(record, limitation)
    tabs = [
        ("Report", "report"), ("Critic feedback", "feedback"),
        ("Search results", "search_results"), ("Article text", "scraped_content"),
    ]
    available = [(label, key) for label, key in tabs if data.get(key)]
    if not available:
        return
    for tab, (_, key) in zip(st.tabs([x[0] for x in available]), available):
        with tab:
            if key in ("report", "feedback"):
                # Keep HTML disabled and prevent remote Markdown images from auto-loading.
                st.markdown(data[key].replace("![", r"\!["))
                st.caption("AI-generated text. Check the sources before relying on factual claims.")
            else:
                with st.container(height=380, key=key, border=True):
                    if key == "search_results" and not data[key].lstrip().startswith(("{", "[")):
                        # Render the search tool's numbered sources and links, with HTML disabled.
                        st.markdown(data[key].replace("![", r"\!["))
                    else:
                        if key == "scraped_content" and data.get("source"):
                            st.text(data["source"]["url"])
                        st.text(data[key])


def switch_theme():
    st.session_state.dark_mode = not st.session_state.dark_mode


@st.fragment
def theme_control():
    """Only refresh this button so theme changes leave the form and results alone."""
    dark = st.session_state.dark_mode
    st.button(
        "Light" if dark else "Dark",
        icon=":material/light_mode:" if dark else ":material/dark_mode:",
        key="fn_dark" if dark else "fn_light",
        on_click=switch_theme,
    )


def main():
    st.set_page_config(page_title="Fieldnotes · Research workspace", page_icon="📖", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    session = st.session_state
    session.setdefault("dark_mode", False)
    session.setdefault("history", [])
    session.setdefault("run_number", 0)
    session.setdefault("current", None)
    session.setdefault("topic_version", 0)
    session.setdefault("topic_seed", "")
    session.setdefault("notice_number", 0)

    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center", key="topbar"):
        with st.container(width="content"):
            st.markdown(LOGO, unsafe_allow_html=True)
        with st.container(horizontal=True, width="content", vertical_alignment="center",
                          key="header_controls"):
            with st.container(width="content"):
                theme_control()
            with st.popover("History", icon=":material/history:"):
                st.write("Recent reports")
                st.caption("Up to five completed reports in this browser session.")
                if not session.history:
                    st.caption("Your first report will appear here.")
                for i, entry in enumerate(session.history):
                    label = f"Run {entry['number']} · {entry['topic']}" if "number" in entry else entry["topic"]
                    st.button(label, key=f"past_{i}", on_click=open_report, args=(i,))

    hero = st.empty()
    if session.current is None:
        hero.markdown(HERO, unsafe_allow_html=True)

    with st.form(f"topic_form_{session.topic_version}"):
        st.markdown('<div class="label">Research topic</div>', unsafe_allow_html=True)
        left, right = st.columns([3.7, 1.15], vertical_alignment="center")
        with left:
            topic = st.text_input("Research topic", value=session.topic_seed,
                                  key=f"topic_{session.topic_version}", label_visibility="collapsed",
                                  placeholder="How do AI agents use tools?")
        with right:
            submitted = st.form_submit_button("Run research", type="primary", width="stretch",
                                              icon=":material/arrow_forward:", icon_position="right")

    topic = topic.strip()
    # Clear the previous notice before doing any slow work. CSS handles the
    # timeout without blocking Streamlit or triggering another research run.
    notice = st.empty()
    if submitted and not topic:
        session.notice_number += 1
        with notice.container(key=f"notice_{session.notice_number}"):
            st.markdown(
                '<div role="alert" class="topic-notice">Enter a research topic first.</div>',
                unsafe_allow_html=True,
            )

    # Keep the workflow in one slot while examples or a previous report disappear.
    examples = st.empty()
    if session.current is None and not (submitted and topic):
        with examples.container(horizontal=True, vertical_alignment="center", key="examples", gap="small"):
            st.markdown('<div class="kicker">Try a topic</div>', unsafe_allow_html=True)
            for example in ("AI in education", "EV adoption in India", "The future of solar energy"):
                st.button(example, on_click=pick_topic, args=(example,))

    steps = st.empty()
    results = st.empty()
    if submitted and topic:
        session.run_number += 1
        record = {"topic": topic, "step": 1, "data": {}, "number": session.run_number,
                  "previous": previous_run(session, topic)}
        session.current = record

        def update(step, partial):
            record.update(step=step, data=partial)
            show_activity(hero, step, partial.get("revision_count", 0))
            show_steps(steps, step)
            attempts = partial.get("url_attempts", [])
            if step == 2 and attempts:
                results.caption(f"URL {len(attempts)} rejected · {attempts[-1]['reason']} · "
                                f"Trying URL {len(attempts) + 1} of {partial['source_count']}")
            elif partial.get("revision_history"):
                scores = " → ".join(score_label(d["score"]) for d in partial["revision_history"])
                results.caption(f"Critic so far · {scores} · Revising with the same source")
            else:
                results.empty()

        try:
            state = run_research_pipeline(record["topic"], on_progress=update)
        except Exception as error:
            record["error"] = error_message(error)
            if isinstance(error, PipelineError) and error.partial_state is not None:
                record["data"] = error.partial_state
        else:
            record.update(data=state, step=5)
            session.history = [record, *session.history[:4]]
        # Refresh the header and history without repeating the API calls.
        st.rerun()

    if session.current:
        current = session.current
        show_steps(steps, current["step"], bool(current.get("error")))
        with results.container():
            display_results(current)
            st.button("New research", icon=":material/add:", on_click=pick_topic, args=("",))
    else:
        show_steps(steps)


if __name__ == "__main__":
    main()
