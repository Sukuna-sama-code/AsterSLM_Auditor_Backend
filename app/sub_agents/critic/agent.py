# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Critic agent for identifying and verifying statements using search tools."""

import os
from datetime import date
from html.parser import HTMLParser
import ipaddress
from urllib.parse import urlparse
import httpx



from ddgs import DDGS
from google.adk import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmResponse
from google.genai import types

from . import prompt


def web_search(query: str, max_results: int = 5) -> str:
    """Searches the web and returns relevant titles, URLs, and snippets.

    Args:
        query: The search query string used to verify a claim or fact.
        max_results: Maximum number of results to return.

    Returns:
        A formatted string containing search results, or an error message.
    """
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    if tavily_key:
        try:
            resp = httpx.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": tavily_key,
                    "query": query,
                    "max_results": max_results,
                    "search_depth": "basic",
                },
                timeout=10.0,
            )
            resp.raise_for_status()
            results = resp.json().get("results", [])
            if results:
                return "\n\n".join(
                    f"Title: {item.get('title', 'Untitled')}\n"
                    f"URL: {item.get('url', '')}\n"
                    f"Snippet: {item.get('content', '')}"
                    for item in results
                )
        except Exception as exc:
            print(f"Tavily search failed, falling back to DDGS: {exc}")

    try:
        results = DDGS(timeout=8).text(query, max_results=max_results)
    except Exception as exc:
        return f"SEARCH_ERROR: Web search timed out or failed ({exc})."

    if not results:
        return "SEARCH_ERROR: No web search results returned."

    return "\n\n".join(
        f"Title: {item.get('title', 'Untitled')}\n"
        f"URL: {item.get('href', '')}\n"
        f"Snippet: {item.get('body', '')}"
        for item in results
    )


class _TextExtractor(HTMLParser):
    _SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer"}

    def __init__(self):
        super().__init__()
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() in self._SKIP_TAGS:
            self._skip_depth += 1

    def handle_endtag(self, tag):
        if tag.lower() in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data):
        if self._skip_depth == 0:
            text = data.strip()
            if text:
                self._parts.append(text)

    def get_text(self) -> str:
        return "\n".join(self._parts)


def _is_public_url(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    if host == "localhost" or host.endswith((".local", ".internal")):
        return False
    try:
        return ipaddress.ip_address(host).is_global
    except ValueError:
        return True


def fetch_webpage(url: str, max_chars: int = 12000) -> str:
    """Fetch and extract readable plain text from a public webpage URL."""
    if not _is_public_url(url):
        return "Blocked URL: only public http:// and https:// URLs are allowed."
    try:
        headers = {"User-Agent": "Mozilla/5.0 (compatible; AsterAuditor/1.0)"}
        with httpx.Client(follow_redirects=True, timeout=10.0, headers=headers) as client:
            resp = client.get(url)
            resp.raise_for_status()
        if not _is_public_url(str(resp.url)):
            return "Blocked redirect to a non-public URL."
        content_type = resp.headers.get("content-type", "")
        if "text/html" not in content_type and "text/plain" not in content_type:
            return f"Unsupported content type ({content_type}). Use web_search instead."
        if "text/plain" in content_type:
            text = resp.text.strip()
        else:
            parser = _TextExtractor()
            parser.feed(resp.text)
            text = parser.get_text()
        if len(text) < 100:
            return "Page returned little readable text (it may require JavaScript or login). Use web_search instead and note this limitation."
        return f"URL: {resp.url}\n\n{text[:max_chars]}"
    except Exception as e:
        return f"Could not fetch URL ({e}). Use web_search to look up the page instead and note that the link could not be opened directly."



def _render_reference(
    callback_context: CallbackContext,
    llm_response: LlmResponse,
) -> LlmResponse:
    """Appends grounding references to the response."""
    del callback_context
    if (
        not llm_response.content
        or not llm_response.content.parts
        or not llm_response.grounding_metadata
    ):
        return llm_response
    references = []
    for chunk in llm_response.grounding_metadata.grounding_chunks or []:
        title, uri, text = "", "", ""
        if chunk.retrieved_context:
            title = chunk.retrieved_context.title
            uri = chunk.retrieved_context.uri
            text = chunk.retrieved_context.text
        elif chunk.web:
            title = chunk.web.title
            uri = chunk.web.uri
        parts = [s for s in (title, text) if s]
        if uri and parts:
            parts[0] = f"[{parts[0]}]({uri})"
        if parts:
            references.append("* " + ": ".join(parts) + "\n")
    if references:
        reference_text = "".join(["\n\nReference:\n\n", *references])
        llm_response.content.parts.append(types.Part(text=reference_text))
    if all(part.text is not None for part in llm_response.content.parts):
        all_text = "\n".join(part.text for part in llm_response.content.parts)
        llm_response.content.parts[0].text = all_text
        del llm_response.content.parts[1:]
    return llm_response


_EXTRA_INSTRUCTIONS = f"""

# Additional Rules
* Today's date is {date.today().strftime('%B %d, %Y')}. Treat any date on or before today as the past or present, never as the future.
* Handle the user's input using whichever mode applies:
  1. **Question only (no draft answer provided):** Do NOT fail or refuse because an answer is missing, and do NOT mark OVERALL VERDICT as "Not Applicable" or "Inaccurate/Failed". Instead, call `web_search` to research the question, present the verified facts clearly, list the key verified claims you found with their verdicts (`Accurate` or `Unverified`), and set OVERALL VERDICT to `Accurate` (if supported by reliable sources) or `Unverified` (if sources are inconclusive).
  2. **Link / URL analysis (user includes one or more URLs):** Call `fetch_webpage` on the provided URL(s) first. Summarize or analyze the actual contents based on the user's request, and use `web_search` to cross-check specific factual claims if helpful. If `fetch_webpage` cannot read the page, fall back to `web_search` and state clearly that the link could not be opened directly.
  3. **Question + draft answer (both explicitly provided):** Audit the draft answer claim-by-claim as instructed above.
* Always include a concise, well-written `### Verified Response` section with the complete answer or analysis so `reviser_agent` can present it cleanly to the user.
* Prioritize authoritative sources (official websites, major news outlets, academic institutions, or established encyclopedias) over unverified blogs or mirror sites.
* Cite exact clickable Markdown links formatted as [Title](URL) using only URLs actually returned by `web_search` or `fetch_webpage`. Never invent or guess a URL.
* End your report with a `### References` section listing every source URL you used as bullet points.
  4. **Draft diff audit (message starts with `[DRAFT_DIFF_ONLY]`):** Compare the `Local Draft (Aster)` against the `Verified Ground Truth` provided in the message. Do NOT call `web_search` or `fetch_webpage`. Extract each distinct factual claim from the `Local Draft`, mark each as `Accurate`, `Partially Accurate`, or `Inaccurate` with a brief justification against the ground truth, include a short agreement count (e.g., `2/3 claims accurate`), and set `OVERALL VERDICT` accordingly (`Accurate` if all match, `Inaccurate` if any fail). Do not repeat the full ground truth or invent URLs.
* **If `web_search` returns `SEARCH_ERROR` (or no usable results):** Do NOT guess from internal knowledge and do NOT write a `Verified Response`. Explicitly state that live web search could not be reached right now, list `OVERALL VERDICT: Unverified`, and leave `### References` empty.
* **Required verdict line (never omit):** Always include a standalone line right before `### References` in this exact format: `OVERALL VERDICT: Accurate` (when supported by cited sources), `OVERALL VERDICT: Unverified` (when search failed or sources are inconclusive), or `OVERALL VERDICT: Inaccurate` (when an audited draft contradicts sources).
* **Always include full reference URLs:** Never cite sources only as parenthetical titles (e.g., `(Article Title)`). Whenever you use web search, you MUST end your report with a `### References` section listing every source as a Markdown link containing the full `https://` URL returned by the search tool: `- [Title](https://...)`.
* **Always follow the audit format:** Even on standalone factual questions, include your standalone `OVERALL VERDICT: <Accurate|Inaccurate|Disputed|Unsupported>` line directly above `### References`.



"""


critic_agent = Agent(
    model=os.getenv("MODEL_NAME"),
    name="critic_agent",
    instruction=prompt.CRITIC_PROMPT + _EXTRA_INSTRUCTIONS,
    tools=[web_search, fetch_webpage],
    after_model_callback=_render_reference,
)
