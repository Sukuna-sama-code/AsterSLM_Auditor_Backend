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


from ddgs import DDGS
from google.adk import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmResponse
from google.genai import types

from . import prompt


def web_search(query: str, max_results: int = 5) -> str:
    """Searches the web using DuckDuckGo and returns relevant titles, URLs, and snippets.

    Args:
        query: The search query string used to verify a claim or fact.
        max_results: Maximum number of results to return.

    Returns:
        A formatted string containing search results, or an error message.
    """
    try:
        results = DDGS(timeout=3).text(query, max_results=max_results)
    except Exception as exc:
        return f"Search failed: {exc}"

    if not results:
        return "No search results found."

    formatted = [
        f"Title: {item.get('title', '')}\n"
        f"URL: {item.get('href', '')}\n"
        f"Snippet: {item.get('body', '')}"
        for item in results
    ]
    return "\n\n".join(formatted)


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
* Always call `web_search` to verify factual, specific, or recent claims instead of relying solely on memory.
* Prioritize authoritative sources (official websites, major news outlets, academic institutions, or established encyclopedias) over unverified blogs or mirror sites.
* Cite exact clickable Markdown links formatted as [Title](URL) using only URLs actually returned by `web_search`. Never invent or guess a URL.
* End your report with a `### Reference` section listing every source URL you used as bullet points.
"""


critic_agent = Agent(
    model=os.getenv("MODEL_NAME"),
    name="critic_agent",
    instruction=prompt.CRITIC_PROMPT + _EXTRA_INSTRUCTIONS,
    tools=[web_search],
    after_model_callback=_render_reference,
)
