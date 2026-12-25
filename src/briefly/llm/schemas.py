"""Pydantic models for the LLM's structured output.

They are passed to Gemini as ``response_schema``: the API constrains its JSON
output to this shape, and the ``description`` of each field is sent along with
the schema, so the descriptions are effectively part of the prompt. Keep them
short and precise.

The same models validate the answer on our side (``model_validate_json``),
so a malformed response fails loudly in ``llm.client`` instead of later in the
digest code.
"""
from typing import Literal

from pydantic import BaseModel, Field

# where a chat answer comes from (ChatAnswer.source, chat.answer.ChatReply.source)
Source = Literal["articles", "general", "web", "mixed"]


class StorySummary(BaseModel):
    """One story of the digest, written from one cluster of articles."""

    # Required: an answer without it fails validation, and the client asks once
    # more, rather than guessing which story it belongs to.
    story_n: int = Field(
        description="Must equal the n attribute of the <story> block this entry summarises (1 for the first).",
    )
    headline: str = Field(
        description="Neutral, factual headline for the story, at most 12 words, no clickbait."
    )
    summary: str = Field(
        description="2-3 sentence summary of the story using only facts stated in the articles."
    )
    agreements: list[str] = Field(
        default_factory=list,
        description=(
            "Points the sources agree on, one short sentence each. "
            "Empty list if the story has a single source."
        ),
    )
    differences: list[str] = Field(
        default_factory=list,
        description=(
            "Where the sources differ (emphasis, numbers, framing, missing details), "
            "naming the sources, one short sentence each. "
            "Empty list if the story has a single source or they don't differ."
        ),
    )
    source_ids: list[int] = Field(
        description="Ids of the articles (from this story's block only) the summary is based on."
    )


class TopicDigest(BaseModel):
    """The digest of one topic: one entry per story block, in the same order."""

    stories: list[StorySummary] = Field(
        description="One summary per <story> block, in the same order as the blocks."
    )


class PairJudgement(BaseModel):
    """The LLM's verdict on one article pair of the clustering evaluation."""

    pair_id: int = Field(description="Must equal the id attribute of the <pair> block this entry answers.")
    same_story: bool = Field(
        description="True only if both articles report the same specific event or announcement."
    )
    confidence: Literal["low", "medium", "high"] = Field(description="How sure the verdict is.")
    reason: str = Field(description="At most 20 words: the event(s) the articles report.")


class PairLabels(BaseModel):
    """One labelling batch: one judgement per <pair> block."""

    labels: list[PairJudgement] = Field(description="One entry per <pair> block, in the same order.")


class ChatAnswer(BaseModel):
    """The answer to a user's question about one story (reply-to-story chat).

    ``source``, ``web_cited`` and ``needs_web_search`` make the provenance explicit: story
    facts may only come from the articles, but definitions and background may
    use the model's general knowledge, and the user is told which is which
    (a label above the answer). They have no defaults on purpose: an answer
    that omits them fails validation (and is asked for once more) instead of
    silently passing as "from the articles".
    """

    answer: str = Field(
        description=(
            "The answer in plain text (no Markdown, no HTML), a few short paragraphs separated by "
            "blank lines, saying which source reports what. Story facts only from the articles; "
            "any general-knowledge part is introduced as such (e.g. \"Generally, ...\"), never "
            "attributed to an outlet; anything from a <web> result is attributed to its site "
            "(\"According to example.com, ...\"). If nothing answers the question, say so plainly."
        )
    )
    cited_ids: list[int] = Field(
        description="Ids of the provided articles (story or background) the answer relies on; empty if none."
    )
    used_background: bool = Field(
        description="True if the answer uses any <background> article, false if only the story's articles."
    )
    source: Source = Field(
        description=(
            "Where the answer comes from: \"articles\" = only the provided story/background "
            "articles; \"general\" = only your own general knowledge (nothing from the articles, "
            "cited_ids empty); \"web\" = relies on the <web> results (nothing from the articles); "
            "\"mixed\" = article facts plus general-knowledge explanation and/or web results."
        )
    )
    web_cited: list[int] = Field(
        description=(
            "The n of each <web> result the answer relies on; empty if none was used or no <web> "
            "results were provided."
        )
    )
    needs_web_search: bool = Field(
        description=(
            "True when neither the articles nor reliable general knowledge answer the question: "
            "events after your knowledge, very recent or niche facts, current prices or standings, "
            "later developments of this story, story facts the articles don't contain. False otherwise, and always false when <web> "
            "results are provided (the search was already done)."
        )
    )
    search_query: str = Field(
        description=(
            "Whenever needs_web_search is true or source is \"general\" or \"mixed\": a concise, "
            "standalone English web search query (a few keywords) that would answer the question, "
            "with references (\"it\", \"he\", \"the second one\") replaced by the names they refer to "
            "in the story or conversation. Empty string only when source is \"articles\" and "
            "needs_web_search is false."
        )
    )
