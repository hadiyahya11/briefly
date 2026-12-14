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
    """The answer to a user's question about one story (reply-to-story chat)."""

    answer: str = Field(
        description=(
            "The answer in plain text (no Markdown, no HTML), a few short paragraphs separated by "
            "blank lines, saying which source reports what. If the articles don't contain the "
            "answer, say so plainly."
        )
    )
    cited_ids: list[int] = Field(
        description="Ids of the provided articles (story or background) the answer relies on; empty if none."
    )
    used_background: bool = Field(
        description="True if the answer uses any <background> article, false if only the story's articles."
    )
