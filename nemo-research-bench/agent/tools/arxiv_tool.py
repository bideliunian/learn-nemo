"""arXiv search tool for the NAT research agent."""

from __future__ import annotations

import arxiv
from pydantic import Field

from nat.builder.builder import Builder
from nat.cli.register_workflow import register_function
from nat.data_models.function import FunctionBaseConfig


class ArxivSearchConfig(FunctionBaseConfig, name="arxiv_search"):
    """Search arXiv for AI/ML papers and return titles, authors, and abstracts."""

    max_results: int = Field(default=5, description="Maximum number of papers to return.", gt=0, le=20)
    abstract_chars: int = Field(default=400, description="Characters of abstract to include in the output.", gt=0)


@register_function(config_type=ArxivSearchConfig)
async def register_arxiv_search(config: ArxivSearchConfig, builder: Builder):
    """Register the arXiv search function with NAT."""

    async def _arxiv_search(query: str) -> str:
        """Search arXiv for papers matching the query.

        Returns structured paper info with IDs suitable for citation.
        """
        client = arxiv.Client()
        search = arxiv.Search(query=query, max_results=config.max_results, sort_by=arxiv.SortCriterion.Relevance)
        results = list(client.results(search))
        if not results:
            return f"No arXiv papers found for query: {query}"
        lines: list[str] = []
        for r in results:
            arxiv_id = r.entry_id.split("/")[-1]
            authors = ", ".join(str(a) for a in r.authors[:3])
            if len(r.authors) > 3:
                authors += " et al."
            abstract = r.summary.replace("\n", " ")[:config.abstract_chars]
            lines.append(
                f"[arXiv:{arxiv_id}] {r.title}\n"
                f"  Authors: {authors}\n"
                f"  Abstract: {abstract}..."
            )
        return "\n\n".join(lines)

    yield _arxiv_search
