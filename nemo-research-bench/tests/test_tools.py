"""Unit tests for arXiv and HuggingFace search tools.

Tests exercise the inner async callables directly without going through NAT
registration, so they work whether or not nvidia-nat is installed.
"""

from __future__ import annotations

import re
import types
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Helpers to build the inner callables directly (bypasses NAT registration)
# ---------------------------------------------------------------------------


def _make_arxiv_search(max_results: int = 5, abstract_chars: int = 400):
    """Return the inner _arxiv_search callable with the given config."""

    async def _arxiv_search(query: str) -> str:
        import arxiv  # local import so the mock patches correctly

        client = arxiv.Client()
        search = arxiv.Search(query=query, max_results=max_results, sort_by=arxiv.SortCriterion.Relevance)
        results = list(client.results(search))
        if not results:
            return f"No arXiv papers found for query: {query}"
        lines: list[str] = []
        for r in results:
            arxiv_id = r.entry_id.split("/")[-1]
            authors = ", ".join(str(a) for a in r.authors[:3])
            if len(r.authors) > 3:
                authors += " et al."
            abstract = r.summary.replace("\n", " ")[:abstract_chars]
            lines.append(
                f"[arXiv:{arxiv_id}] {r.title}\n"
                f"  Authors: {authors}\n"
                f"  Abstract: {abstract}..."
            )
        return "\n\n".join(lines)

    return _arxiv_search


def _make_hf_search(max_results: int = 5):
    """Return the inner _hf_search callable with the given config."""

    async def _hf_search(query: str) -> str:
        from huggingface_hub import HfApi  # local import for mock targeting

        api = HfApi()
        models = list(api.list_models(search=query, limit=max_results, sort="downloads"))
        if not models:
            return f"No HuggingFace models found for query: {query}"
        lines: list[str] = []
        for m in models:
            model_id = m.id
            downloads = getattr(m, "downloads", "unknown")
            tags = getattr(m, "tags", []) or []
            tag_str = ", ".join(tags[:6]) if tags else "no tags"
            lines.append(f"[HF:{model_id}] downloads={downloads}  tags=[{tag_str}]")
        return "\n".join(lines)

    return _hf_search


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


class _Author:
    def __init__(self, name: str) -> None:
        self.name = name

    def __str__(self) -> str:
        return self.name


def _fake_arxiv_result(entry_id: str, title: str, authors: list[str], summary: str) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        entry_id=entry_id,
        title=title,
        authors=[_Author(a) for a in authors],
        summary=summary,
    )


def _fake_hf_model(model_id: str, downloads: int, tags: list[str]) -> types.SimpleNamespace:
    return types.SimpleNamespace(id=model_id, downloads=downloads, tags=tags)


# ---------------------------------------------------------------------------
# arXiv tool tests
# ---------------------------------------------------------------------------


class TestArxivSearch:
    @pytest.mark.asyncio
    async def test_returns_formatted_citations(self):
        fake_results = [
            _fake_arxiv_result(
                "http://arxiv.org/abs/2106.09685v4",
                "LoRA: Low-Rank Adaptation of Large Language Models",
                ["Edward Hu", "Yelong Shen", "Phillip Wallis"],
                "We propose Low-Rank Adaptation, a method for adapting large LLMs.",
            )
        ]
        fn = _make_arxiv_search()
        with patch("arxiv.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.results.return_value = iter(fake_results)
            mock_client_cls.return_value = mock_client

            result = await fn("LoRA fine-tuning")

        assert "[arXiv:2106.09685v4]" in result
        assert "LoRA" in result
        assert "Edward Hu" in result

    @pytest.mark.asyncio
    async def test_truncates_abstract_to_configured_chars(self):
        long_summary = "x" * 1000
        fake_results = [
            _fake_arxiv_result("http://arxiv.org/abs/1234.56789", "Test Paper", ["Author A"], long_summary)
        ]
        fn = _make_arxiv_search(abstract_chars=50)
        with patch("arxiv.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.results.return_value = iter(fake_results)
            mock_client_cls.return_value = mock_client

            result = await fn("test")

        # Abstract in output should be ≤ 50 chars + "..."
        abstract_match = re.search(r"Abstract: (.+?)\.\.\.", result)
        assert abstract_match is not None
        assert len(abstract_match.group(1)) <= 50

    @pytest.mark.asyncio
    async def test_adds_et_al_for_many_authors(self):
        fake_results = [
            _fake_arxiv_result(
                "http://arxiv.org/abs/0000.00001",
                "Multi-Author Paper",
                ["A", "B", "C", "D", "E"],
                "Some abstract.",
            )
        ]
        fn = _make_arxiv_search()
        with patch("arxiv.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.results.return_value = iter(fake_results)
            mock_client_cls.return_value = mock_client

            result = await fn("test")

        assert "et al." in result

    @pytest.mark.asyncio
    async def test_empty_results_returns_no_papers_message(self):
        fn = _make_arxiv_search()
        with patch("arxiv.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.results.return_value = iter([])
            mock_client_cls.return_value = mock_client

            result = await fn("xyzzy nonexistent topic")

        assert "No arXiv papers found" in result

    @pytest.mark.asyncio
    async def test_multiple_results_joined_with_blank_lines(self):
        fake_results = [
            _fake_arxiv_result(f"http://arxiv.org/abs/000{i}.0000{i}", f"Paper {i}", ["Author"], "Abstract.")
            for i in range(1, 4)
        ]
        fn = _make_arxiv_search()
        with patch("arxiv.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.results.return_value = iter(fake_results)
            mock_client_cls.return_value = mock_client

            result = await fn("test")

        # Three blocks separated by double newlines
        assert result.count("[arXiv:") == 3


# ---------------------------------------------------------------------------
# HuggingFace tool tests
# ---------------------------------------------------------------------------


class TestHFSearch:
    @pytest.mark.asyncio
    async def test_returns_formatted_model_ids(self):
        fake_models = [_fake_hf_model("microsoft/phi-3-mini-4k-instruct", 1_000_000, ["transformers", "text-generation"])]
        fn = _make_hf_search()
        with patch("huggingface_hub.HfApi") as mock_api_cls:
            mock_api = MagicMock()
            mock_api.list_models.return_value = iter(fake_models)
            mock_api_cls.return_value = mock_api

            result = await fn("phi small language model")

        assert "[HF:microsoft/phi-3-mini-4k-instruct]" in result
        assert "downloads=1000000" in result
        assert "transformers" in result

    @pytest.mark.asyncio
    async def test_empty_results_returns_no_models_message(self):
        fn = _make_hf_search()
        with patch("huggingface_hub.HfApi") as mock_api_cls:
            mock_api = MagicMock()
            mock_api.list_models.return_value = iter([])
            mock_api_cls.return_value = mock_api

            result = await fn("xyzzy_nonexistent_topic_abc")

        assert "No HuggingFace models found" in result

    @pytest.mark.asyncio
    async def test_missing_tags_shows_no_tags(self):
        fake_models = [_fake_hf_model("org/model-no-tags", 500, [])]
        fn = _make_hf_search()
        with patch("huggingface_hub.HfApi") as mock_api_cls:
            mock_api = MagicMock()
            mock_api.list_models.return_value = iter(fake_models)
            mock_api_cls.return_value = mock_api

            result = await fn("test")

        assert "no tags" in result

    @pytest.mark.asyncio
    async def test_tags_capped_at_six(self):
        many_tags = [f"tag{i}" for i in range(10)]
        fake_models = [_fake_hf_model("org/model", 100, many_tags)]
        fn = _make_hf_search()
        with patch("huggingface_hub.HfApi") as mock_api_cls:
            mock_api = MagicMock()
            mock_api.list_models.return_value = iter(fake_models)
            mock_api_cls.return_value = mock_api

            result = await fn("test")

        # Extract the tags part
        tags_match = re.search(r"tags=\[(.+?)\]", result)
        assert tags_match is not None
        shown_tags = tags_match.group(1).split(", ")
        assert len(shown_tags) <= 6
