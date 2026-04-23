"""HuggingFace model search tool for the NAT research agent."""

from __future__ import annotations

from huggingface_hub import HfApi
from pydantic import Field

from nat.builder.builder import Builder
from nat.cli.register_workflow import register_function
from nat.data_models.function import FunctionBaseConfig


class HFSearchConfig(FunctionBaseConfig, name="hf_search"):
    """Search HuggingFace Hub for models related to a research topic."""

    max_results: int = Field(default=5, description="Maximum number of models to return.", gt=0, le=20)


@register_function(config_type=HFSearchConfig)
async def register_hf_search(config: HFSearchConfig, builder: Builder):
    """Register the HuggingFace search function with NAT."""

    api = HfApi()

    async def _hf_search(query: str) -> str:
        """Search HuggingFace Hub for models matching the query.

        Returns model IDs, download counts, and relevant tags — useful for
        identifying which architectures are widely adopted in practice.
        """
        models = list(
            api.list_models(
                search=query,
                limit=config.max_results,
                sort="downloads",
            )
        )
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

    yield _hf_search
