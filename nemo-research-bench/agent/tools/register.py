"""NAT plugin entry point — importing this module registers all research tools."""

from agent.tools.arxiv_tool import register_arxiv_search as register_arxiv_search
from agent.tools.hf_tool import register_hf_search as register_hf_search

__all__ = ["register_arxiv_search", "register_hf_search"]
