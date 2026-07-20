"""OpenAI-compatible command knowledge enrichment."""

from .glm_client import (
    GLMClient,
    GLMConfig,
    MissingAPIKeyError,
    OpenAICompatibleClient,
    OpenAICompatibleConfig,
)
from .glm_extract import CommandEnricher

__all__ = [
    "CommandEnricher",
    "GLMClient",
    "GLMConfig",
    "OpenAICompatibleClient",
    "OpenAICompatibleConfig",
    "MissingAPIKeyError",
]
