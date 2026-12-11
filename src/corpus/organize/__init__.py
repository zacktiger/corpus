"""The organizer: a pure function from documents and preferences to a folder plan."""

from .core import organize, organize_presets
from .embed import BgeSmallEmbedder, CachedEmbedder, HashingEmbedder, get_embedder
from .titles import is_junk_title
from .types import PRESETS, DocFeatures, Folder, Levels, Member, Plan, Prefs, Section

__all__ = [
    "organize",
    "organize_presets",
    "DocFeatures",
    "Section",
    "Prefs",
    "Levels",
    "Plan",
    "Folder",
    "Member",
    "PRESETS",
    "is_junk_title",
    "HashingEmbedder",
    "BgeSmallEmbedder",
    "CachedEmbedder",
    "get_embedder",
]
