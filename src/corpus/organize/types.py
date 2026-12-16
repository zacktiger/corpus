"""Data types for the organizer: what goes in (DocFeatures, Prefs) and what comes out (Plan)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Literal

Granularity = Literal["conservative", "balanced", "liberal"]
Departure = Literal["keep", "blend", "rebuild"]
TitleMode = Literal["blend", "concat", "gated_concat", "body"]

PRESETS: tuple[Granularity, ...] = ("conservative", "balanced", "liberal")

# Hierarchy levels shown by each granularity preset. Level 1 is the coarsest.
# Presets are cuts of one shared hierarchy, so finer presets always nest inside coarser ones.
PRESET_LEVELS: dict[str, int] = {"conservative": 2, "balanced": 3, "liberal": 4}

# How strongly existing folders pull documents together (lambda in the design, section 8.2).
# Blend = 0.3: the strongest pull that still re-homed every misfiled document in the synthetic sweep
# (0.5 re-homed only 31%). Keep also fixes the user's top-level folders as a hard constraint.
DEPARTURE_WEIGHT: dict[str, float] = {"keep": 0.9, "blend": 0.3, "rebuild": 0.0}


@dataclass
class Section:
    text: str
    heading: str = ""
    label: str | None = None  # gold label, evaluation only; the organizer never reads it


@dataclass
class DocFeatures:
    """One document as the organizer sees it. Produced by extractors (stage 1) or fixtures (stage 0)."""

    id: str
    title: str
    sections: list[Section]
    title_source: str = "filename"  # frontmatter | h1 | metadata | filename
    folder: str = ""  # source folder relative to the source root, "/"-separated; "" = root
    links: list[str] = field(default_factory=list)  # ids of documents this one links to
    date: str | None = None  # ISO date for dated notes (daily notes)
    dup_of: str | None = None  # id of the canonical copy if this is a duplicate
    labels: dict[str, str] = field(default_factory=dict)  # gold labels, evaluation only

    @property
    def body(self) -> str:
        return "\n\n".join(s.text for s in self.sections if s.text)

    @staticmethod
    def from_dict(d: dict) -> "DocFeatures":
        d = dict(d)
        d["sections"] = [Section(**s) if isinstance(s, dict) else s for s in d.get("sections", [])]
        return DocFeatures(**d)


@dataclass
class Levels:
    """Size targets for each hierarchy level. A piece is split while it has more files than its target."""

    level2: int = 80  # conservative leaves
    level3: int = 25  # balanced leaves
    level4: int = 12  # liberal leaves
    top_fraction: float = 0.1  # level-1 target = this share of the corpus (about 10 top folders)
    min_size: int = 3  # smaller pieces are attached to their most similar sibling
    max_size: int = 80


@dataclass
class Prefs:
    granularity: Granularity = "balanced"
    departure: Departure = "blend"
    # gated_concat: embed "title + body" as one text, leaving out junk titles. It replaced the blend as
    # the default on 2026-12-16: the blend scored below concat or body-only in every measured run
    # (docs/experiments.md E1/E11 numbers, eval/results title_modes). Design section 8.2.
    title_mode: TitleMode = "gated_concat"
    title_weight: float = 0.3  # alpha cap for the blend; design section 8.2
    link_weight: float = 0.3  # beta: how strongly wikilinks pull documents together
    folder_weight: float | None = None  # overrides DEPARTURE_WEIGHT when set
    linkage: Literal["ward", "average"] = "ward"
    levels: Levels = field(default_factory=Levels)
    micro_size: int = 4  # documents per micro-cluster when the corpus is large
    direct_limit: int = 4000  # up to this many units, cluster documents directly
    link_min_words: int = 150  # sections at least this long may be linked from other folders
    outlier_cap: float = 0.10  # at most this share of documents goes to _Unsorted
    replan: bool = False  # with a prior plan: recompute everything instead of placing new files only
    seed: int = 0


@dataclass
class Folder:
    id: str
    name: str
    parent: str | None
    name_source: str  # keywords | source-folder | journal | unsorted | prior
    keywords: list[str] = field(default_factory=list)
    level: int = 1


@dataclass
class Member:
    doc_id: str
    folder_id: str
    role: Literal["home", "link"]
    score: float
    reason: str
    section: int | None = None  # for links: which section points here


@dataclass
class Plan:
    granularity: str
    departure: str
    folders: list[Folder]
    members: list[Member]
    meta: dict = field(default_factory=dict)

    # --- convenience views -------------------------------------------------------------------
    def homes(self) -> dict[str, str]:
        return {m.doc_id: m.folder_id for m in self.members if m.role == "home"}

    def folder_map(self) -> dict[str, Folder]:
        return {f.id: f for f in self.folders}

    def path(self, folder_id: str) -> str:
        fm = self.folder_map()
        parts = []
        cur: str | None = folder_id
        while cur is not None:
            parts.append(fm[cur].name)
            cur = fm[cur].parent
        return "/".join(reversed(parts))

    def leaves(self) -> list[Folder]:
        parents = {f.parent for f in self.folders}
        return [f for f in self.folders if f.id not in parents]

    # --- serialization -----------------------------------------------------------------------
    def to_json(self) -> str:
        data = {
            "granularity": self.granularity,
            "departure": self.departure,
            "meta": self.meta,
            "folders": [asdict(f) for f in sorted(self.folders, key=lambda f: f.id)],
            "members": [
                asdict(m)
                for m in sorted(self.members, key=lambda m: (m.doc_id, m.role, m.section or -1, m.folder_id))
            ],
        }
        return json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False)

    @staticmethod
    def from_json(text: str) -> "Plan":
        d = json.loads(text)
        return Plan(
            granularity=d["granularity"],
            departure=d["departure"],
            folders=[Folder(**f) for f in d["folders"]],
            members=[Member(**m) for m in d["members"]],
            meta=d.get("meta", {}),
        )
