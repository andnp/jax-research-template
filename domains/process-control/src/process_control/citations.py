from dataclasses import dataclass


@dataclass(frozen=True)
class Citation:
    authors: tuple[str, ...]
    year: int | None
    title: str
    venue: str
    doi: str | None = None
    url: str | None = None
    note: str | None = None
