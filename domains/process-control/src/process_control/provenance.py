"""Reproducibility metadata for model and validation outputs."""

from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version


@dataclass(frozen=True, slots=True)
class Decision:
    name: str
    reason: str


@dataclass(frozen=True, slots=True)
class Provenance:
    data_sha256: str
    package_versions: tuple[tuple[str, str], ...]
    git_sha: str
    decisions: tuple[Decision, ...]


def make_provenance(
    data: bytes,
    packages: tuple[str, ...],
    git_sha: str,
    decisions: tuple[Decision, ...],
) -> Provenance:
    """Build a provenance record from explicit data, revision, package, and decision inputs."""
    if not git_sha:
        raise ValueError("git_sha must be supplied by the caller")
    if len({item.name for item in decisions}) != len(decisions):
        raise ValueError("provenance decision names must be unique")
    return Provenance(
        data_sha256=sha256(data).hexdigest(),
        package_versions=tuple((name, version(name)) for name in packages),
        git_sha=git_sha,
        decisions=decisions,
    )
