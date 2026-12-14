"""Reader interface shared by every source format."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator

from gripstream.schema import DatasetSpec, Episode


class Reader(ABC):
    """Reads one source dataset as a sequence of `Episode` objects.

    Readers are lazy: `read_episode` loads one episode at a time, so datasets larger than RAM
    can be packed episode by episode.
    """

    format_name: str = "unknown"

    @property
    @abstractmethod
    def num_episodes(self) -> int: ...

    @abstractmethod
    def read_episode(self, index: int) -> Episode: ...

    @property
    def name(self) -> str:
        return "dataset"

    def __len__(self) -> int:
        return self.num_episodes

    def __iter__(self) -> Iterator[Episode]:
        for i in range(self.num_episodes):
            yield self.read_episode(i)

    def spec(self) -> DatasetSpec:
        """Dataset spec inferred from the first episode."""
        if self.num_episodes == 0:
            raise ValueError(f"{self.name}: no episodes found")
        spec = DatasetSpec.from_episode(self.name, self.read_episode(0), self.format_name)
        spec.num_episodes = self.num_episodes
        return spec
