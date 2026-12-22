"""The .gsx on-disk format: writer, reader and codecs. Spec in docs/FORMAT.md."""

from gripstream.format.reader import GsxDataset
from gripstream.format.shard import CorruptShardError
from gripstream.format.writer import DatasetWriter, PackOptions, pack

__all__ = ["CorruptShardError", "DatasetWriter", "GsxDataset", "PackOptions", "pack"]
