"""Object storage: `gripstream push` and `pull` to S3, MinIO, GCS and Azure; see `core`.

Needs `pip install 'gripstream[s3]'`, `'gripstream[gcs]'` or `'gripstream[azure]'`
(`'gripstream[cloud]'` for all three); nothing here imports them until it is used.
"""

from gripstream.objstore.core import (
    INDEX,
    PushResult,
    is_object_url,
    pull,
    push,
    remote_manifest,
    storage_options_for,
)

__all__ = [
    "INDEX",
    "PushResult",
    "is_object_url",
    "pull",
    "push",
    "remote_manifest",
    "storage_options_for",
]
