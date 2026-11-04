# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""GCS side of the snapshot: object listings (metadata only), the ``timeCreated`` cutoff, and small reads.

Buckets have no object versioning, so the live object is the only generation there is; a cutoff keeps an object
only if its live generation was created at or before it. Reads are pinned to the listed generation, refuse
anything over ``MAX_BYTES`` and are checked against the listed md5 (or crc32c for composite objects).
"""

import base64
import hashlib
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime

import google_crc32c
from google.cloud import storage

MAX_BYTES = 10 * 2**20
FETCH_THREADS = 4


@dataclass(frozen=True)
class GcsObject:
    bucket: str
    name: str
    size: int
    generation: int
    metageneration: int
    time_created: datetime
    updated: datetime
    storage_class: str
    md5: str | None
    crc32c: str

    @property
    def uri(self) -> str:
        return f"gs://{self.bucket}/{self.name}"

    def listing_row(self) -> list[str]:
        """The wave-2 listing format (``gcs_list.py``): ISO times with microseconds and ``+00:00``."""
        return [
            self.bucket,
            self.name,
            str(self.size),
            str(self.generation),
            str(self.metageneration),
            self.time_created.isoformat(),
            self.updated.isoformat(),
            self.storage_class,
            self.md5 or "",
            "",
        ]


def parse_time(text: str) -> datetime:
    """An ISO-8601 instant; a naive one is UTC."""
    t = datetime.fromisoformat(text)
    return t if t.tzinfo else t.replace(tzinfo=UTC)


def bundle_time(t: datetime) -> str:
    """The MANIFEST ``gcs_time_created`` format: UTC, milliseconds, ``Z``."""
    return t.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def from_blob(bucket: str, blob: storage.Blob) -> GcsObject:
    return GcsObject(
        bucket,
        blob.name,
        blob.size,
        blob.generation,
        blob.metageneration,
        blob.time_created,
        blob.updated,
        blob.storage_class,
        blob.md5_hash,
        blob.crc32c,
    )


def list_objects(client: storage.Client, bucket: str, prefix: str) -> list[GcsObject]:
    return [from_blob(bucket, b) for b in client.list_blobs(bucket, prefix=prefix)]


def get_object(client: storage.Client, uri: str) -> GcsObject:
    bucket, _, name = uri.removeprefix("gs://").partition("/")
    blob = client.bucket(bucket).get_blob(name)
    if blob is None:
        raise FileNotFoundError(uri)
    return from_blob(bucket, blob)


def created_by(objects: Iterable[GcsObject], cutoff: datetime) -> list[GcsObject]:
    return [o for o in objects if o.time_created <= cutoff]


def md5_b64(data: bytes) -> str:
    return base64.b64encode(hashlib.md5(data).digest()).decode()


def crc32c_b64(data: bytes) -> str:
    return base64.b64encode(google_crc32c.Checksum(data).digest()).decode()


def matches(obj: GcsObject, data: bytes) -> bool:
    """Whether ``data`` is the object's content, by md5, or by crc32c when the object has no md5."""
    return md5_b64(data) == obj.md5 if obj.md5 else crc32c_b64(data) == obj.crc32c


def fetch(client: storage.Client, obj: GcsObject, max_bytes: int = MAX_BYTES) -> bytes:
    """The bytes of exactly the listed generation; refuses objects over ``max_bytes``."""
    if obj.size > max_bytes:
        raise ValueError(f"{obj.uri}: {obj.size:,} B is over the {max_bytes:,} B read limit")
    data = client.bucket(obj.bucket).blob(obj.name, generation=obj.generation).download_as_bytes()
    if not matches(obj, data):
        raise ValueError(f"{obj.uri}: downloaded bytes do not match the listed checksum")
    return data


def fetch_all(client: storage.Client, objects: Sequence[GcsObject]) -> list[bytes]:
    """``fetch`` for each object (a few threads), in order."""
    with ThreadPoolExecutor(FETCH_THREADS) as pool:
        return list(pool.map(lambda o: fetch(client, o), objects))
