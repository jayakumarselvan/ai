"""Object storage in the deployment space's own COS bucket.

The space record holds the bucket name, the endpoint and HMAC keys. They are read on first use, kept in
memory only and never logged. The same keys are stored in a space connection so watsonx.ai can read and
write the bucket for text extraction (and later AutoAI RAG).
"""

import asyncio
import logging
from dataclasses import dataclass, field

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from app.watsonx import WatsonxClient

logger = logging.getLogger("cos")

CONNECTION_NAME = "watsonx-chatbot-cos"
COS_DATASOURCE_TYPE = "bluemixcloudobjectstorage"


class StorageError(Exception):
    """Object storage failure. Details are logged, not exposed."""


@dataclass(frozen=True)
class SpaceBucket:
    bucket: str
    endpoint_url: str
    access_key: str = field(repr=False)
    secret_key: str = field(repr=False)


class SpaceStorage:
    def __init__(self, client: WatsonxClient, space_id: str, iam_url: str, bucket_override: str = "") -> None:
        self._client = client
        self._space_id = space_id
        self._iam_url = iam_url
        self._bucket_override = bucket_override
        self._bucket: SpaceBucket | None = None
        self._s3 = None
        self._connection_id: str | None = None
        self._lock = asyncio.Lock()

    @property
    def configured(self) -> bool:
        return bool(self._space_id)

    async def bucket(self) -> SpaceBucket:
        async with self._lock:
            if self._bucket is None:
                resp = await self._client.request("GET", "dp", f"/v2/spaces/{self._space_id}")
                props = resp.json().get("entity", {}).get("storage", {}).get("properties", {})
                editor = props.get("credentials", {}).get("editor", {})
                try:
                    self._bucket = SpaceBucket(
                        bucket=self._bucket_override or props["bucket_name"],
                        endpoint_url=props["endpoint_url"],
                        access_key=editor["access_key_id"],
                        secret_key=editor["secret_access_key"],
                    )
                except KeyError as exc:
                    logger.error("The space has no usable COS storage")
                    raise StorageError("The space has no usable COS storage.") from exc
            return self._bucket

    async def _s3_client(self):
        info = await self.bucket()
        if self._s3 is None:
            self._s3 = boto3.client(
                "s3",
                endpoint_url=info.endpoint_url,
                aws_access_key_id=info.access_key,
                aws_secret_access_key=info.secret_key,
                config=Config(
                    signature_version="s3v4",
                    s3={"addressing_style": "path"},
                    # IBM COS does not accept the newer default checksum headers.
                    request_checksum_calculation="when_required",
                    response_checksum_validation="when_required",
                    connect_timeout=10,
                    read_timeout=60,
                    retries={"max_attempts": 3},
                ),
            )
        return self._s3, info.bucket

    async def _call(self, operation: str, **kwargs):
        s3, bucket = await self._s3_client()
        try:
            return await asyncio.to_thread(getattr(s3, operation), Bucket=bucket, **kwargs)
        except (ClientError, BotoCoreError) as exc:
            logger.error("COS %s failed error=%s", operation, type(exc).__name__)
            raise StorageError("Object storage request failed.") from exc

    async def upload(self, key: str, data: bytes, content_type: str) -> None:
        await self._call("put_object", Key=key, Body=data, ContentType=content_type)

    async def download(self, key: str) -> bytes:
        resp = await self._call("get_object", Key=key)
        return await asyncio.to_thread(resp["Body"].read)

    async def delete(self, key: str) -> None:
        await self._call("delete_object", Key=key)

    async def list(self, prefix: str) -> list[tuple[str, int]]:
        """Keys and sizes under a prefix (first 1000 entries)."""
        resp = await self._call("list_objects_v2", Prefix=prefix, MaxKeys=1000)
        return [(item["Key"], item["Size"]) for item in resp.get("Contents", [])]

    async def connection_id(self) -> str:
        """Id of the space connection to the bucket. Created once, then reused."""
        if self._connection_id:
            return self._connection_id
        listing = await self._client.request("GET", "dp", "/v2/connections", params={"space_id": self._space_id})
        for item in listing.json().get("resources", []):
            if item.get("entity", {}).get("name") == CONNECTION_NAME:
                self._connection_id = item["metadata"]["asset_id"]
                return self._connection_id

        info = await self.bucket()
        types = await self._client.request("GET", "dp", "/v2/datasource_types")
        type_id = next(
            (t["metadata"]["asset_id"] for t in types.json().get("resources", []) if t.get("entity", {}).get("name") == COS_DATASOURCE_TYPE),
            None,
        )
        if type_id is None:
            raise StorageError("The COS connection type was not found.")
        created = await self._client.request(
            "POST",
            "dp",
            "/v2/connections",
            params={"space_id": self._space_id},
            json={
                "datasource_type": type_id,
                "name": CONNECTION_NAME,
                "properties": {
                    "bucket": info.bucket,
                    "access_key": info.access_key,
                    "secret_key": info.secret_key,
                    "iam_url": self._iam_url,
                    "url": info.endpoint_url,
                },
            },
        )
        self._connection_id = created.json()["metadata"]["asset_id"]
        return self._connection_id

