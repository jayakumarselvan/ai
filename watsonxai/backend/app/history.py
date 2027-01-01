import time
from typing import Any

from pymongo import DESCENDING, AsyncMongoClient

LIST_LIMIT = 200


class HistoryStore:
    """Index of chat sessions. Message content is stored in watsonx prompt sessions, not here."""

    def __init__(self, uri: str, db_name: str) -> None:
        self._client: AsyncMongoClient = AsyncMongoClient(uri, serverSelectionTimeoutMS=5000)
        self._sessions = self._client[db_name]["sessions"]

    async def ensure_indexes(self) -> None:
        await self._sessions.create_index([("updated_at", DESCENDING)])

    async def aclose(self) -> None:
        await self._client.close()

    async def list(self) -> list[dict[str, Any]]:
        cursor = self._sessions.find({}).sort("updated_at", DESCENDING).limit(LIST_LIMIT)
        return [doc async for doc in cursor]

    async def get(self, session_id: str) -> dict[str, Any] | None:
        return await self._sessions.find_one({"_id": session_id})

    async def create(self, session_id: str, entry_id: str, title: str, mode: str) -> dict[str, Any]:
        now = int(time.time() * 1000)
        doc = {"_id": session_id, "entry_id": entry_id, "title": title, "mode": mode, "created_at": now, "updated_at": now}
        await self._sessions.insert_one(doc)
        return doc

    async def rename(self, session_id: str, title: str) -> None:
        await self._sessions.update_one({"_id": session_id}, {"$set": {"title": title, "updated_at": int(time.time() * 1000)}})

    async def touch(self, session_id: str) -> None:
        await self._sessions.update_one({"_id": session_id}, {"$set": {"updated_at": int(time.time() * 1000)}})

    async def delete(self, session_id: str) -> None:
        await self._sessions.delete_one({"_id": session_id})
