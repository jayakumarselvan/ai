import uuid

import pytest
from pymongo import MongoClient

MONGO_URI = "mongodb://127.0.0.1:27017"


@pytest.fixture(autouse=True)
def isolated_mongo_db(monkeypatch):
    """Point every test at its own throwaway MongoDB database and drop it afterwards."""
    name = f"watsonx_chatbot_test_{uuid.uuid4().hex[:12]}"
    monkeypatch.setenv("MONGODB_URI", MONGO_URI)
    monkeypatch.setenv("MONGODB_DB", name)
    yield name
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
    try:
        client.drop_database(name)
    except Exception:
        pass
    finally:
        client.close()
