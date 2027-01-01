"""Sub-task 1 spike: check watsonx.ai assumptions against a real account.

Usage (from backend/):
    python spike/spike.py                 # run all steps
    python spike/spike.py models chat     # run selected steps

Steps: models, chat, session, image
Reads settings from backend/.env. Never prints the API key or tokens.
"""

import json
import sys
import time
from pathlib import Path

import httpx
from dotenv import dotenv_values

ENV = dotenv_values(Path(__file__).resolve().parents[1] / ".env")
TIMEOUT = httpx.Timeout(60.0)
STEPS = ["models", "chat", "session", "image"]


def need(name: str) -> str:
    value = ENV.get(name)
    if not value:
        sys.exit(f"Missing {name} in backend/.env")
    return value


API_KEY = need("WATSONX_API_KEY")
ML_URL = need("WATSONX_URL").rstrip("/")
WX_URL = need("WATSONX_WX_URL").rstrip("/")
PROJECT_ID = need("WATSONX_PROJECT_ID")
VERSION = need("WATSONX_API_VERSION")


def show(title: str, data, limit: int = 1500) -> None:
    text = data if isinstance(data, str) else json.dumps(data, indent=2)
    print(f"\n=== {title} ===\n{text[:limit]}")


def fail(title: str, resp: httpx.Response) -> None:
    show(f"{title} FAILED ({resp.status_code})", resp.text[:800])


def get_token(client: httpx.Client) -> str:
    resp = client.post(
        "https://iam.cloud.ibm.com/identity/token",
        data={
            "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
            "apikey": API_KEY,
        },
        headers={"Accept": "application/json"},
    )
    resp.raise_for_status()
    return resp.json()["access_token"]


def step_models(client: httpx.Client, state: dict) -> None:
    for label, flt in [
        ("chat", "function_text_chat"),
        ("image chat", "function_image_chat"),
        ("autoai_rag", "function_autoai_rag"),
        ("embedding", "function_embedding"),
    ]:
        resp = client.get(
            f"{ML_URL}/ml/v1/foundation_model_specs",
            params={"version": VERSION, "filters": flt, "limit": 100},
        )
        if resp.status_code != 200:
            fail(f"models [{label}]", resp)
            continue
        ids = [m["model_id"] for m in resp.json().get("resources", [])]
        show(f"models [{label}] ({len(ids)})", ids)
        if label == "chat" and ids:
            state["chat_model"] = ids[0]

    resp = client.get(
        f"{ML_URL}/ml/v1/foundation_model_specs",
        params={"version": VERSION, "limit": 200},
    )
    if resp.status_code == 200:
        by_function: dict[str, list[str]] = {}
        for m in resp.json().get("resources", []):
            for fn in m.get("functions", []):
                by_function.setdefault(fn.get("id", "?"), []).append(m["model_id"])
        show("models per function", {fn: ids for fn, ids in sorted(by_function.items())}, limit=8000)
    else:
        fail("models (all)", resp)


def step_chat(client: httpx.Client, state: dict) -> None:
    model = state.get("chat_model") or ENV.get("SPIKE_CHAT_MODEL")
    if not model:
        print("\nchat: no model known. Run 'models' first or set SPIKE_CHAT_MODEL in .env")
        return
    body = {
        "model_id": model,
        "project_id": PROJECT_ID,
        "messages": [{"role": "user", "content": "Say hello in five words."}],
        "max_tokens": 50,
    }
    resp = client.post(
        f"{ML_URL}/ml/v1/text/chat_stream",
        params={"version": VERSION},
        json=body,
        headers={"Accept": "text/event-stream"},
    )
    if resp.status_code != 200:
        fail("chat_stream", resp)
        return
    lines = [ln for ln in resp.text.splitlines() if ln.strip()]
    show(f"chat_stream OK with {model} ({len(lines)} SSE lines, first 6)", "\n".join(lines[:6]))


def step_session(client: httpx.Client, state: dict) -> None:
    model = state.get("chat_model") or ENV.get("SPIKE_CHAT_MODEL") or "ibm/granite-3-8b-instruct"
    q = {"project_id": PROJECT_ID}
    resp = client.post(
        f"{WX_URL}/v1/prompt_sessions",
        params=q,
        json={"name": "spike-session", "description": "watsonx chatbot spike"},
    )
    if resp.status_code not in (200, 201):
        fail("prompt_sessions create", resp)
        return
    session = resp.json()
    session_id = session.get("id") or session.get("metadata", {}).get("id")
    show("prompt_sessions create OK", {"keys": list(session.keys()), "id": session_id})

    entry = {
        "name": "turn-1",
        "created_at": int(time.time() * 1000),
        "prompt": {"model_id": model, "data": {}},
    }
    resp = client.post(f"{WX_URL}/v1/prompt_sessions/{session_id}/entries", params=q, json=entry)
    if resp.status_code not in (200, 201):
        fail("entries create", resp)
    else:
        body = resp.json()
        entry_id = body.get("id") or body.get("metadata", {}).get("id")
        show("entries create OK", {"keys": list(body.keys()), "id": entry_id})

        now = int(time.time() * 1000)
        items = [
            {"type": "question", "content": "Hello?", "status": "ready", "timestamp": now},
            {"type": "answer", "content": "Hi there!", "status": "ready", "timestamp": now},
        ]
        url = f"{WX_URL}/v1/prompt_sessions/{session_id}/entries/{entry_id}/chat_items"
        variants = {
            "A: array, token_count on each item": [{**i, "token_count": 5} for i in items],
            "B: object with chat_items and token_count": {"chat_items": items, "token_count": 10},
        }
        for label, payload in variants.items():
            resp = client.post(url, params=q, json=payload)
            if resp.status_code in (200, 201, 204):
                print(f"\nchat_items add OK with variant {label}")
                later = int(time.time() * 1000)
                second = [
                    {"type": "question", "content": "Second?", "status": "ready", "timestamp": later, "token_count": 5},
                    {"type": "answer", "content": "Second answer", "status": "ready", "timestamp": later, "token_count": 5},
                ]
                resp2 = client.post(url, params=q, json=second)
                print(f"second pair on same entry -> {resp2.status_code}")
                if resp2.status_code not in (200, 201, 204):
                    fail("second chat_items", resp2)
                break
            fail(f"chat_items variant {label}", resp)
        resp = client.get(f"{WX_URL}/v1/prompt_sessions/{session_id}/entries/{entry_id}", params=q)
        if resp.status_code == 200:
            items_back = resp.json().get("prompt", {}).get("chat_items", [])
            show(f"single entry read back ({len(items_back)} chat_items)", resp.json(), limit=2500)
        else:
            fail("single entry read back", resp)

    resp = client.delete(f"{WX_URL}/v1/prompt_sessions/{session_id}", params=q)
    print(f"\nprompt_sessions delete -> {resp.status_code}")


def step_image(client: httpx.Client, state: dict) -> None:
    model = ENV.get("SPIKE_IMAGE_MODEL")
    if not model:
        print("\nimage: set SPIKE_IMAGE_MODEL in .env to a model id from your account, then rerun")
        return
    resp = client.post(
        f"{ML_URL}/ml/v1/text/image",
        params={"version": VERSION},
        json={
            "model_id": model,
            "project_id": PROJECT_ID,
            "input": "A small red house on a green hill",
            "parameters": {"width": 1024, "height": 1024},
        },
    )
    if resp.status_code != 200:
        fail("text/image", resp)
        return
    body = resp.json()
    summary = {k: (f"<{len(v)} chars>" if isinstance(v, str) and len(v) > 200 else v) for k, v in body.items()}
    show("text/image OK (long values shortened)", summary)


def main() -> None:
    wanted = sys.argv[1:] or STEPS
    unknown = [s for s in wanted if s not in STEPS]
    if unknown:
        sys.exit(f"Unknown step(s): {unknown}. Choose from {STEPS}")
    with httpx.Client(timeout=TIMEOUT) as client:
        token = get_token(client)
        print("IAM token OK")
        client.headers.update({"Authorization": f"Bearer {token}"})
        state: dict = {}
        funcs = {
            "models": step_models,
            "chat": step_chat,
            "session": step_session,
            "image": step_image,
        }
        for name in STEPS:
            if name in wanted:
                try:
                    funcs[name](client, state)
                except httpx.HTTPError as exc:
                    print(f"\n{name}: network error: {type(exc).__name__}")


if __name__ == "__main__":
    main()
