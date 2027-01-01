"""Live spike for sub-task 7: upload a tiny PDF, run text extraction, read the result, clean up.

Run from backend/:  .venv/bin/python -m spike.extract_spike
Prints status codes and the extracted text only. It never prints credentials.
"""

import asyncio
import json
import uuid

from app.config import get_settings
from app.cos import SpaceStorage
from app.watsonx import WatsonxClient


def tiny_pdf(text: str) -> bytes:
    stream = f"BT /F1 18 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return out


async def main() -> None:
    settings = get_settings()
    client = WatsonxClient(settings)
    storage = SpaceStorage(client, settings.watsonx_space_id, settings.iam_url, settings.cos_bucket)
    doc_id = uuid.uuid4().hex
    source_key = f"chatbot/uploads/{doc_id}.pdf"
    result_key = f"chatbot/results/{doc_id}.md"
    try:
        await storage.upload(source_key, tiny_pdf("The secret code word is PINEAPPLE-42."), "application/pdf")
        print("uploaded")
        connection_id = await storage.connection_id()
        print("connection ready")
        bucket = (await storage.bucket()).bucket
        body = {
            "space_id": settings.watsonx_space_id,
            "document_reference": {
                "type": "connection_asset",
                "connection": {"id": connection_id},
                "location": {"file_name": source_key, "bucket": bucket},
            },
            "results_reference": {
                "type": "connection_asset",
                "connection": {"id": connection_id},
                "location": {"file_name": result_key, "bucket": bucket},
            },
            "parameters": {"requested_outputs": ["md"]},
        }
        resp = await client.request("POST", "ml", "/ml/v1/text/extractions", json=body)
        job = resp.json()
        job_id = job["metadata"]["id"]
        print("started", resp.status_code, job.get("entity", {}).get("results", {}).get("status"))
        for _ in range(60):
            await asyncio.sleep(3)
            details = (
                await client.request("GET", "ml", f"/ml/v1/text/extractions/{job_id}", params={"space_id": settings.watsonx_space_id})
            ).json()
            results = details["entity"]["results"]
            print("status", results.get("status"))
            if results.get("status") in ("completed", "failed"):
                print(json.dumps({k: v for k, v in details["entity"].items() if k == "results_reference"}, indent=1))
                if results.get("status") == "failed":
                    print(json.dumps(results.get("error"), indent=1))
                break
        else:
            print("timed out")
            return
        if results.get("status") == "completed":
            actual_key = details["entity"]["results_reference"]["location"]["file_name"]
            text = (await storage.download(actual_key)).decode("utf-8", "replace")
            print("result key:", actual_key)
            print("result text:", text[:300])
        await client.request(
            "DELETE", "ml", f"/ml/v1/text/extractions/{job_id}", params={"space_id": settings.watsonx_space_id, "hard_delete": "true"}
        )
        print("job deleted")
    finally:
        for key in (source_key, result_key):
            try:
                await storage.delete(key)
            except Exception as exc:  # cleanup is best effort
                print("cleanup skipped", type(exc).__name__)
        await client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
