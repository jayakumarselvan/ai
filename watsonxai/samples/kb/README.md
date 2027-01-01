# Sample knowledge base

A made-up company, "Northwind Trails", so a model cannot answer from general knowledge. If an answer matches
these files, it came from the knowledge base.

| File | Upload as |
| --- | --- |
| `employee-handbook.md` | Document |
| `product-faq.md` | Document |
| `it-security-policy.md` | Document |
| `benchmark.json` | Benchmark |

`benchmark.json` has 12 questions, 4 per document. Each one lists the file its answer comes from in
`correct_answer_document_ids`. Those names must match the uploaded file names exactly.

## Test without cost (no run)

1. Start the backend and frontend, then open the app and click **Knowledge base**.
2. Upload the three `.md` files with **Add a document** and `benchmark.json` with **Add the benchmark**.
   Each should appear in its list.
3. Try the checks: upload a `.exe` or a broken JSON as the benchmark. Both must be refused with a clear message.
4. Remove one file and upload it again. The **Start run** button stays disabled until there is at least one
   document, a benchmark and a run name.

## Test the full flow (billed run)

AutoAI RAG runs are billed by watsonx.ai (capacity unit hours plus resource units per 1,000 tokens). Start only
when you accept that cost. The run is capped at 4 patterns.

1. Enter a run name, for example `northwind-test`, pick **Faithfulness**, and click **Start run**. Confirm
   the billed-run dialog.
2. The run goes queued, pending, running, completed. The page refreshes every 10 seconds. Click **Show results**
   to see each pattern and its scores. Expect several minutes to an hour.
3. When the run shows **Ready to chat**, go back to the chat and switch to **Chat with my docs**. Pick the run.
4. Ask the questions below.

### Questions that the documents answer

| Ask | Expected answer |
| --- | --- |
| How many vacation days do I get? | 22 days |
| How long does the Ember stove need to boil a litre of water? | 3.5 minutes |
| What are the approved MFA methods? | Authenticator app and hardware keys, no text messages |
| What is the password expiry? | Every 180 days |
| Do I need a doctor's note for 2 sick days? | No, only after 3 consecutive days |
| Can I fly premium economy to a 7 hour destination? | Yes, flights over 6 hours may be premium economy |

### Questions that the documents do not answer

| Ask | Good behaviour |
| --- | --- |
| Who is the CEO of Northwind Trails? | Says it has no answer in the documents |
| What is the capital of France? | Does not answer from general knowledge, or says it is not in the documents |

If the model answers these from its own knowledge, the pattern is not grounded. Try a run that optimizes for
**Answer correctness** and compare.

## Clean up

The run deploys an AI service. Delete the run from the **Runs** list with the trash button when you are done.
That also deletes its deployment, so nothing keeps running.
