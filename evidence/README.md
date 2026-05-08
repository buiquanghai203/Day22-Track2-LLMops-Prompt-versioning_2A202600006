# Evidence Notes

## RAGAS Result Analysis

Both prompt versions met the faithfulness target after revising the prompts to require strictly grounded answers.

Final scores:

| Metric | V1 | V2 |
|---|---:|---:|
| Faithfulness | 0.9500 | 0.9062 |
| Answer relevancy | 0.8672 | 0.8632 |
| Context recall | 0.9000 | 0.8700 |
| Context precision | 0.9439 | 0.9427 |

V1 performed better overall on faithfulness. The main reason is that V1 asks for 1-2 concise sentences and only facts explicitly stated in the retrieved context. This reduces unsupported claims and makes the generated answer easier for RAGAS to verify against the context.

V2 also improved after revision, but it still asks for a slightly more structured answer. That can introduce more claims per answer, which increases the chance that at least one claim is not directly supported by the retrieved context.

The first RAGAS run did not meet the faithfulness target because the prompts allowed longer explanatory answers. Those answers could be correct generally, but RAGAS penalizes claims that are not grounded in the retrieved context. The revised prompts improved faithfulness by making the answers more extractive and context-bound.

## Guardrails Summary

The PII validator detects and redacts email addresses, phone numbers, SSNs, and credit card numbers using regex patterns.

The JSON validator repairs common malformed JSON outputs, including markdown fences, single quotes, and trailing commas. If repair fails, it returns a fallback JSON object containing an error message and the raw output.
