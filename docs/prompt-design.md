# Prompt and Context Engineering Notes

## System prompt constraints
- Evidence-only analysis: the model must ground claims in retrieved resume chunks.
- Explicit unknowns: absent skills are labeled missing or not evidenced.
- Structured output: JSON schema-like contract supports predictable rendering.
- No fabricated credentials: the prompt explicitly forbids inventing skills, metrics, or experience.
- Low temperature: 0.2 reduces unnecessary variation.

## Retrieval strategy
- Word-based chunking: 180 words per chunk, 35-word overlap.
- Embedding model: text-embedding-3-small (configurable).
- Similarity: cosine similarity via normalized vectors and dot product.
- Top-k: 5 chunks are supplied to the model.
- Query: combines the job description with the specific dimensions being assessed.

## Evaluation strategy
The included benchmark measures Recall@3 against manually labeled relevant chunk indices. It does not evaluate factuality or final answer quality. A serious evaluation should add:
1. At least 50 diverse resume/JD pairs.
2. Human-labeled evidence spans and skill-gap labels.
3. Retrieval Recall@K and MRR.
4. Claim-level groundedness review.
5. JSON validity and completeness checks.
6. Prompt-version comparisons on a fixed held-out set.

## Design trade-off
This prototype uses an in-memory vector matrix instead of a vector database. That keeps setup simple for a small portfolio demo. A persistent vector store is unnecessary until corpus size and operational requirements justify it.
