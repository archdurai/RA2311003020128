# CareerLens AI — RAG Resume & Job Description Analyzer

CareerLens AI is a Retrieval-Augmented Generation (RAG) application that compares a resume with a job description, retrieves relevant evidence from the resume, and uses an LLM to produce a grounded match analysis with citations.

## Why this is an LLM project
- **LLM integration:** OpenAI Chat Completions API for structured analysis.
- **RAG / context engineering:** resume text is chunked, embedded, ranked by cosine similarity, and only the most relevant chunks are supplied as context.
- **Prompt engineering:** a constrained system prompt requires evidence-backed claims, explicit unknowns, and JSON output.
- **Tool integration:** deterministic skill-overlap and keyword analysis runs alongside the LLM, rather than asking the model to invent scores.
- **Evaluation:** a small labeled question set checks retrieval hit rate and answer grounding signals.

## Run locally
1. Python 3.10+
2. `python -m venv .venv` and activate it.
3. `pip install -r requirements.txt`
4. Copy `.env.example` to `.env` and add your OpenAI API key.
5. Run `streamlit run app.py`.

The app accepts pasted resume text and a job description. It does not upload or persist user documents; the text is processed in the current app session and sent to the configured OpenAI API for analysis.

## Evaluate retrieval
Run `python evaluate.py`. The script uses the same chunking and embedding retrieval pipeline and reports Recall@K against the small example evaluation set. Add representative examples before claiming benchmark performance.

## Architecture
1. Extract plain text from user-pasted resume input.
2. Split resume into overlapping chunks.
3. Embed chunks with `text-embedding-3-small`.
4. Retrieve top-k chunks for the job description and analysis query.
5. Calculate deterministic skill overlap.
6. Pass retrieved context, job description, and skill overlap to the LLM with a strict evidence-grounded prompt.
7. Display structured analysis, missing skills, recommendations, and resume evidence.

## Limitations
- This is a portfolio prototype, not a validated hiring or ATS scoring system.
- Results depend on the quality of the pasted text and the model response.
- The example evaluation set is illustrative and too small to establish production accuracy.
- Do not submit sensitive personal information unless you are comfortable sending it to the configured API provider.

## Suggested next steps
- Add PDF/DOCX parsing with file-size and type validation.
- Add a human-reviewed evaluation set and compare prompt versions.
- Add reranking and a persistent vector store only if the use case needs them.
- Add tests for malformed model output and retrieval edge cases.

## One-line project description
A RAG-powered career assistant that retrieves resume evidence and uses an LLM to generate grounded job-fit analysis, skill-gap insights, and targeted improvement suggestions.
