import json
import os
import re
from typing import List, Dict, Any

import numpy as np
from openai import OpenAI

CHUNK_WORDS = 180
CHUNK_OVERLAP = 35
TOP_K = 5

SYSTEM_PROMPT = """You are CareerLens, a careful resume-to-job-description analyst.
Use ONLY the supplied resume evidence and job description. Do not invent experience,
tools, certifications, metrics, or achievements. Distinguish explicit evidence from
reasonable inference. If evidence is absent, say "Not evidenced in the supplied resume".
Return valid JSON only with this schema:
{
 "overall_assessment": "2-4 sentence evidence-based assessment",
 "strengths": [{"point": "...", "resume_evidence": "..."}],
 "gaps": [{"requirement": "...", "status": "Missing|Partial", "evidence": "..."}],
 "improvements": ["specific truthful action"],
 "interview_focus": ["topic"],
 "caveat": "This is an informational comparison, not an employer ATS score."
}
Never recommend adding a skill or achievement unless it is true. Do not produce a numeric
ATS score. Keep claims traceable to the supplied resume chunks.
"""

def chunk_text(text: str, size: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP) -> List[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(1, size - overlap)
    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + size])
        if chunk:
            chunks.append(chunk)
        if start + size >= len(words):
            break
    return chunks

def get_client() -> OpenAI:
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is missing. Add it to your .env file.")
    return OpenAI(api_key=key)

def embed_texts(client: OpenAI, texts: List[str]) -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype=np.float32)
    model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    response = client.embeddings.create(model=model, input=texts)
    vectors = [item.embedding for item in response.data]
    matrix = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)

def retrieve(client: OpenAI, resume: str, query: str, top_k: int = TOP_K):
    chunks = chunk_text(resume)
    if not chunks:
        return []
    vectors = embed_texts(client, chunks)
    query_vector = embed_texts(client, [query])[0]
    scores = vectors @ query_vector
    indices = np.argsort(scores)[::-1][:min(top_k, len(chunks))]
    return [{"chunk": chunks[int(i)], "score": float(scores[int(i)]), "index": int(i)}
            for i in indices]

def keyword_overlap(resume: str, job_description: str) -> Dict[str, Any]:
    stop = {"and", "the", "for", "with", "you", "are", "our", "this", "that",
            "from", "will", "have", "has", "your", "not", "but", "all", "can",
            "who", "what", "when", "where", "into", "using", "use", "work"}
    def terms(text):
        return {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9+#.]{1,}", text)
                if w.lower() not in stop}
    resume_terms, jd_terms = terms(resume), terms(job_description)
    matched = sorted(resume_terms & jd_terms)
    missing = sorted(jd_terms - resume_terms)
    return {"matched_terms": matched[:60], "potential_gaps": missing[:60],
            "overlap_ratio": round(len(resume_terms & jd_terms) / max(1, len(jd_terms)), 3)}

def analyze(resume: str, job_description: str) -> Dict[str, Any]:
    client = get_client()
    query = "Key qualifications, required skills, tools, responsibilities and experience in this job description: " + job_description
    evidence = retrieve(client, resume, query)
    if not evidence:
        raise ValueError("The resume text is empty.")
    overlap = keyword_overlap(resume, job_description)
    context = "\n\n".join(
        f"[Resume chunk {item['index'] + 1}; similarity {item['score']:.3f}]\n{item['chunk']}"
        for item in evidence
    )
    user_prompt = f"""JOB DESCRIPTION:
{job_description}

RETRIEVED RESUME EVIDENCE:
{context}

DETERMINISTIC KEYWORD OVERLAP (supporting signal only; not an ATS score):
{json.dumps(overlap, ensure_ascii=False)}

Analyze fit using the required JSON schema. Cite the supplied resume evidence in each strength.
Do not treat keyword overlap as proof of competence."""
    model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
    response = client.chat.completions.create(
        model=model,
        temperature=0.2,
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": user_prompt}],
    )
    result = json.loads(response.choices[0].message.content)
    result["retrieved_evidence"] = evidence
    result["keyword_analysis"] = overlap
    return result
