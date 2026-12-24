"""Small illustrative retrieval benchmark. Run: python evaluate.py
This evaluates retrieval only, not end-to-end LLM answer quality.
"""
import json
from pathlib import Path
from dotenv import load_dotenv
from rag import get_client, chunk_text, embed_texts

load_dotenv()

def main():
    dataset = json.loads(Path("eval/questions.json").read_text(encoding="utf-8"))
    client = get_client()
    total_hits = 0
    for item in dataset:
        chunks = chunk_text(item["resume"])
        vectors = embed_texts(client, chunks)
        query = embed_texts(client, [item["query"]])[0]
        ranked = (vectors @ query).argsort()[::-1][:3].tolist()
        hit = any(index in item["relevant_chunk_indices"] for index in ranked)
        total_hits += int(hit)
        print(f"{item['id']}: Recall@3 hit={hit}; retrieved={ranked}")
    print(f"Recall@3: {total_hits}/{len(dataset)} = {total_hits / max(1, len(dataset)):.1%}")
    print("Note: tiny illustrative dataset; not a production-quality benchmark.")

if __name__ == "__main__":
    main()
