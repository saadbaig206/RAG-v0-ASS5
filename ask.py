import json
import os
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

load_dotenv()

ROOT = Path(__file__).parent
DOCS, INDEX = ROOT / "documents", ROOT / "index.json"
CHUNK, OVERLAP, TOP_K, MIN_SIM = 800, 150, 5, 0.25
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
CFG = [CHUNK, OVERLAP, EMBED_MODEL]  # if these change, the index is rebuilt
IDK = "I don't know. The documents do not cover this."

SYSTEM = """Answer the question using ONLY the document chunks provided.
Cite only the chunk IDs whose text directly supports your answer.
If the chunks do not contain the answer, return an empty citations list.
Reply with JSON only: {"answer": "<text>", "citations": ["<chunk_id>", ...]}"""


def split(text):
    text = " ".join(text.split())
    pieces = (text[i:i + CHUNK] for i in range(0, max(len(text) - OVERLAP, 1), CHUNK - OVERLAP))
    return [p for p in pieces if p]


def build_index(model):
    records = []
    for path in sorted(DOCS.rglob("*")):
        if path.suffix in {".md", ".txt"}:
            for n, text in enumerate(split(path.read_text(encoding="utf-8")), 1):
                records.append({"source": path.name, "chunk_id": f"{path.stem}-{n:02d}", "text": text})
    vecs = model.encode([r["text"] for r in records], normalize_embeddings=True)
    INDEX.write_text(json.dumps({"cfg": CFG, "records": records, "vectors": vecs.tolist()}))
    print(f"Indexed {len(records)} chunks from {DOCS.name}/", file=sys.stderr)
    return records, vecs


def load_index(model):
    if INDEX.exists():
        data = json.loads(INDEX.read_text())
        if data["cfg"] == CFG:
            return data["records"], np.array(data["vectors"])
    return build_index(model)  # first run, or settings changed


def ask(question, records, vecs, model, client):
    scores = vecs @ model.encode(question, normalize_embeddings=True)
    top = np.argsort(scores)[::-1][:TOP_K]
    if scores[top[0]] < MIN_SIM:
        return IDK, []

    chunks = {records[i]["chunk_id"]: records[i] for i in top}
    context = "\n\n".join(f"[{cid}]\n{r['text']}" for cid, r in chunks.items())
    resp = client.chat.completions.create(
        model=LLM,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"CHUNKS:\n{context}\n\nQUESTION: {question}"},
        ],
    )
    out = json.loads(resp.choices[0].message.content)
    cited = [chunks[str(c)] for c in dict.fromkeys(out.get("citations", [])) if str(c) in chunks]
    return (out["answer"], cited) if cited else (IDK, [])


def main():
    if len(sys.argv) != 2:
        sys.exit('Usage: uv run ask.py "your question"')
    if not os.getenv("GROQ_API_KEY"):
        sys.exit("GROQ_API_KEY is missing. Add it to your .env file.")

    model = SentenceTransformer(EMBED_MODEL)
    records, vecs = load_index(model)
    client = OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url="https://api.groq.com/openai/v1")

    answer, cited = ask(sys.argv[1], records, vecs, model, client)
    print(f"Answer: {answer}")
    for r in cited:
        print(f"- {r['source']} ({r['chunk_id']})")


if __name__ == "__main__":
    main()