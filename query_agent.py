"""
query_agent.py
--------------
Agentic RAG for the diamond knowledge base.

Two-stage pipeline per query:
  1. Filter extraction  — Groq LLM reads the query and outputs structured
                          Pinecone metadata filters (shape, color, carat
                          range, price ceiling, etc.)
  2. Retrieve + Answer  — embed the query, hit Pinecone with those filters,
                          pass the top-k chunks to Groq to generate the answer

Usage
-----
    python query_agent.py                        # interactive CLI
    python query_agent.py -q "your question"     # single shot
    python query_agent.py --no-filter            # skip filter extraction (debug)
"""

import json
import os
import re
import argparse
from pathlib import Path

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
from groq import Groq

# ── Config ─────────────────────────────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).parent
load_dotenv(SCRIPT_DIR / ".env")

PINECONE_API_KEY = os.environ["PINECONE_API_KEY"]
INDEX_NAME       = os.environ.get("PINECONE_INDEX", "diamond-kb")
GROQ_API_KEY     = os.environ["GROQ_API_KEY"]

EMBED_MODEL      = "BAAI/bge-base-en-v1.5"
# Prefix required by BGE on queries (NOT on documents at index time)
QUERY_PREFIX     = "Represent this sentence for searching relevant passages: "

GROQ_MODEL       = "llama-3.3-70b-versatile"
TOP_K            = 8       # chunks returned from Pinecone
TOP_K_FALLBACK   = 12      # used when filters eliminate too many results


# ── System prompts ─────────────────────────────────────────────────────────────

FILTER_SYSTEM = """\
You are a diamond inventory assistant. Extract structured search filters from the user's query.

Return a JSON object with any of these keys that are clearly stated or implied by the query.
Omit keys that are not mentioned. Do not guess.

{
  "doc_type":        "diamond_record" | "domain_knowledge" | null,
  "supplier":        "GLOWSTAR" | "RATNAKALA" | "VAIBHAV" | "ZHAVERI",
  "shape":           "RBC" | "ROUND" | "EM" | "PR" | "OV" | "MQ" | "PS" | "CU" | "AS" | "HT",
  "color":           single grade string e.g. "G", or list e.g. ["G","H"],
  "clarity":         single grade string e.g. "VS1", or list,
  "cut":             "EX" | "VG" | "GD",
  "polish":          "EX" | "VG" | "GD",
  "symmetry":        "EX" | "VG" | "GD",
  "fluorescence":    "NONE" | "NON" | "FNT" | "MED" | "STG",
  "lab":             "GIA" | "IGI" | "HRD",
  "carat_min":       number,
  "carat_max":       number,
  "price_min":       number,
  "price_max":       number,
  "ppc_min":         number,
  "ppc_max":         number,
  "availability":    "AV",
  "origin":          string,
  "location":        string
}

Rules:
- For grading/education questions ("what is SI2", "explain fluorescence") → set doc_type = "domain_knowledge"
- For inventory/pricing questions → set doc_type = "diamond_record"
- For mixed or comparison questions → omit doc_type to search both
- "triple excellent" or "EX/EX/EX" or "3EX" → set cut, polish, symmetry all to "EX"
- "no fluorescence" → fluorescence = "NONE"
- "round" maps to shape "RBC"
- Respond with ONLY valid JSON, no explanation.
"""

ANSWER_SYSTEM = """\
You are an expert diamond industry assistant with access to a live inventory and comprehensive \
grading knowledge. Answer the user's question using the retrieved context below.

Guidelines:
- For inventory questions: list matching stones with their key attributes and prices. \
  Be specific — include stone ID, carat, color, clarity, cut grades, price/ct, and total price.
- For grading/industry questions: give a clear, expert explanation.
- For comparison questions: compare concisely and recommend.
- If the context does not contain enough information to answer, say so clearly.
- Use dollar signs and format prices with commas. Show rap discount as a percentage.
- Keep answers focused and practical — this is a B2B diamond trading tool.
"""


# ── DiamondAgent ──────────────────────────────────────────────────────────────

class DiamondAgent:

    def __init__(self):
        print("Loading embedding model...")
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.index    = Pinecone(api_key=PINECONE_API_KEY).Index(INDEX_NAME)
        self.groq     = Groq(api_key=GROQ_API_KEY)
        print("Ready.\n")

    # ── Embedding ──────────────────────────────────────────────────────────────

    def embed(self, text: str) -> list[float]:
        vec = self.embedder.encode(
            QUERY_PREFIX + text,
            normalize_embeddings=True,
        )
        return vec.tolist()

    # ── Filter extraction ──────────────────────────────────────────────────────

    def extract_filters(self, query: str) -> dict:
        """Ask Groq to pull structured filters out of the natural-language query."""
        resp = self.groq.chat.completions.create(
            model=GROQ_MODEL,
            temperature=0,
            messages=[
                {"role": "system",  "content": FILTER_SYSTEM},
                {"role": "user",    "content": query},
            ],
        )
        raw = resp.choices[0].message.content.strip()

        # Strip markdown code fences if present
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}

    # ── Build Pinecone filter ──────────────────────────────────────────────────

    @staticmethod
    def build_pinecone_filter(extracted: dict) -> dict:
        """Convert the LLM's extracted params into a Pinecone metadata filter."""
        f = {}

        # doc_type
        if "doc_type" in extracted:
            f["doc_type"] = {"$eq": extracted["doc_type"]}

        # Exact-match string fields
        for field in ("supplier", "lab", "cut", "polish", "symmetry",
                      "fluorescence", "availability", "origin", "location"):
            if field in extracted:
                f[field] = {"$eq": extracted[field].upper()}

        # Color / clarity — allow single value or list
        for field in ("color", "clarity", "shape"):
            if field in extracted:
                val = extracted[field]
                if isinstance(val, list):
                    f[field] = {"$in": [v.upper() for v in val]}
                else:
                    f[field] = {"$eq": val.upper()}

        # Numeric ranges
        carat_filter = {}
        if "carat_min" in extracted:
            carat_filter["$gte"] = float(extracted["carat_min"])
        if "carat_max" in extracted:
            carat_filter["$lte"] = float(extracted["carat_max"])
        if carat_filter:
            f["carat"] = carat_filter

        ppc_filter = {}
        if "ppc_min" in extracted:
            ppc_filter["$gte"] = float(extracted["ppc_min"])
        if "ppc_max" in extracted:
            ppc_filter["$lte"] = float(extracted["ppc_max"])
        if ppc_filter:
            f["price_per_carat"] = ppc_filter

        price_filter = {}
        if "price_min" in extracted:
            price_filter["$gte"] = float(extracted["price_min"])
        if "price_max" in extracted:
            price_filter["$lte"] = float(extracted["price_max"])
        if price_filter:
            f["price"] = price_filter

        return f

    # ── Retrieval ──────────────────────────────────────────────────────────────

    def retrieve(self, query: str, pinecone_filter: dict, top_k: int = TOP_K) -> list:
        vec = self.embed(query)

        results = self.index.query(
            vector=vec,
            top_k=top_k,
            filter=pinecone_filter if pinecone_filter else None,
            include_metadata=True,
        )
        matches = results.matches

        # If filters were too restrictive and returned nothing, fall back without them
        if not matches and pinecone_filter:
            print("  (No results with filters — retrying without metadata filters)")
            results = self.index.query(
                vector=vec,
                top_k=TOP_K_FALLBACK,
                include_metadata=True,
            )
            matches = results.matches

        return matches

    # ── Answer generation ──────────────────────────────────────────────────────

    def answer(self, query: str, matches: list) -> str:
        if not matches:
            return "No relevant documents found in the knowledge base for that query."

        context_parts = []
        for i, m in enumerate(matches, 1):
            score    = m.score
            metadata = m.metadata or {}
            text     = metadata.get("text", "")

            doc_type = metadata.get("doc_type", "unknown")
            header   = f"[{i}] {doc_type.upper()} (score: {score:.3f})"
            context_parts.append(f"{header}\n{text}")

        context = "\n\n---\n\n".join(context_parts)

        resp = self.groq.chat.completions.create(
            model=GROQ_MODEL,
            temperature=0.2,
            messages=[
                {"role": "system",  "content": ANSWER_SYSTEM},
                {"role": "user",    "content": f"Context:\n{context}\n\nQuestion: {query}"},
            ],
        )
        return resp.choices[0].message.content.strip()

    # ── Full pipeline ──────────────────────────────────────────────────────────

    def query(self, user_query: str, use_filters: bool = True, verbose: bool = False) -> str:
        extracted      = {}
        pinecone_filter = {}

        if use_filters:
            extracted       = self.extract_filters(user_query)
            pinecone_filter = self.build_pinecone_filter(extracted)

        if verbose:
            print(f"  Extracted filters : {json.dumps(extracted, indent=2)}")
            print(f"  Pinecone filter   : {json.dumps(pinecone_filter, indent=2)}")

        matches = self.retrieve(user_query, pinecone_filter)

        if verbose:
            print(f"  Retrieved {len(matches)} chunks")
            for m in matches:
                md = m.metadata or {}
                print(f"    [{m.score:.3f}] {m.id}  ({md.get('doc_type','?')})")

        return self.answer(user_query, matches)


# ── Text needs to be stored retrievably ───────────────────────────────────────
# Pinecone does not return the original vector text by default — we need to
# re-attach it from the local JSONL file so the LLM gets the full document.

def attach_texts(matches: list, id_to_text: dict[str, str]) -> list:
    for m in matches:
        doc_id = m.id
        if doc_id in id_to_text:
            if m.metadata is None:
                m.metadata = {}
            m.metadata["text"] = id_to_text[doc_id]
    return matches


def load_id_to_text(kb_path: Path) -> dict[str, str]:
    mapping = {}
    if kb_path.exists():
        with open(kb_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    doc = json.loads(line)
                    mapping[doc["id"]] = doc["text"]
    return mapping


# ── Patch agent to attach texts ────────────────────────────────────────────────

class DiamondAgentWithTexts(DiamondAgent):

    def __init__(self):
        super().__init__()
        kb_path = SCRIPT_DIR / "kb_documents.jsonl"
        print(f"Loading document texts from {kb_path.name}...")
        self.id_to_text = load_id_to_text(kb_path)
        print(f"  {len(self.id_to_text)} documents indexed.\n")

    def retrieve(self, query: str, pinecone_filter: dict, top_k: int = TOP_K) -> list[dict]:
        matches = super().retrieve(query, pinecone_filter, top_k)
        return attach_texts(matches, self.id_to_text)


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Diamond RAG agent.")
    parser.add_argument("-q", "--query",     help="Single query (non-interactive mode).")
    parser.add_argument("--no-filter",  action="store_true", help="Disable filter extraction.")
    parser.add_argument("--verbose",    action="store_true", help="Show filters and retrieved chunks.")
    args = parser.parse_args()

    agent = DiamondAgentWithTexts()
    use_filters = not args.no_filter

    if args.query:
        print(f"Q: {args.query}\n")
        answer = agent.query(args.query, use_filters=use_filters, verbose=args.verbose)
        print(answer)
        return

    # Interactive loop
    print("Diamond RAG Agent — type your question, or 'quit' to exit.")
    print("Flags: prefix with '!v' for verbose, '!nf' to skip filters.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            break

        verbose    = "!v"  in user_input
        no_filters = "!nf" in user_input
        clean_q    = user_input.replace("!v", "").replace("!nf", "").strip()

        print()
        answer = agent.query(
            clean_q,
            use_filters=not no_filters and use_filters,
            verbose=verbose,
        )
        print(f"\nAgent: {answer}\n")


if __name__ == "__main__":
    main()