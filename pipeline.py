import inspect
import io
import os
import time
from pathlib import Path
from typing import Literal

import chromadb
import pandas as pd
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

from tools import check_order_status

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

POLICY_PATH = BASE_DIR / "policy.txt"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "company_policies"

PRIMARY_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
MODEL_FALLBACKS = list(
    dict.fromkeys(
        [
            PRIMARY_MODEL,
            "gemini-3.5-flash",
            "gemini-3.6-flash",
            "gemini-2.5-flash-lite",
        ]
    )
)
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")

TOOL_REGISTRY = {
    "check_order_status": check_order_status,
}


class TicketTriage(BaseModel):
    category: Literal["billing", "shipping", "warranty", "cancellation", "account", "other"]
    priority: Literal["low", "medium", "high", "urgent"]
    summary: str = Field(description="One-line summary of the customer issue")
    suggested_reply: str = Field(description="Short, polite support response")


class PolicyResponse(BaseModel):
    answer: str
    grounded: bool = Field(description="True only if answered from retrieved policy chunks")
    sources_used: list[str] = Field(default_factory=list)


class LeadInfo(BaseModel):
    name: str | None = None
    company: str | None = None
    requirement: str
    urgency: str = "medium"


def get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")
    return genai.Client(api_key=api_key)


def _generate_with_retry(client: genai.Client, contents, config, retries: int = 2):
    last_err = None
    for model in MODEL_FALLBACKS:
        for attempt in range(retries):
            try:
                return client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
            except errors.APIError as exc:
                last_err = exc
                code = getattr(exc, "code", None)
                if code in (429, 500, 503, 504):
                    if attempt < retries - 1:
                        time.sleep(2**attempt)
                        continue
                    break
                raise
    raise last_err


class GeminiEmbeddingFunction(EmbeddingFunction[Documents]):
    def __init__(self, model: str = EMBEDDING_MODEL):
        self.model = model

    def __call__(self, input: Documents) -> Embeddings:
        client = get_client()
        texts = list(input)
        if not texts:
            return []
        res = client.models.embed_content(
            model=self.model,
            contents=texts,
        )
        return [list(emb.values) for emb in res.embeddings]


def _load_policy_chunks(policy_file: Path = POLICY_PATH) -> list[str]:
    if not policy_file.exists():
        return []
    raw = policy_file.read_text(encoding="utf-8")
    return [line.strip() for line in raw.splitlines() if line.strip()]


def build_or_refresh_vector_db(policy_file: Path = POLICY_PATH) -> chromadb.Collection:
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    embedding_fn = GeminiEmbeddingFunction()
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
    )

    chunks = _load_policy_chunks(policy_file)
    if not chunks:
        return collection

    ids = [f"policy_{i}" for i in range(len(chunks))]
    metadatas = [{"source": policy_file.name, "chunk_index": i} for i in range(len(chunks))]

    collection.upsert(ids=ids, documents=chunks, metadatas=metadatas)
    return collection


def retrieve_policy_context(question: str, top_k: int = 2) -> list[str]:
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    embedding_fn = GeminiEmbeddingFunction()
    try:
        collection = client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=embedding_fn,
        )
    except Exception:
        collection = build_or_refresh_vector_db()

    if collection.count() == 0:
        return []

    results = collection.query(
        query_texts=[question],
        n_results=min(top_k, collection.count()),
    )
    docs = results.get("documents") or [[]]
    return docs[0]


def triage_ticket(ticket_text: str, customer_tier: str = "standard") -> dict:
    client = get_client()
    prompt = (
        f"Customer tier: {customer_tier}\n"
        f"Ticket:\n{ticket_text}\n\n"
        "Classify the ticket and draft a concise support reply."
    )
    response = _generate_with_retry(
        client=client,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=TicketTriage,
            temperature=0.2,
        ),
    )
    parsed = TicketTriage.model_validate_json(response.text)
    return parsed.model_dump()


def policy_answer(question: str, top_k: int = 2) -> dict:
    retrieved_chunks = retrieve_policy_context(question=question, top_k=top_k)
    if not retrieved_chunks:
        return {
            "answer": "Policy document is empty or missing.",
            "grounded": False,
            "sources_used": [],
        }

    context_block = "\n".join(f"- {chunk}" for chunk in retrieved_chunks)
    client = get_client()
    prompt = (
        "Answer the user's question STRICTLY using the policy snippets below.\n"
        "If the answer is not present in the snippets, set grounded=false and say you don't know.\n\n"
        f"Policy Snippets:\n{context_block}\n\n"
        f"Question: {question}"
    )

    response = _generate_with_retry(
        client=client,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=PolicyResponse,
            temperature=0.1,
        ),
    )
    parsed = PolicyResponse.model_validate_json(response.text)
    data = parsed.model_dump()
    if not data["sources_used"]:
        data["sources_used"] = retrieved_chunks
    return data


def triage_rows(rows: list[dict], text_key: str = "ticket") -> list[dict]:
    output = []
    for row in rows:
        text = str(row.get(text_key) or row.get("description") or "")
        tier = str(row.get("tier") or "standard")
        result = triage_ticket(ticket_text=text, customer_tier=tier)
        output.append({**row, **result})
    return output


def _serialize_tool_result(result) -> dict:
    if isinstance(result, dict):
        return result
    if hasattr(result, "model_dump"):
        return result.model_dump()
    return {"result": str(result)}


def _safe_text(response) -> str:
    if response is None:
        return ""
    try:
        return response.text or ""
    except Exception:
        return ""


def agent_answer(question: str) -> dict:
    client = get_client()

    contents = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=question)],
        )
    ]

    system_instruction = (
        "You are a support assistant. For any order ID, shipping status, or ETA "
        "question, call check_order_status first. Never guess order details."
    )
    tools = [check_order_status]

    tools_called: list[str] = []
    response = None

    for i in range(3):
        turn_config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=tools,
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode="ANY" if i == 0 else "AUTO",
                )
            ),
            temperature=0.0,
        )
        response = _generate_with_retry(
            client=client,
            contents=contents,
            config=turn_config,
        )

        candidates = getattr(response, "candidates", None) or []
        candidate = candidates[0] if candidates else None
        candidate_content = getattr(candidate, "content", None) if candidate else None
        parts = getattr(candidate_content, "parts", None) or []

        fn_calls = [
            part.function_call
            for part in parts
            if getattr(part, "function_call", None) is not None
        ]

        if not fn_calls:
            return {
                "answer": _safe_text(response),
                "tools_called": list(dict.fromkeys(tools_called)),
            }

        contents.append(candidate_content)

        tool_response_parts = []
        for fc in fn_calls:
            name = getattr(fc, "name", None)
            args = dict(getattr(fc, "args", None) or {})
            if not name:
                continue

            tools_called.append(name)
            fn = TOOL_REGISTRY.get(name)
            if fn is None:
                payload = {"error": f"Unknown tool: {name}"}
            else:
                sig = inspect.signature(fn)
                valid_args = {k: v for k, v in args.items() if k in sig.parameters}
                payload = _serialize_tool_result(fn(**valid_args))

            tool_response_parts.append(
                types.Part.from_function_response(name=name, response=payload)
            )

        contents.append(types.Content(role="user", parts=tool_response_parts))

    return {
        "answer": _safe_text(response),
        "tools_called": list(dict.fromkeys(tools_called)),
    }


def extract_lead(text: str) -> dict:
    client = get_client()
    prompt = f"Extract lead details from this message:\n{text}"
    response = _generate_with_retry(
        client=client,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=LeadInfo,
            temperature=0.1,
        ),
    )
    return LeadInfo.model_validate_json(response.text).model_dump()


def clean_and_triage(csv_bytes: bytes, text_col: str = "message") -> bytes:
    df = pd.read_csv(io.BytesIO(csv_bytes))
    col = text_col if text_col in df.columns else df.columns[0]
    rows = df.to_dict(orient="records")
    triaged = triage_rows(rows=rows, text_key=col)
    out_df = pd.DataFrame(triaged)
    buf = io.BytesIO()
    out_df.to_csv(buf, index=False)
    return buf.getvalue()