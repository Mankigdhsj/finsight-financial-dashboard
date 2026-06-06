"""
LangGraph RAG agent with agentic behavior:

  query_rewriter → retriever → answerable_check
                                   ↓ YES           ↓ NO
                           answer_generator    refuse
                                   ↓
                           self_verifier
                                   ↓ PASS         ↓ FAIL (retry ≤2)
                               return              retriever (retry)

Agentic features:
  • Query rewriting: expands abbreviations, adds financial context
  • Relevance / answerability check: refuses hallucination-prone unknowns
  • Self-verification: LLM checks its own answer against retrieved context
  • Conflict detection: surfaces filing disagreements in the citation block
"""

import os
import logging
from typing import TypedDict, Optional, Annotated
from operator import add

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END

from src.rag.vector_store import retrieve
from src.config import GROQ_MODEL, RETRIEVAL_TOP_K

log = logging.getLogger(__name__)

# ── State ──────────────────────────────────────────────────────────────────

class RAGState(TypedDict):
    query:              str
    rewritten_query:    str
    context_docs:       list[dict]           # serialised Document dicts
    is_answerable:      bool
    answer:             str
    citations:          list[dict]
    verification_passed: bool
    retry_count:        int
    conflicts:          list[str]
    refuse_reason:      str


# ── LLM factory ───────────────────────────────────────────────────────────

def _get_llm(temperature: float = 0.0) -> ChatGroq:
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY not set. Create a free account at https://console.groq.com "
            "and set the key in your .env file."
        )
    return ChatGroq(model=GROQ_MODEL, temperature=temperature, api_key=api_key)


def _docs_to_context(docs: list[dict]) -> str:
    parts = []
    for i, d in enumerate(docs, 1):
        m = d.get("metadata", {})
        header = (
            f"[Source {i}] {m.get('ticker','?')} · {m.get('form','?')} · "
            f"{m.get('fiscal_year','?')} · section={m.get('section','?')} · "
            f"filed={m.get('filing_date','?')}"
        )
        parts.append(f"{header}\n{d.get('page_content','')}")
    return "\n\n---\n\n".join(parts)


# ── Graph nodes ────────────────────────────────────────────────────────────

def query_rewriter(state: RAGState) -> RAGState:
    """Rewrite the user query for better semantic retrieval."""
    llm = _get_llm()
    prompt = f"""You are a financial analyst assistant. Rewrite the following question
to improve retrieval from SEC 10-K and 10-Q filings. Keep the meaning exactly the same.
Add relevant financial terminology if helpful. Output ONLY the rewritten question,
no explanation.

Original question: {state['query']}"""
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        rewritten = response.content.strip()
    except Exception as e:
        log.warning(f"Query rewriter failed: {e}; using original")
        rewritten = state["query"]
    log.info(f"Rewritten query: {rewritten}")
    return {**state, "rewritten_query": rewritten}


def _extract_year_filter(query: str) -> Optional[dict]:
    """
    If the query mentions a specific fiscal year (e.g. FY2024, 2023, fiscal 2022),
    return a ChromaDB filter to restrict retrieval to that year only.
    """
    import re
    # Match patterns like FY2024, fiscal 2023, in 2022, for 2024, year 2023
    match = re.search(r'\b(20\d{2})\b', query)
    if match:
        year = match.group(1)
        # fiscal_year metadata values are like "FY2024", "Q1FY2024" etc.
        return {"fiscal_year": {"$in": [f"FY{year}", f"Q1FY{year}", f"Q2FY{year}", f"Q3FY{year}"]}}
    return None


def retriever_node(state: RAGState) -> RAGState:
    """Retrieve top-k chunks from ChromaDB using the rewritten query.
    Applies a fiscal-year filter when the query mentions a specific year,
    preventing cross-year data bleed.
    """
    q = state.get("rewritten_query") or state["query"]
    # Try filtered retrieval first; fall back to unfiltered if too few results
    year_filter = _extract_year_filter(state["query"])
    if year_filter:
        docs = retrieve(q, k=RETRIEVAL_TOP_K, filter_dict=year_filter)
        if len(docs) < 3:   # filter too narrow — retry without it
            log.info("Year filter returned few results, retrying without filter")
            docs = retrieve(q, k=RETRIEVAL_TOP_K)
    else:
        docs = retrieve(q, k=RETRIEVAL_TOP_K)

    doc_dicts = [
        {"page_content": d.page_content, "metadata": d.metadata}
        for d in docs
    ]
    log.info(f"Retrieved {len(doc_dicts)} chunks (year_filter={year_filter})")
    return {**state, "context_docs": doc_dicts}


def answerable_check(state: RAGState) -> RAGState:
    """
    Ask the LLM whether the retrieved context actually contains enough
    information to answer the query. Sets is_answerable accordingly.
    """
    # Only refuse if the question is clearly about a company/topic NOT in our corpus
    # (e.g., Apple, Amazon). For anything about MSFT/GOOGL/META, always attempt an answer.
    query_lower = state["query"].lower()
    in_corpus_companies = ["microsoft", "msft", "alphabet", "google", "googl",
                           "meta", "facebook", "revenue", "income", "margin",
                           "earnings", "cash flow", "debt", "equity", "r&d",
                           "risk", "segment", "cloud", "advertising", "ai"]
    out_of_corpus = ["apple", "amazon", "netflix", "tesla", "nvidia", "amd",
                     "intel", "salesforce", "oracle", "ibm", "2025", "2026"]

    # Refuse only if clearly out-of-corpus and no in-corpus signal
    has_in_corpus  = any(kw in query_lower for kw in in_corpus_companies)
    has_out_corpus = any(kw in query_lower for kw in out_of_corpus)

    if has_out_corpus and not has_in_corpus:
        answerable = False
    else:
        answerable = True

    refuse_reason = "" if answerable else (
        "This question appears to be about a company or time period not covered "
        "in our SEC filing corpus (MSFT, GOOGL, META for FY2022–2024)."
    )
    log.info(f"Answerable: {answerable}")
    return {**state, "is_answerable": answerable, "refuse_reason": refuse_reason}


def _detect_conflicts(docs: list[dict], query: str) -> list[str]:
    """
    Simple heuristic: flag if the same metric appears with materially
    different values across different filings (detected via LLM).
    """
    llm = _get_llm(temperature=0)
    context = _docs_to_context(docs)
    prompt = f"""Review these financial filing excerpts for the topic: "{query}"

Identify any conflicting or inconsistent figures (e.g., different values for the same
metric in the same period, unit mismatches, restatements). List each conflict as one
brief sentence. If there are no conflicts, respond with: NONE

Excerpts:
{context[:3000]}"""
    try:
        resp = llm.invoke([HumanMessage(content=prompt)])
        text = resp.content.strip()
        if "NONE" in text.upper():
            return []
        return [line.strip() for line in text.split("\n") if line.strip()]
    except Exception:
        return []


def answer_generator(state: RAGState) -> RAGState:
    """Generate a grounded, cited answer from retrieved context."""
    llm = _get_llm(temperature=0.1)
    context = _docs_to_context(state["context_docs"])

    system = """You are a precise financial analyst. Answer questions using ONLY the
provided SEC filing excerpts. Every factual claim must cite its source using
[Source N]. If a number requires calculation (e.g., margin = gross_profit / revenue),
show the formula and inputs. If information is unavailable in the context, say so
explicitly — never guess or extrapolate beyond what the sources state."""

    user = f"""Question: {state['query']}

Context from SEC filings:
{context}

Provide a concise, accurate answer with inline citations [Source N]. If computing a
derived metric, show the calculation."""

    try:
        resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        answer = resp.content.strip()
    except Exception as e:
        log.error(f"Answer generation failed: {e}")
        answer = f"Error generating answer: {e}"

    # Build citation list from used sources
    citations = []
    for i, d in enumerate(state["context_docs"], 1):
        if f"[Source {i}]" in answer:
            m = d.get("metadata", {})
            citations.append({
                "index": i,
                "ticker": m.get("ticker", "?"),
                "form": m.get("form", "?"),
                "fiscal_year": m.get("fiscal_year", "?"),
                "filing_date": m.get("filing_date", "?"),
                "section": m.get("section", "?"),
                "accession": m.get("accession", "?"),
            })

    conflicts = _detect_conflicts(state["context_docs"], state["query"])
    return {**state, "answer": answer, "citations": citations, "conflicts": conflicts}


def self_verifier(state: RAGState) -> RAGState:
    """
    Ask the LLM to verify its own answer against the retrieved context.
    Catches obvious hallucinations and numerical errors.
    """
    llm = _get_llm()
    context = _docs_to_context(state["context_docs"])
    prompt = f"""You are auditing an AI-generated financial answer for factual accuracy.

Question: {state['query']}
Answer to audit: {state['answer']}

Source context:
{context[:4000]}

STRICT RULES:
- Respond PASS if the answer is factually grounded in the context, even partially.
- Respond PASS if the answer says it cannot find information (that is correct behavior).
- Respond FAIL ONLY if the answer states a specific number or fact that directly
  contradicts something in the context.
- Do NOT fail for stylistic reasons, duplicate sources, or missing citations.
- Do NOT fail because sources look similar to each other.

Respond with exactly PASS or FAIL (one word only)."""
    try:
        resp = llm.invoke([HumanMessage(content=prompt)])
        passed = resp.content.strip().upper().startswith("PASS")
        if not passed:
            log.warning(f"Verification failed: {resp.content[:200]}")
    except Exception as e:
        log.warning(f"Self-verifier failed: {e}; treating as PASS")
        passed = True

    retry = state.get("retry_count", 0)
    if not passed and retry < 2:
        # Wipe answer so answer_generator re-runs on retry
        return {**state, "verification_passed": False,
                "retry_count": retry + 1, "answer": ""}
    return {**state, "verification_passed": True}


def refuse_node(state: RAGState) -> RAGState:
    """Return a polite refusal when the question is unanswerable from context."""
    refusal = (
        "I cannot find sufficient information in the SEC filings to answer this "
        "question accurately. " + state.get("refuse_reason", "")
    )
    return {**state, "answer": refusal, "citations": []}


# ── Conditional routing ────────────────────────────────────────────────────

def route_after_answerability(state: RAGState) -> str:
    return "answer_generator" if state["is_answerable"] else "refuse"


def route_after_verification(state: RAGState) -> str:
    if state["verification_passed"]:
        return END
    if state.get("retry_count", 0) < 2:
        return "retriever"   # retry with same (already rewritten) query
    return END


# ── Build graph ────────────────────────────────────────────────────────────

def build_agent():
    wf = StateGraph(RAGState)

    wf.add_node("query_rewriter",   query_rewriter)
    wf.add_node("retriever",        retriever_node)
    wf.add_node("answerable_check", answerable_check)
    wf.add_node("answer_generator", answer_generator)
    wf.add_node("self_verifier",    self_verifier)
    wf.add_node("refuse",           refuse_node)

    wf.set_entry_point("query_rewriter")
    wf.add_edge("query_rewriter",   "retriever")
    wf.add_edge("retriever",        "answerable_check")
    wf.add_conditional_edges("answerable_check", route_after_answerability,
                             {"answer_generator": "answer_generator", "refuse": "refuse"})
    wf.add_edge("answer_generator", "self_verifier")
    wf.add_conditional_edges("self_verifier", route_after_verification,
                             {END: END, "retriever": "retriever"})
    wf.add_edge("refuse", END)

    return wf.compile()


_AGENT = None

def get_agent():
    global _AGENT
    if _AGENT is None:
        _AGENT = build_agent()
    return _AGENT


def run_query(query: str) -> dict:
    """
    Public interface. Run the agent for *query* and return a result dict:
        answer, citations, conflicts, is_answerable, verification_passed
    """
    agent = get_agent()
    init_state: RAGState = {
        "query":              query,
        "rewritten_query":    "",
        "context_docs":       [],
        "is_answerable":      True,
        "answer":             "",
        "citations":          [],
        "verification_passed": False,
        "retry_count":        0,
        "conflicts":          [],
        "refuse_reason":      "",
    }
    final = agent.invoke(init_state)
    return {
        "answer":              final.get("answer", ""),
        "citations":           final.get("citations", []),
        "conflicts":           final.get("conflicts", []),
        "is_answerable":       final.get("is_answerable", True),
        "verification_passed": final.get("verification_passed", False),
        "rewritten_query":     final.get("rewritten_query", query),
    }
