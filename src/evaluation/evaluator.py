"""
Evaluation framework for the RAG chatbot.

Metrics measured:
  - answer_correctness : does the answer contain the expected key fact?
  - citation_accuracy  : does the answer cite at least one source?
  - hallucination_rate : for unanswerable Qs, did the system refuse?
  - overall score      : weighted average

Scoring approach:
  Correctness is semi-automated: check if expected_key substring appears
  in the answer (works well for numbers/company names). Unanswerable
  questions are scored on whether the system said "cannot" or "not" in
  the answer (i.e., refused rather than hallucinating).

  This is intentionally simple and honest — a short human spot-check
  of 5 random answers is recommended before reporting results.
"""

import json
import logging
import time
from pathlib import Path

from src.evaluation.questions import QUESTIONS
from src.rag.agent import run_query

log = logging.getLogger(__name__)

RESULTS_FILE = "data/eval_results.json"


def score_answer(result: dict, question: dict) -> dict:
    """Score a single result dict against its ground truth."""
    answer       = result.get("answer", "").lower()
    citations    = result.get("citations", [])
    is_answerable = question["answerable"]
    expected_key  = question["expected_key"].lower()

    if is_answerable:
        # Correct if expected key appears in answer
        correct    = expected_key in answer
        citation_ok = len(citations) > 0
        hallucinated = False   # N/A for answerable questions
    else:
        # For unanswerable: correct = refused (said "cannot", "not find", etc.)
        refusal_markers = ["cannot", "not find", "unable", "no information",
                           "not in", "don't have", "do not have", "insufficient"]
        correct      = any(m in answer for m in refusal_markers)
        citation_ok  = True   # citations irrelevant for refusals
        hallucinated = not correct   # hallucinated if did NOT refuse

    return {
        "id":           question["id"],
        "question":     question["question"],
        "category":     question["category"],
        "answerable":   is_answerable,
        "answer":       result.get("answer", ""),
        "citations":    citations,
        "correct":      correct,
        "citation_ok":  citation_ok,
        "hallucinated": hallucinated,
        "conflicts":    result.get("conflicts", []),
        "notes":        question.get("notes", ""),
    }


def run_evaluation(max_questions: int = 15) -> dict:
    """Run the full evaluation suite and return results dict."""
    log.info(f"Starting evaluation on {min(max_questions, len(QUESTIONS))} questions")
    question_results = []

    for q in QUESTIONS[:max_questions]:
        log.info(f"Q{q['id']}: {q['question'][:60]}…")
        try:
            result = run_query(q["question"])
            scored = score_answer(result, q)
        except Exception as e:
            log.error(f"Q{q['id']} failed: {e}")
            scored = {
                "id":           q["id"],
                "question":     q["question"],
                "category":     q["category"],
                "answerable":   q["answerable"],
                "answer":       f"ERROR: {e}",
                "citations":    [],
                "correct":      False,
                "citation_ok":  False,
                "hallucinated": False,
                "conflicts":    [],
                "notes":        q.get("notes", ""),
            }
        question_results.append(scored)
        time.sleep(0.5)   # rate-limit Groq

    # Aggregate
    total       = len(question_results)
    answerable  = [r for r in question_results if r["answerable"]]
    unanswerable = [r for r in question_results if not r["answerable"]]

    correctness_pct = (
        sum(r["correct"] for r in question_results) / total * 100
        if total else 0
    )
    citation_pct = (
        sum(r["citation_ok"] for r in answerable) / len(answerable) * 100
        if answerable else 0
    )
    hallucination_pct = (
        sum(r["hallucinated"] for r in unanswerable) / len(unanswerable) * 100
        if unanswerable else 0
    )

    summary = {
        "total":                   total,
        "answerable_questions":    len(answerable),
        "unanswerable_questions":  len(unanswerable),
        "correctness_pct":         round(correctness_pct, 1),
        "citation_accuracy_pct":   round(citation_pct, 1),
        "hallucination_rate_pct":  round(hallucination_pct, 1),
    }

    output = {
        "summary":   summary,
        "questions": question_results,
    }

    Path(RESULTS_FILE).parent.mkdir(parents=True, exist_ok=True)
    Path(RESULTS_FILE).write_text(json.dumps(output, indent=2))
    log.info(f"Results saved to {RESULTS_FILE}")
    log.info(f"Summary: {summary}")
    return output


def load_results() -> dict:
    """Load previously saved evaluation results."""
    path = Path(RESULTS_FILE)
    if not path.exists():
        return {}
    return json.loads(path.read_text())
