"""Comprehensive evaluation harness for the LangGraph RAG agent.
Includes LLM-as-Judge, BLEU, ROUGE, and BERTScore metrics."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterable, List

try:
    from bert_score import score as bert_score
except ImportError:
    bert_score = None

try:
    from rouge_score import rouge_scorer
except ImportError:
    rouge_scorer = None

try:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    import nltk
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
except ImportError:
    sentence_bleu = None
    SmoothingFunction = None

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from rag_agent import AgentState, run_agent


@dataclass
class EvaluationResult:
    question: str
    answer: str
    reference: str
    grade: str
    rationale: str
    bleu_score: float | None = None
    rouge_scores: dict | None = None
    bert_score_f1: float | None = None


EVAL_PROMPT = (
    "You are grading an assistant's answer to a question using provided references.\n"
    "Evaluate the factual accuracy, relevance, and completeness.\n"
    "Return a JSON object with keys: grade (one of ['Excellent','Good','Fair','Poor']) and rationale (brief explanation)."
)


def compute_bleu_score(prediction: str, reference: str) -> float | None:
    """Compute BLEU score between prediction and reference."""
    if sentence_bleu is None or SmoothingFunction is None:
        return None
    try:
        # Tokenize
        pred_tokens = prediction.lower().split()
        ref_tokens = reference.lower().split()
        # Use smoothing to handle cases with no n-gram matches
        smoothing = SmoothingFunction().method1
        score = sentence_bleu([ref_tokens], pred_tokens, smoothing_function=smoothing)
        return float(score)
    except Exception:
        return None


def compute_rouge_scores(prediction: str, reference: str) -> dict | None:
    """Compute ROUGE-1, ROUGE-2, and ROUGE-L scores."""
    if rouge_scorer is None:
        return None
    try:
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        scores = scorer.score(reference, prediction)
        return {
            'rouge1': scores['rouge1'].fmeasure,
            'rouge2': scores['rouge2'].fmeasure,
            'rougeL': scores['rougeL'].fmeasure,
        }
    except Exception:
        return None


def compute_bert_score(prediction: str, reference: str) -> float | None:
    """Compute BERTScore F1 between prediction and reference."""
    if bert_score is None:
        return None
    try:
        P, R, F1 = bert_score([prediction], [reference], lang='en', verbose=False)
        return float(F1[0].item())
    except Exception:
        return None


def judge_answer(question: str, answer: str, reference: str, llm: ChatOpenAI) -> EvaluationResult:
    """Use LLM-as-Judge to evaluate the answer."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", EVAL_PROMPT),
            (
                "human",
                "Question: {question}\n\nAssistant Answer: {answer}\n\nReference: {reference}\n\n"
                "Respond with JSON only: {{'grade': '...', 'rationale': '...'}}",
            ),
        ]
    )
    chain = prompt | llm
    response = chain.invoke({"question": question, "answer": answer, "reference": reference})

    try:
        content = response.content if hasattr(response, "content") else str(response)
    except AttributeError:
        content = str(response)

    # Try to extract JSON from response
    try:
        # Look for JSON in the response
        start_idx = content.find("{")
        end_idx = content.rfind("}") + 1
        if start_idx >= 0 and end_idx > start_idx:
            json_str = content[start_idx:end_idx]
            parsed = json.loads(json_str)
        else:
            parsed = {"grade": "Fair", "rationale": content}
    except (json.JSONDecodeError, ValueError):
        parsed = {"grade": "Fair", "rationale": content}

    # Compute metric scores
    bleu = compute_bleu_score(answer, reference)
    rouge = compute_rouge_scores(answer, reference)
    bert_f1 = compute_bert_score(answer, reference)

    return EvaluationResult(
        question=question,
        answer=answer,
        reference=reference,
        grade=parsed.get("grade", "Fair"),
        rationale=parsed.get("rationale", "No rationale provided."),
        bleu_score=bleu,
        rouge_scores=rouge,
        bert_score_f1=bert_f1,
    )


def evaluate_dataset(prompts: Iterable[tuple[str, str]]) -> List[EvaluationResult]:
    llm_judge = ChatOpenAI(model="gpt-4o-mini")
    results: List[EvaluationResult] = []

    for question, reference in prompts:
        agent_state: AgentState = run_agent(question)
        answer = agent_state.get("answer", "")
        result = judge_answer(question, answer, reference, llm_judge)
        results.append(result)

    return results


def main():
    """Run evaluation on a test dataset."""
    dataset = [
        (
            "What are the benefits of renewable energy?",
            "Renewable energy offers multiple environmental and economic benefits. "
            "Solar power reduces reliance on fossil fuels and lowers greenhouse gas emissions. "
            "Wind farms create jobs during construction and maintenance while providing clean electricity. "
            "Energy storage solutions help integrate intermittent renewable sources into the grid.",
        ),
        (
            "How does pumped hydro storage work?",
            "Pumped hydro storage stores excess energy by moving water to elevated reservoirs "
            "and generates electricity when the water is released downhill. "
            "This technology helps balance supply and demand for electricity on the grid.",
        ),
        (
            "What climate policies support renewable energy?",
            "Government climate policies include incentives for clean energy adoption such as "
            "subsidies and tax credits that accelerate deployment of renewable infrastructure. "
            "Carbon pricing mechanisms encourage emission reductions.",
        ),
    ]

    print("Running evaluation on test dataset...\n")
    results = evaluate_dataset(dataset)

    print("\n" + "=" * 80)
    print("EVALUATION REPORT")
    print("=" * 80)
    
    for idx, result in enumerate(results, start=1):
        print(f"\n--- Example {idx} ---")
        print(f"Question: {result.question}")
        print(f"\nGenerated Answer: {result.answer[:200]}...")
        print(f"\nReference: {result.reference[:200]}...")
        print(f"\n[LLM Judge]")
        print(f"  Grade    : {result.grade}")
        print(f"  Rationale: {result.rationale}")
        
        if result.bleu_score is not None:
            print(f"\n[Automated Metrics]")
            print(f"  BLEU Score: {result.bleu_score:.4f}")
        
        if result.rouge_scores:
            print(f"  ROUGE-1  : {result.rouge_scores['rouge1']:.4f}")
            print(f"  ROUGE-2  : {result.rouge_scores['rouge2']:.4f}")
            print(f"  ROUGE-L  : {result.rouge_scores['rougeL']:.4f}")
        
        if result.bert_score_f1 is not None:
            print(f"  BERTScore F1: {result.bert_score_f1:.4f}")
    
    # Summary statistics
    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    
    grades = [r.grade for r in results]
    grade_counts = {g: grades.count(g) for g in set(grades)}
    print(f"\nGrade Distribution: {grade_counts}")
    
    if any(r.bleu_score is not None for r in results):
        avg_bleu = sum(r.bleu_score for r in results if r.bleu_score is not None) / len([r for r in results if r.bleu_score is not None])
        print(f"Average BLEU Score: {avg_bleu:.4f}")
    
    if any(r.rouge_scores for r in results):
        avg_rouge1 = sum(r.rouge_scores['rouge1'] for r in results if r.rouge_scores) / len([r for r in results if r.rouge_scores])
        print(f"Average ROUGE-1: {avg_rouge1:.4f}")
    
    if any(r.bert_score_f1 is not None for r in results):
        avg_bert = sum(r.bert_score_f1 for r in results if r.bert_score_f1 is not None) / len([r for r in results if r.bert_score_f1 is not None])
        print(f"Average BERTScore F1: {avg_bert:.4f}")


if __name__ == "__main__":
    main()

