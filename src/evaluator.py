"""Evaluation for XL-Sum Vietnamese (ROUGE-1/2/L) and MedEV En->Vi MT (BLEU, chrF++, ROUGE-L) with paired bootstrap CI."""

from collections import Counter
import re
from typing import Dict, List, Tuple
import numpy as np

from .config import ExperimentConfig
from .utils import normalize_text

try:
    import sacrebleu
except ImportError:
    sacrebleu = None


WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
NUMBER_RE = re.compile(r"(?<!\w)\d+(?:[.,:/-]\d+)*(?!\w)")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")


def tokenize_vi(text: str) -> List[str]:
    """Unicode-aware tokenization preserving Vietnamese diacritics (no stemming)."""
    return WORD_RE.findall(normalize_text(text).casefold())


def f1_overlap(overlap: int, left_size: int, right_size: int) -> float:
    return 2.0 * overlap / (left_size + right_size) if left_size and right_size else 0.0


def lcs_length(left: List[str], right: List[str]) -> int:
    previous = [0] * (len(right) + 1)
    for a in left:
        current = [0]
        for j, b in enumerate(right, start=1):
            current.append(
                previous[j - 1] + 1 if a == b else max(previous[j], current[-1])
            )
        previous = current
    return previous[-1]


def rouge_scores(prediction: str, reference: str) -> List[float]:
    """Compute [ROUGE-1, ROUGE-2, ROUGE-L] F1 in [0, 1]."""
    left, right = tokenize_vi(prediction), tokenize_vi(reference)
    values = []
    for n in (1, 2):
        p = Counter(zip(*(left[i:] for i in range(n))))
        r = Counter(zip(*(right[i:] for i in range(n))))
        values.append(
            f1_overlap(sum((p & r).values()), sum(p.values()), sum(r.values()))
        )
    values.append(f1_overlap(lcs_length(left, right), len(left), len(right)))
    return values


def pick_consensus(candidates: List[str]) -> str:
    """Reference-free MBR/consensus reranking by mean pairwise ROUGE-L."""
    n = len(candidates)
    if n == 1:
        return candidates[0]
    scores = [
        sum(
            rouge_scores(cand, other)[2]
            for j, other in enumerate(candidates)
            if i != j
        )
        / (n - 1)
        if cand
        else -1.0
        for i, cand in enumerate(candidates)
    ]
    return candidates[max(range(n), key=scores.__getitem__)]


def multi_ref_rouge(prediction: str, references: List[str]) -> List[float]:
    """Compute max ROUGE-1, ROUGE-2, ROUGE-L across multiple valid human references (standard E2E protocol)."""
    all_vals = [rouge_scores(prediction, ref) for ref in references]
    return [max(v[i] for v in all_vals) for i in range(3)]


def pick_oracle_rouge(candidates: List[str], references: List[str]) -> str:
    """Oracle reranker: pick the candidate with highest ROUGE-L against references (Table 2 baseline)."""
    return max(candidates, key=lambda c: multi_ref_rouge(c, references)[2])


def extract_lead_one(text: str) -> str:
    """Return the first sentence of the truncated input article."""
    return SENTENCE_SPLIT_RE.split(text, maxsplit=1)[0]


def _mt_sentence_metrics(prediction: str, reference: str) -> List[float]:
    """Compute [sentence BLEU, sentence chrF++, ROUGE-L*100] for MT."""
    if sacrebleu is None:
        raise ImportError(
            "Thiếu thư viện 'sacrebleu' cho tác vụ dịch máy (mt). Chạy: pip install sacrebleu"
        )
    s_bleu = sacrebleu.sentence_bleu(prediction, [reference]).score
    s_chrf = sacrebleu.sentence_chrf(prediction, [reference], word_order=2).score
    rl = 100.0 * rouge_scores(prediction, reference)[2]
    return [s_bleu, s_chrf, rl]


def evaluate_predictions(
    cfg: ExperimentConfig,
    test_rows: List[Dict],
    trained_predictions: Dict[str, List[str]],
) -> Tuple[Dict[str, List[str]], Dict[str, np.ndarray], List[Dict], List[Dict], List[int]]:
    """Evaluate baselines + trained variants with paired bootstrap 95% CI."""
    all_predictions: Dict[str, List[str]] = {}
    if cfg.task == "xlsum":
        all_predictions["Lead-1"] = [extract_lead_one(row["source"]) for row in test_rows]
    all_predictions["Greedy"] = [row["candidates"][0] for row in test_rows]
    all_predictions["Consensus"] = [pick_consensus(row["candidates"]) for row in test_rows]
    if cfg.task == "e2e":
        all_predictions["Oracle"] = [
            pick_oracle_rouge(row["candidates"], row.get("references", [row["reference"]]))
            for row in test_rows
        ]
    all_predictions.update(trained_predictions)

    assert all(len(preds) == len(test_rows) for preds in all_predictions.values())
    refs = [row["reference"] for row in test_rows]

    if cfg.task == "mt":
        if sacrebleu is None:
            raise ImportError(
                "Thiếu thư viện 'sacrebleu' cho tác vụ dịch máy (mt). Chạy: pip install sacrebleu"
            )
        scores: Dict[str, np.ndarray] = {
            name: np.array(
                [_mt_sentence_metrics(pred, ref) for pred, ref in zip(preds, refs)]
            )
            for name, preds in all_predictions.items()
        }
        table: List[Dict] = []
        for name, preds in all_predictions.items():
            c_bleu = sacrebleu.corpus_bleu(preds, [refs]).score
            c_chrf = sacrebleu.corpus_chrf(preds, [refs], word_order=2).score
            new_numbers = sum(
                bool(set(NUMBER_RE.findall(pred)) - set(NUMBER_RE.findall(row["source"])))
                for pred, row in zip(preds, test_rows)
            )
            table.append(
                dict(
                    method=name,
                    bleu=float(c_bleu),
                    chrf=float(c_chrf),
                    rougeL=float(scores[name][:, 2].mean()),
                    new_number_pct=100.0 * new_numbers / max(len(test_rows), 1),
                    empty=sum(not pred for pred in preds),
                )
            )
        primary_col = 0  # sentence BLEU for paired bootstrap & qualitative delta
        primary_metric = "BLEU"
    else:
        scores = {
            name: 100.0
            * np.array(
                [
                    multi_ref_rouge(pred, row.get("references", [row["reference"]]))
                    if cfg.task == "e2e"
                    else rouge_scores(pred, row["reference"])
                    for pred, row in zip(preds, test_rows)
                ]
            )
            for name, preds in all_predictions.items()
        }
        table = []
        for name, preds in all_predictions.items():
            new_numbers = sum(
                bool(set(NUMBER_RE.findall(pred)) - set(NUMBER_RE.findall(row["source"])))
                for pred, row in zip(preds, test_rows)
            )
            table.append(
                dict(
                    method=name,
                    rouge1=float(scores[name][:, 0].mean()),
                    rouge2=float(scores[name][:, 1].mean()),
                    rougeL=float(scores[name][:, 2].mean()),
                    new_number_pct=100.0 * new_numbers / max(len(test_rows), 1),
                    empty=sum(not pred for pred in preds),
                )
            )
        primary_col = 2  # ROUGE-L
        primary_metric = "ROUGE-L"

    multi_name = f"LMCor-{cfg.k_candidates}"
    comparisons: List[Dict] = []
    example_indices: List[int] = []

    if multi_name in scores:
        rng = np.random.default_rng(cfg.seed)
        indices = rng.integers(
            0, len(test_rows), size=(cfg.bootstrap_resamples, len(test_rows))
        )
        for baseline in ("Greedy", "LMCor-1", "Direct", "Consensus", "Oracle"):
            if baseline not in scores:
                continue
            diff = scores[multi_name][:, primary_col] - scores[baseline][:, primary_col]
            low, high = np.quantile(diff[indices].mean(axis=1), [0.025, 0.975])
            comparisons.append(
                dict(
                    metric=primary_metric,
                    system=multi_name,
                    baseline=baseline,
                    delta=float(diff.mean()),
                    ci_low=float(low),
                    ci_high=float(high),
                )
            )
        changes = scores[multi_name][:, primary_col] - scores["Greedy"][:, primary_col]
        example_indices = list(
            dict.fromkeys([int(changes.argmax()), int(changes.argmin())])
        )

    return all_predictions, scores, table, comparisons, example_indices
