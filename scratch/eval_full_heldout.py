"""
Evaluate both baseline (models/fine_tuned_interviewer) and 5x (models/fine_tuned_interviewer_5x)
models on all 2,814 held-out test cases in data/grading_test_5x.jsonl (excluding the 30 gold-standard cases).
Computes MAE, RMSE, tier accuracy, F1 scores (macro, weighted, per-class), 3x3 confusion matrices,
and domain & difficulty breakdowns.
"""

import argparse
import gc
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
TEST_JSONL = ROOT / "data" / "grading_test_5x.jsonl"
BASELINE_DIR = ROOT / "models" / "fine_tuned_interviewer"
NEW_MODEL_DIR = ROOT / "models" / "fine_tuned_interviewer_5x"
OUT_JSON = ROOT / "scratch" / "full_heldout_results.json"

TIERS = ["P", "M", "W"]


def classify_tier(score: int) -> str:
    if score >= 8:
        return "P"
    if score >= 4:
        return "M"
    return "W"


def score_answer(model, tokenizer, device, question: str, reference: str, candidate: str) -> int:
    clean = candidate.strip().lower()
    if clean in ["i don't know", "i dont know", "dont know", "don't know", "no idea", "pass", "skip", ""]:
        return 0
    gibberish = ["bleh blah blah", "asdfghjkl", "qwerty", "x y z", "nothing"]
    if any(g in clean for g in gibberish):
        return 0
    if clean == reference.strip().lower() or reference.strip().lower() in clean:
        return 10
    if len(clean.split()) < 3:
        return 0

    prompt = (
        "You are a strict technical interviewer.\n\n"
        f"Question: {question}\n"
        f"Ideal Answer: {reference}\n"
        f"Candidate Answer: {candidate}\n\n"
        "Evaluation Rubric:\n"
        "- 0 marks: gibberish, completely wrong, or empty.\n"
        "- 1 to 4 marks: vague, lacking detail, or mostly incorrect.\n"
        "- 5 to 7 marks: partially correct but missing key concepts.\n"
        "- 8 to 10 marks: conceptually accurate and complete.\n\n"
        "Score: "
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=4,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    resp = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    nums = re.findall(r"\b\d+\b", resp)
    if nums:
        return min(max(int(nums[0]), 0), 10)
    return 0


def compute_metrics(y_true_scores, y_pred_scores, y_true_tiers, y_pred_tiers):
    n = len(y_true_scores)
    if n == 0:
        return {}

    errors = [abs(p - t) for p, t in zip(y_pred_scores, y_true_scores)]
    sq_errors = [(p - t) ** 2 for p, t in zip(y_pred_scores, y_true_scores)]
    mae = sum(errors) / n
    rmse = math.sqrt(sum(sq_errors) / n)
    tier_acc = sum(1 for p, t in zip(y_pred_tiers, y_true_tiers) if p == t) / n * 100.0
    exact_score_acc = sum(1 for p, t in zip(y_pred_scores, y_true_scores) if p == t) / n * 100.0

    # Confusion matrix: rows = true (P, M, W), cols = pred (P, M, W)
    cm = {t: {p: 0 for p in TIERS} for t in TIERS}
    for t, p in zip(y_true_tiers, y_pred_tiers):
        cm[t][p] += 1

    per_class = {}
    f1s = []
    weighted_f1_sum = 0.0
    for c in TIERS:
        tp = cm[c][c]
        fp = sum(cm[t][c] for t in TIERS if t != c)
        fn = sum(cm[c][p] for p in TIERS if p != c)
        support = sum(cm[c].values())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[c] = {
            "precision": prec * 100.0,
            "recall": rec * 100.0,
            "f1": f1 * 100.0,
            "support": support,
        }
        f1s.append(f1 * 100.0)
        weighted_f1_sum += (f1 * 100.0) * support

    macro_f1 = sum(f1s) / len(TIERS)
    weighted_f1 = weighted_f1_sum / n

    return {
        "n": n,
        "mae": mae,
        "rmse": rmse,
        "tier_accuracy": tier_acc,
        "exact_score_accuracy": exact_score_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def evaluate_model(label: str, adapter_path: Path, records: list):
    print(f"\n=== Evaluating {label}: {adapter_path} ===", flush=True)
    adapter_cfg = json.loads((adapter_path / "adapter_config.json").read_text(encoding="utf-8"))
    base_model_name = adapter_cfg["base_model_name_or_path"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | Base model: {base_model_name}", flush=True)

    t_load0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    )
    if device == "cuda":
        model = model.to("cuda")
    model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()
    print(f"Loaded in {time.time() - t_load0:.1f}s", flush=True)

    y_true_scores, y_pred_scores = [], []
    y_true_tiers, y_pred_tiers = [], []
    by_domain = defaultdict(lambda: {"ts": [], "ps": [], "tt": [], "pt": []})
    by_diff = defaultdict(lambda: {"ts": [], "ps": [], "tt": [], "pt": []})

    t0 = time.time()
    total = len(records)
    for idx, r in enumerate(records, 1):
        pred_score = score_answer(model, tokenizer, device, r["question"], r["reference"], r["candidate"])
        pred_tier = classify_tier(pred_score)
        true_score = int(r["score"])
        true_tier = r["tier"]
        dom = r["domain"]
        diff = r.get("difficulty", "Unknown")

        y_true_scores.append(true_score)
        y_pred_scores.append(pred_score)
        y_true_tiers.append(true_tier)
        y_pred_tiers.append(pred_tier)

        by_domain[dom]["ts"].append(true_score)
        by_domain[dom]["ps"].append(pred_score)
        by_domain[dom]["tt"].append(true_tier)
        by_domain[dom]["pt"].append(pred_tier)

        by_diff[diff]["ts"].append(true_score)
        by_diff[diff]["ps"].append(pred_score)
        by_diff[diff]["tt"].append(true_tier)
        by_diff[diff]["pt"].append(pred_tier)

        if idx % 200 == 0 or idx == total:
            elapsed = time.time() - t0
            rate = idx / elapsed if elapsed > 0 else 0
            eta = (total - idx) / rate if rate > 0 else 0
            print(f"  [{label}] {idx}/{total} ({idx/total*100:.1f}%) | {elapsed:.1f}s elapsed | ETA {eta:.0f}s", flush=True)

    eval_seconds = time.time() - t0

    overall = compute_metrics(y_true_scores, y_pred_scores, y_true_tiers, y_pred_tiers)
    domains = {
        dom: compute_metrics(d["ts"], d["ps"], d["tt"], d["pt"])
        for dom, d in sorted(by_domain.items())
    }
    difficulties = {
        diff: compute_metrics(d["ts"], d["ps"], d["tt"], d["pt"])
        for diff, d in sorted(by_diff.items())
    }

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "label": label,
        "adapter_path": str(adapter_path),
        "device": device,
        "eval_seconds": eval_seconds,
        "overall": overall,
        "domains": domains,
        "difficulties": difficulties,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-jsonl", default=str(TEST_JSONL))
    parser.add_argument("--out-json", default=str(OUT_JSON))
    args = parser.parse_args()

    test_path = Path(args.test_jsonl)
    out_path = Path(args.out_json)

    records = [json.loads(line) for line in open(test_path, encoding="utf-8") if line.strip()]
    print(f"Loaded {len(records)} held-out test records from {test_path}", flush=True)

    baseline_res = evaluate_model("baseline", BASELINE_DIR, records)
    new_res = evaluate_model("new_5x", NEW_MODEL_DIR, records)

    out = {
        "total_records": len(records),
        "test_jsonl": str(test_path),
        "baseline": baseline_res,
        "new_5x": new_res,
    }
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved full results to {out_path}", flush=True)


if __name__ == "__main__":
    main()

