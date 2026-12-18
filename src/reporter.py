"""Export evaluation tables, SVG charts, JSON reports, and qualitative samples for all 6 tasks."""

import csv
import json
from pathlib import Path
from typing import Dict, List
from xml.sax.saxutils import escape
import numpy as np

from .config import ExperimentConfig
from .utils import atomic_write_json


TASK_META = {
    "xlsum": ("rougeL", "Điểm ROUGE-L trên tập test (XL-Sum tiếng Việt)", "Tóm tắt tin tức (XL-Sum tiếng Việt)", "rouge_l.svg", "delta_rougeL", 2),
    "xsum": ("rougeL", "Điểm ROUGE-L trên tập test (XSum — Paper Replication)", "Tái lập Bài báo gốc: Tóm tắt XSum (BBC Tiếng Anh)", "rouge_l.svg", "delta_rougeL", 2),
    "e2e": ("rougeL", "Điểm ROUGE-L trên tập test (E2E NLG cleaned — Paper Replication)", "Tái lập Bài báo gốc: E2E NLG (cleaned)", "rouge_l.svg", "delta_rougeL", 2),
    "mt": ("bleu", "Điểm BLEU trên tập test (MedEV Dịch Anh–Việt)", "Dịch máy Anh–Việt (MedEV)", "bleu.svg", "delta_bleu", 0),
    "wmt22": ("bleu", "Điểm BLEU trên tập test (WMT22 En–De — Paper Replication)", "Tái lập Bài báo gốc: Dịch máy WMT22 Anh–Đức", "bleu.svg", "delta_bleu", 0),
    "gec": ("f05", "Điểm F0.5 trên tập test (GEC JFLEG — Paper Replication)", "Tái lập Bài báo gốc: Sửa lỗi ngữ pháp (GEC)", "f05.svg", "delta_f05", 0),
}


def render_rouge_svg(rows: List[Dict], highlight_method: str, task: str = "xlsum") -> str:
    metric_key, title, *_ = TASK_META.get(task, TASK_META["xlsum"])
    height = 70 + 39 * len(rows)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="710" height="{height}" viewBox="0 0 710 {height}">',
        f'<rect width="710" height="{height}" fill="#f4f8f7"/>',
        f'<text x="22" y="30" font-family="Arial" font-size="18" font-weight="bold" fill="#173932">{escape(title)}</text>',
    ]
    scale_max = max(10.0, max(row[metric_key] for row in rows) * 1.15)
    for i, row in enumerate(rows):
        y = 50 + 39 * i
        val = row[metric_key]
        width = 470.0 * val / scale_max
        fill = "#167e6a" if row["method"] == highlight_method else "#73968d"
        parts.extend(
            [
                f'<text x="22" y="{y + 17}" font-family="Arial" font-size="15" fill="#152c30">{escape(row["method"])}</text>',
                f'<rect x="135" y="{y}" width="{width:.2f}" height="25" rx="5" fill="{fill}"/>',
                f'<text x="{147 + width:.2f}" y="{y + 17}" font-family="Arial" font-size="15" fill="#152c30">{val:.2f}</text>',
            ]
        )
    parts.append("</svg>")
    return "".join(parts)


def format_markdown_report(
    table: List[Dict], comparisons: List[Dict], task: str = "xlsum"
) -> str:
    _, _, heading, *_ = TASK_META.get(task, TASK_META["xlsum"])
    if task in ("mt", "wmt22"):
        lines = [
            f"## Kết quả đánh giá: {heading}",
            "",
            "| Phương pháp | BLEU | chrF++ | ROUGE-L | Có số mới (%) | Rỗng |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for row in table:
            lines.append(
                "| {method} | {bleu:.2f} | {chrf:.2f} | {rougeL:.2f} | {new_number_pct:.1f} | {empty} |".format(**row)
            )
    elif task == "gec":
        lines = [
            f"## Kết quả đánh giá: {heading}",
            "",
            "| Phương pháp | Precision | Recall | F0.5 | ROUGE-L | Rỗng |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for row in table:
            lines.append(
                "| {method} | {precision:.2f} | {recall:.2f} | {f05:.2f} | {rougeL:.2f} | {empty} |".format(**row)
            )
    else:
        lines = [
            f"## Kết quả đánh giá: {heading}",
            "",
            "| Phương pháp | ROUGE-1 | ROUGE-2 | ROUGE-L | Có số mới (%) | Rỗng |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for row in table:
            lines.append(
                "| {method} | {rouge1:.2f} | {rouge2:.2f} | {rougeL:.2f} | {new_number_pct:.1f} | {empty} |".format(**row)
            )
    if comparisons:
        metric_label = comparisons[0].get("metric", "Score")
        lines.extend(["", f"### Kiểm định Paired Bootstrap (95% CI, {metric_label})", ""])
        for row in comparisons:
            lines.append(
                "- **{system} − {baseline}**: Δ = `{delta:+.2f}`; KTC 95% `[{ci_low:+.2f}, {ci_high:+.2f}]`".format(**row)
            )
    return "\n".join(lines)


def save_all_artifacts(
    cfg: ExperimentConfig,
    test_rows: List[Dict],
    all_predictions: Dict[str, List[str]],
    scores: Dict[str, np.ndarray],
    table: List[Dict],
    comparisons: List[Dict],
    example_indices: List[int],
    losses: Dict[str, List[float]],
    cache_config: Dict,
) -> Path:
    out = cfg.output_dir
    multi_name = f"LMCor-{cfg.k_candidates}"
    _, _, _, chart_name, delta_key, primary_col = TASK_META.get(cfg.task, TASK_META["xlsum"])
    chart_svg = render_rouge_svg(table, highlight_method=multi_name, task=cfg.task)
    md_report = format_markdown_report(table, comparisons, task=cfg.task)

    examples_meta = []
    if multi_name in scores and "Greedy" in scores:
        changes = scores[multi_name][:, primary_col] - scores["Greedy"][:, primary_col]
        for idx in example_indices:
            examples_meta.append(
                {
                    "id": test_rows[idx]["id"],
                    "title": test_rows[idx]["title"],
                    "source": test_rows[idx]["source"],
                    delta_key: float(changes[idx]),
                    "reference": test_rows[idx]["reference"],
                    "greedy": all_predictions["Greedy"][idx],
                    "multi": all_predictions[multi_name][idx],
                }
            )

    result = dict(
        config=cfg.to_dict(),
        candidate_cache_config=cache_config,
        train_dev_loss=losses,
        scores=table,
        comparisons=comparisons,
        examples=examples_meta,
    )

    atomic_write_json(out / "ket_qua.json", result)
    (out / chart_name).write_text(chart_svg, encoding="utf-8")
    (out / "bao_cao.md").write_text(md_report, encoding="utf-8")

    with (out / "du_doan.jsonl").open("w", encoding="utf-8") as handle:
        for i, row in enumerate(test_rows):
            item = {
                **row,
                "predictions": {name: values[i] for name, values in all_predictions.items()},
                "primary_score": {name: float(values[i, primary_col]) for name, values in scores.items()},
            }
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    with (out / "diem.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0].keys()))
        writer.writeheader()
        writer.writerows(table)

    return out
