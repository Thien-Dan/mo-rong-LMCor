"""CLI entrypoint for the Vietnamese LMCor Summarization System.

Examples:
    python main.py run --profile pilot
    python main.py generate --profile pilot
    python main.py train --profile pilot --variants Direct LMCor-1 LMCor-3
    python main.py evaluate --profile pilot
"""

import argparse
import json
from typing import List

from transformers import set_seed

from src.config import ExperimentConfig, PROFILES
from src.data import load_dataset_splits
from src.evaluator import evaluate_predictions
from src.generator import generate_candidates
from src.reporter import format_markdown_report, save_all_artifacts
from src.trainer import train_all_variants


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Hệ thống LMCor mở rộng cho tóm tắt tin tức tiếng Việt (XL-Sum)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--task",
            choices=["e2e", "xsum", "wmt22", "gec", "xlsum", "mt"],
            default="xlsum",
            help="Tác vụ bài báo gốc (e2e, xsum, wmt22, gec) hoặc mở rộng Tiếng Việt (xlsum, mt).",
        )
        p.add_argument(
            "--profile",
            choices=list(PROFILES.keys()),
            default="scale2k",
            help="Cấu hình kích thước dữ liệu: smoke, pilot, fuller, scale2k (2000), scale5k (5000), scale10k (10000).",
        )
        p.add_argument("--seed", type=int, default=42, help="Seed cố định.")
        p.add_argument(
            "--output_root",
            default="outputs",
            help="Thư mục gốc lưu cache ứng viên, adapter LoRA và báo cáo.",
        )
        p.add_argument(
            "--generator_id",
            default=None,
            help="Checkpoint LLM cố định (mặc định: Qwen2.5-1.5B cho xlsum, Qwen2.5-3B cho mt).",
        )
        p.add_argument(
            "--corrector_id",
            default="Qwen/Qwen2.5-0.5B-Instruct",
            help="Checkpoint mô hình nhỏ dùng tinh chỉnh LoRA viết lại.",
        )
        p.add_argument(
            "--local_model_dir",
            default=None,
            help="Thư mục chứa sẵn checkpoint local (tùy chọn).",
        )
        p.add_argument(
            "--local_archive",
            default=None,
            help="Đường dẫn file vietnamese_XLSum_v2.0.tar.bz2 local (tùy chọn).",
        )
        p.add_argument("--k", type=int, default=3, help="Số ứng viên sinh ra (1 greedy + k-1 sampling).")
        p.add_argument("--epochs", type=int, default=None, help="Ghi đè số epoch huấn luyện.")
        p.add_argument("--gen_batch_size", type=int, default=8, help="Batch size khi sinh văn bản.")
        p.add_argument("--train_batch_size", type=int, default=2, help="Micro batch size khi train LoRA.")
        p.add_argument("--grad_accum", type=int, default=3, help="Số bước tích lũy gradient.")
        p.add_argument("--lr", type=float, default=2e-4, help="Learning rate cho LoRA.")
        p.add_argument("--num_beams", type=int, default=5, help="Beam size khi suy luận corrector (mặc định 5 giống bài báo gốc; 1=greedy).")
        p.add_argument("--candidates_file", default=None, help="Đường dẫn file candidates_*.json có sẵn (dùng khi chia tải nhiều acc Kaggle).")

    p_run = sub.add_parser("run", help="Chạy trọn bộ: tải dữ liệu -> sinh ứng viên -> train LoRA -> đánh giá.")
    add_common_args(p_run)
    p_run.add_argument("--variants", nargs="+", default=None, help="Chỉ chạy một số nhánh (vd: Direct LMCor-3).")
    p_run.add_argument("--force_retrain", action="store_true", help="Huấn luyện lại kể cả khi đã có adapter/dự đoán.")

    p_gen = sub.add_parser("generate", help="Chỉ chạy Giai đoạn 1: sinh và cache ứng viên từ LLM cố định.")
    add_common_args(p_gen)

    p_train = sub.add_parser("train", help="Chỉ chạy Giai đoạn 2: huấn luyện LoRA và sinh dự đoán tập test.")
    add_common_args(p_train)
    p_train.add_argument("--variants", nargs="+", default=None, help="Chỉ huấn luyện các nhánh được chỉ định.")
    p_train.add_argument("--force_retrain", action="store_true", help="Huấn luyện lại kể cả khi đã có adapter.")
    p_train.add_argument("--skip_generate", action="store_true", help="Bỏ qua Giai đoạn 1 (chỉ dùng cho nhánh Direct).")

    p_eval = sub.add_parser("evaluate", help="Đánh giá lại và xuất báo cáo từ ứng viên + dự đoán đã lưu.")
    add_common_args(p_eval)

    return parser


def make_config(args: argparse.Namespace) -> ExperimentConfig:
    gen_id = args.generator_id or (
        "Qwen/Qwen2.5-1.5B-Instruct" if args.task == "xlsum" else "Qwen/Qwen2.5-3B-Instruct"
    )
    gen_rev = (
        "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
        if gen_id == "Qwen/Qwen2.5-1.5B-Instruct"
        else None
    )
    cor_rev = (
        "7ae557604adf67be50417f59c2c2f167def9a775"
        if args.corrector_id == "Qwen/Qwen2.5-0.5B-Instruct"
        else None
    )
    return ExperimentConfig(
        task=args.task,
        profile=args.profile,
        seed=args.seed,
        output_root=args.output_root,
        generator_id=gen_id,
        generator_rev=gen_rev,
        corrector_id=args.corrector_id,
        corrector_rev=cor_rev,
        local_model_dir=args.local_model_dir,
        local_archive=args.local_archive,
        k_candidates=args.k,
        epochs=args.epochs,
        gen_batch_size=args.gen_batch_size,
        train_batch_size=args.train_batch_size,
        grad_accum_steps=args.grad_accum,
        learning_rate=args.lr,
        num_beams=args.num_beams,
    )


def load_saved_predictions(cfg: ExperimentConfig) -> tuple[dict, dict]:
    pred_dir = cfg.output_dir / "predictions"
    preds, losses = {}, {}
    for name in cfg.variants:
        path = pred_dir / f"{name}.json"
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            preds[name] = payload["predictions"]
            losses[name] = payload.get("dev_losses", [])
    return preds, losses


def main(argv: List[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = make_config(args)
    set_seed(cfg.seed)

    print(
        f"=== LMCor Tiếng Việt | task={cfg.task} | cmd={args.command} | profile={cfg.profile} "
        f"(train={cfg.n_train}, dev={cfg.n_dev}, test={cfg.n_test}, epochs={cfg.num_epochs}) "
        f"| gen={cfg.generator_id} | cor={cfg.corrector_id} | device={cfg.device} ({cfg.dtype}) ==="
    )

    demos, splits, full_counts = load_dataset_splits(cfg)
    print(f"[Data] XL-Sum sau lọc trùng: {full_counts}")

    if getattr(args, "skip_generate", False):
        from src.generator import truncate_to_tokens
        from src.utils import load_tokenizer
        gen_tok = load_tokenizer(cfg, cfg.generator_id, cfg.generator_rev)
        for rows in splits.values():
            for row in rows:
                row["source"] = truncate_to_tokens(gen_tok, row["article"], cfg.article_tokens)
        cache_path, cache_config = None, {}
    else:
        splits, cache_path, cache_config = generate_candidates(
            cfg, demos, splits, candidates_file=args.candidates_file
        )
    if args.command == "generate":
        print(f"Hoàn tất Giai đoạn 1. Cache lưu tại: {cache_path.resolve()}")
        return

    if args.command in ("train", "run"):
        trained_preds, losses = train_all_variants(
            cfg,
            splits,
            selected_variants=args.variants,
            force_retrain=args.force_retrain,
        )
        if args.command == "train":
            print(f"Hoàn tất Giai đoạn 2. Adapter và dự đoán lưu tại: {cfg.output_dir.resolve()}")
            return
    else:
        trained_preds, losses = load_saved_predictions(cfg)
        if not trained_preds:
            raise FileNotFoundError(
                f"Chưa có file dự đoán nào trong {cfg.output_dir / 'predictions'}. Hãy chạy lệnh 'train' trước."
            )

    all_preds, scores, table, comparisons, example_indices = evaluate_predictions(
        cfg, splits["test"], trained_preds
    )
    out_dir = save_all_artifacts(
        cfg,
        splits["test"],
        all_preds,
        scores,
        table,
        comparisons,
        example_indices,
        losses,
        cache_config,
    )

    print("\n" + format_markdown_report(table, comparisons, task=cfg.task))
    print(f"\nĐã xuất toàn bộ kết quả vào: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
