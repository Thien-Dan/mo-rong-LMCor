"""Stage 2: LoRA fine-tuning with per-epoch best-checkpoint saving, auto-resume, and beam-search inference."""

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import set_seed

from .config import ExperimentConfig
from .utils import (
    atomic_write_json,
    format_chat_prompt,
    generate_texts,
    load_causal_lm,
    load_tokenizer,
    release_memory,
)


def build_corrector_prompt(
    tokenizer, row: Dict, candidate_count: int, task: str = "xlsum"
) -> str:
    """Build corrector input prompt combining source and optional candidates."""
    if task == "mt":
        instruction = (
            "Dịch câu y khoa tiếng Anh sau sang tiếng Việt tự nhiên và chính xác. "
            "Chỉ trả về bản dịch tiếng Việt."
        )
        content = f"{instruction}\n\nTiếng Anh:\n{row['source']}"
        if candidate_count > 0:
            numbered = "\n".join(
                f"{i}. {text}"
                for i, text in enumerate(row["candidates"][:candidate_count], 1)
            )
            content += (
                "\n\nTham khảo các bản dịch nháp dưới đây và hiệu đính lại theo câu gốc tiếng Anh:\n"
                f"{numbered}"
            )
    elif task == "e2e":
        instruction = (
            "Convert the following restaurant attributes into a fluent, concise English description "
            "covering all attributes accurately. Return only the description."
        )
        content = f"{instruction}\n\nAttributes:\n{row['source']}"
        if candidate_count > 0:
            numbered = "\n".join(
                f"{i}. {text}"
                for i, text in enumerate(row["candidates"][:candidate_count], 1)
            )
            content += (
                "\n\nUse the draft descriptions below as reference and rewrite an accurate description matching the attributes:\n"
                f"{numbered}"
            )
    elif task == "xsum":
        instruction = (
            "Write a single-sentence English summary capturing the main point of the news article below. "
            "Return only the summary."
        )
        content = f"{instruction}\n\nArticle:\n{row['source']}"
        if candidate_count > 0:
            numbered = "\n".join(
                f"{i}. {text}"
                for i, text in enumerate(row["candidates"][:candidate_count], 1)
            )
            content += (
                "\n\nUse the draft summaries below as reference and verify against the article to write the best single-sentence summary:\n"
                f"{numbered}"
            )
    elif task == "wmt22":
        instruction = (
            "Translate the following English sentence into natural, accurate German. "
            "Return only the German translation."
        )
        content = f"{instruction}\n\nEnglish:\n{row['source']}"
        if candidate_count > 0:
            numbered = "\n".join(
                f"{i}. {text}"
                for i, text in enumerate(row["candidates"][:candidate_count], 1)
            )
            content += (
                "\n\nUse the draft German translations below as reference and rewrite an accurate German translation of the English sentence:\n"
                f"{numbered}"
            )
    elif task == "gec":
        instruction = (
            "Correct all grammatical, spelling, and punctuation errors in the English sentence below "
            "without changing its meaning. Return only the corrected sentence."
        )
        content = f"{instruction}\n\nSentence:\n{row['source']}"
        if candidate_count > 0:
            numbered = "\n".join(
                f"{i}. {text}"
                for i, text in enumerate(row["candidates"][:candidate_count], 1)
            )
            content += (
                "\n\nUse the draft corrections below as reference and produce the most accurate grammatical correction of the original sentence:\n"
                f"{numbered}"
            )
    else:
        instruction = (
            "Viết một bản tóm tắt tiếng Việt ngắn và đúng sự kiện. "
            "Chỉ trả về bản tóm tắt."
        )
        content = f"{instruction}\n\nBài báo:\n{row['source']}"
        if candidate_count > 0:
            numbered = "\n".join(
                f"{i}. {text}"
                for i, text in enumerate(row["candidates"][:candidate_count], 1)
            )
            content += (
                "\n\nTham khảo các bản nháp dưới đây và kiểm tra lại theo bài báo:\n"
                f"{numbered}"
            )
    return format_chat_prompt(tokenizer, [dict(role="user", content=content)])


def encode_supervision(
    tokenizer, row: Dict, candidate_count: int, max_new_tokens: int, task: str = "xlsum"
) -> Tuple[List[int], List[int]]:
    """Encode (input_ids, labels) with -100 masking on prompt tokens."""
    prefix = tokenizer.encode(
        build_corrector_prompt(tokenizer, row, candidate_count, task=task),
        add_special_tokens=False,
    )
    target = tokenizer.encode(row["reference"], add_special_tokens=False)[
        : max_new_tokens - 1
    ]
    target.append(tokenizer.eos_token_id)
    return prefix + target, [-100] * len(prefix) + target


def collate_batch(
    items, pad_token_id: int, device: torch.device
) -> Dict[str, torch.Tensor]:
    """Pad variable-length sequences right-aligned for teacher-forced training."""
    width = max(len(ids) for ids, _ in items)
    ids, labels, masks = [], [], []
    for seq, target in items:
        pad = width - len(seq)
        ids.append(seq + [pad_token_id] * pad)
        labels.append(target + [-100] * pad)
        masks.append([1] * len(seq) + [0] * pad)
    return {
        "input_ids": torch.tensor(ids, device=device),
        "attention_mask": torch.tensor(masks, device=device),
        "labels": torch.tensor(labels, device=device),
    }


def compute_eval_loss(
    model, examples, batch_size: int, pad_token_id: int, device: torch.device
) -> float:
    """Compute token-weighted cross-entropy loss on dev examples."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for offset in range(0, len(examples), batch_size):
            batch = collate_batch(
                examples[offset : offset + batch_size], pad_token_id, device
            )
            token_count = batch["labels"].ne(-100).sum().item()
            total_loss += model(**batch, use_cache=False).loss.item() * token_count
            total_tokens += token_count
    return total_loss / max(total_tokens, 1)


def predict_with_model(
    cfg: ExperimentConfig,
    model,
    tokenizer,
    test_rows: List[Dict],
    candidate_count: int,
    variant_name: str = "",
) -> List[str]:
    """Run batched inference (beam search or greedy) on test_rows using the best checkpoint."""
    model.eval()
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    # Reduce batch size slightly during beam search to keep VRAM safe on 6-16 GB GPUs
    infer_batch = (
        max(1, cfg.gen_batch_size // 2) if cfg.num_beams > 1 else cfg.gen_batch_size
    )
    total_batches = (len(test_rows) + infer_batch - 1) // infer_batch
    predictions: List[str] = []

    for b_idx, offset in enumerate(range(0, len(test_rows), infer_batch), start=1):
        chunk = test_rows[offset : offset + infer_batch]
        prompts = [
            build_corrector_prompt(tokenizer, row, candidate_count, task=cfg.task)
            for row in chunk
        ]
        predictions.extend(
            generate_texts(
                model,
                tokenizer,
                prompts,
                device=cfg.device,
                max_new_tokens=cfg.max_new_tokens,
                sample=False,
                count=1,
                num_beams=cfg.num_beams,
            )
        )
        if b_idx % 8 == 0 or b_idx == total_batches:
            print(
                f"  [{variant_name}] Suy luận (beam={cfg.num_beams}): lô {b_idx}/{total_batches}",
                flush=True,
            )
    return predictions


def _prediction_cache_path(cfg: ExperimentConfig, name: str) -> Path:
    suffix = f"_beam{cfg.num_beams}" if cfg.num_beams != 1 else ""
    return cfg.output_dir / "predictions" / f"{name}{suffix}.json"


def train_and_predict_variant(
    cfg: ExperimentConfig,
    tokenizer,
    splits: Dict[str, List[Dict]],
    name: str,
    candidate_count: int,
    force_retrain: bool = False,
) -> Tuple[List[str], List[float]]:
    """Train LoRA with per-epoch best-checkpoint saving & auto-resume, then run inference."""
    adapter_dir = cfg.output_dir / "adapters" / name
    best_dir = adapter_dir / "best"
    last_dir = adapter_dir / "last"
    state_path = adapter_dir / "training_state.json"
    optim_path = last_dir / "optimizer.pt"
    pred_cache = cfg.output_dir / "predictions" / f"{name}.json"

    # 1. Reuse completed predictions if matching beam size and test length
    if not force_retrain and pred_cache.exists():
        cached = json.loads(pred_cache.read_text(encoding="utf-8"))
        if (
            len(cached.get("predictions", [])) == len(splits["test"])
            and cached.get("num_beams", 1) == cfg.num_beams
        ):
            print(
                f"[Stage 2] Dùng lại dự đoán đã lưu của {name} (beam={cfg.num_beams}): {pred_cache.name}"
            )
            return cached["predictions"], cached.get("dev_losses", [])

    # 2. Check existing training state (completed or interrupted mid-training)
    start_epoch = 0
    best_loss = float("inf")
    best_epoch = 0
    history: List[float] = []
    training_done = False

    if not force_retrain and state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        start_epoch = int(state.get("completed_epochs", 0))
        best_loss = float(state.get("best_loss", float("inf")))
        best_epoch = int(state.get("best_epoch", 0))
        history = list(state.get("dev_losses", []))
        training_done = start_epoch >= cfg.num_epochs and (
            best_dir / "adapter_config.json"
        ).exists()

    # 3. Train (or resume from last epoch checkpoint) if not finished yet
    if not training_done:
        set_seed(cfg.seed)
        base = load_causal_lm(cfg, cfg.corrector_id, cfg.corrector_rev)

        if not force_retrain and start_epoch > 0 and (last_dir / "adapter_config.json").exists():
            print(
                f"[Stage 2] Tiếp tục train {name} từ epoch {start_epoch + 1}/{cfg.num_epochs} "
                f"(best dev loss hiện tại: {best_loss:.4f} ở epoch {best_epoch})"
            )
            model = PeftModel.from_pretrained(base, str(last_dir), is_trainable=True)
        else:
            start_epoch = 0
            best_loss = float("inf")
            best_epoch = 0
            history = []
            print(
                f"[Stage 2] Huấn luyện LoRA cho {name} (k={candidate_count}, "
                f"train={len(splits['train'])}, epochs={cfg.num_epochs})..."
            )
            model = get_peft_model(
                base,
                LoraConfig(
                    task_type="CAUSAL_LM",
                    r=cfg.lora_r,
                    lora_alpha=cfg.lora_alpha,
                    lora_dropout=cfg.lora_dropout,
                    target_modules=["q_proj", "v_proj"],
                ),
            )

        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate)
        scaler = torch.amp.GradScaler("cuda", enabled=(cfg.dtype == torch.float16))

        if not force_retrain and start_epoch > 0 and optim_path.exists():
            ckpt = torch.load(optim_path, map_location="cpu", weights_only=False)
            optimizer.load_state_dict(ckpt["optimizer"])
            if "scaler" in ckpt and cfg.dtype == torch.float16:
                scaler.load_state_dict(ckpt["scaler"])

        train_examples = [
            encode_supervision(tokenizer, row, candidate_count, cfg.max_new_tokens, task=cfg.task)
            for row in splits["train"]
        ]
        dev_examples = [
            encode_supervision(tokenizer, row, candidate_count, cfg.max_new_tokens, task=cfg.task)
            for row in splits["dev"]
        ]

        group_size = cfg.train_batch_size * cfg.grad_accum_steps
        total_steps = (len(train_examples) + group_size - 1) // group_size

        for epoch in range(start_epoch, cfg.num_epochs):
            model.train()
            order = list(range(len(train_examples)))
            random.Random(cfg.seed + epoch).shuffle(order)

            running_loss = 0.0
            for step_idx, offset in enumerate(range(0, len(order), group_size), start=1):
                group = [
                    train_examples[idx] for idx in order[offset : offset + group_size]
                ]
                total_tokens = sum(
                    sum(tok != -100 for tok in labels) for _, labels in group
                )
                optimizer.zero_grad(set_to_none=True)
                step_loss = 0.0

                for start in range(0, len(group), cfg.train_batch_size):
                    items = group[start : start + cfg.train_batch_size]
                    batch = collate_batch(items, tokenizer.pad_token_id, cfg.device)
                    tokens = batch["labels"].ne(-100).sum().item()
                    loss = model(**batch, use_cache=False).loss
                    if not torch.isfinite(loss):
                        raise RuntimeError(
                            f"{name}: loss không hữu hạn ở epoch {epoch + 1}, bước {step_idx}"
                        )
                    weight = tokens / max(total_tokens, 1)
                    step_loss += loss.item() * weight
                    scaler.scale(loss * weight).backward()

                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                running_loss += step_loss

                if step_idx % 50 == 0 or step_idx == total_steps:
                    print(
                        f"  {name} • epoch {epoch + 1}/{cfg.num_epochs} • "
                        f"bước {step_idx}/{total_steps} • train loss {running_loss / step_idx:.4f}",
                        flush=True,
                    )

            val_loss = compute_eval_loss(
                model,
                dev_examples,
                cfg.train_batch_size,
                tokenizer.pad_token_id,
                cfg.device,
            )
            history.append(val_loss)

            # Save latest checkpoint immediately for Colab disconnect recovery
            last_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(last_dir)
            torch.save(
                {"optimizer": optimizer.state_dict(), "scaler": scaler.state_dict()},
                optim_path,
            )

            # Save best checkpoint immediately to disk whenever dev loss improves
            is_best = val_loss < best_loss
            if is_best:
                best_loss = val_loss
                best_epoch = epoch + 1
                best_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(best_dir)
                # Mirror best adapter to adapter_dir root for direct PeftModel loading
                model.save_pretrained(adapter_dir)

            atomic_write_json(
                state_path,
                dict(
                    variant=name,
                    completed_epochs=epoch + 1,
                    target_epochs=cfg.num_epochs,
                    best_loss=best_loss,
                    best_epoch=best_epoch,
                    dev_losses=history,
                ),
            )
            atomic_write_json(adapter_dir / "dev_losses.json", history)
            marker = " ★ LƯU BEST CHECKPOINT" if is_best else ""
            print(
                f"  {name} • kết thúc epoch {epoch + 1}/{cfg.num_epochs} • "
                f"dev loss {val_loss:.4f} (best: {best_loss:.4f} @ ep {best_epoch}){marker}",
                flush=True,
            )

        del model, base, optimizer, scaler
        release_memory(cfg.device)

    # 4. Reload BEST checkpoint from disk and run beam-search inference on test set
    best_load_dir = best_dir if (best_dir / "adapter_config.json").exists() else adapter_dir
    if not (best_load_dir / "adapter_config.json").exists():
        raise RuntimeError(f"{name}: không tìm thấy best checkpoint tại {best_load_dir}")

    print(
        f"[Stage 2] Nạp best checkpoint cho {name} (best dev loss={best_loss:.4f} @ ep {best_epoch}) "
        f"để suy luận beam={cfg.num_beams}..."
    )
    base = load_causal_lm(cfg, cfg.corrector_id, cfg.corrector_rev)
    model = PeftModel.from_pretrained(base, str(best_load_dir))
    predictions = predict_with_model(
        cfg, model, tokenizer, splits["test"], candidate_count, variant_name=name
    )

    atomic_write_json(
        pred_cache,
        dict(
            variant=name,
            num_beams=cfg.num_beams,
            best_loss=best_loss,
            best_epoch=best_epoch,
            dev_losses=history,
            predictions=predictions,
        ),
    )

    del model, base
    release_memory(cfg.device)
    return predictions, history


def train_all_variants(
    cfg: ExperimentConfig,
    splits: Dict[str, List[Dict]],
    selected_variants: List[str] | None = None,
    force_retrain: bool = False,
) -> Tuple[Dict[str, List[str]], Dict[str, List[float]]]:
    """Train and predict all configured variants (Direct, LMCor-1, LMCor-K)."""
    tokenizer = load_tokenizer(cfg, cfg.corrector_id, cfg.corrector_rev)
    trained_predictions: Dict[str, List[str]] = {}
    losses: Dict[str, List[float]] = {}

    for name, count in cfg.variants.items():
        if selected_variants and name not in selected_variants:
            continue
        preds, hist = train_and_predict_variant(
            cfg, tokenizer, splits, name, count, force_retrain=force_retrain
        )
        trained_predictions[name] = preds
        losses[name] = hist

    return trained_predictions, losses
