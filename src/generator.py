"""Stage 1: Frozen LLM candidate generation with resumable batch caching."""

import hashlib
import inspect
import json
from pathlib import Path
from typing import Dict, List, Tuple
import torch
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


def truncate_to_tokens(tokenizer, text: str, limit: int) -> str:
    """Truncate text to a fixed number of tokens using the generator tokenizer."""
    token_ids = tokenizer.encode(text, add_special_tokens=False)[:limit]
    return tokenizer.decode(token_ids, skip_special_tokens=True)


def build_summary_messages(
    demos: List[Dict], demo_texts: List[str], source: str, task: str = "xlsum"
) -> List[Dict]:
    """Construct Vietnamese few-shot chat prompt for the frozen generator LLM."""
    def question(text: str) -> str:
        if task == "mt":
            return (
                "Dịch câu y khoa tiếng Anh sau sang tiếng Việt tự nhiên và chính xác. "
                f"Chỉ trả về bản dịch tiếng Việt.\n\nTiếng Anh:\n{text}"
            )
        if task == "e2e":
            return (
                "Convert the following restaurant attributes into a fluent, concise English description "
                "covering all attributes accurately. Return only the description.\n\n"
                f"Attributes:\n{text}"
            )
        if task == "xsum":
            return (
                "Write a single-sentence English summary capturing the main point of the news article below. "
                f"Return only the summary.\n\nArticle:\n{text}"
            )
        if task == "wmt22":
            return (
                "Translate the following English sentence into natural, accurate German. "
                f"Return only the German translation.\n\nEnglish:\n{text}"
            )
        if task == "gec":
            return (
                "Correct all grammatical, spelling, and punctuation errors in the English sentence below "
                "without changing its meaning. Return only the corrected sentence.\n\n"
                f"Sentence:\n{text}"
            )
        return (
            "Viết một bản tóm tắt tiếng Việt ngắn và đúng sự kiện. "
            f"Chỉ trả về bản tóm tắt.\n\nBài báo:\n{text}"
        )

    messages: List[Dict] = []
    for example, demo_src in zip(demos, demo_texts):
        messages.extend(
            [
                dict(role="user", content=question(demo_src)),
                dict(role="assistant", content=example["reference"]),
            ]
        )
    messages.append(dict(role="user", content=question(source)))
    return messages


def _build_cache_meta(
    cfg: ExperimentConfig, demos: List[Dict], splits: Dict[str, List[Dict]]
) -> Tuple[str, Dict]:
    cache_config = dict(
        task=cfg.task,
        generator_id=cfg.generator_id,
        revision=cfg.generator_rev,
        dataset=(
            cfg.mt_data_repo
            if cfg.task == "mt"
            else (
                "e2e_nlg_cleaned"
                if cfg.task == "e2e"
                else (
                    cfg.xsum_repo
                    if cfg.task == "xsum"
                    else (
                        "wmt22_en_de"
                        if cfg.task == "wmt22"
                        else ("coedit_jfleg_gec" if cfg.task == "gec" else cfg.data_rev)
                    )
                )
            )
        ),
        seed=cfg.seed,
        k=cfg.k_candidates,
        batch_size=cfg.gen_batch_size,
        article_tokens=cfg.article_tokens,
        demo_tokens=cfg.demo_tokens,
        new_tokens=cfg.max_new_tokens,
        temperature=cfg.sample_temperature,
        top_p=cfg.sample_top_p,
        demo_ids=[r["id"] for r in demos],
        split_ids={s: [r["id"] for r in rows] for s, rows in splits.items()},
        prompt_sha=hashlib.sha256(
            inspect.getsource(build_summary_messages).encode()
        ).hexdigest(),
    )
    cache_id = hashlib.sha256(
        json.dumps(cache_config, sort_keys=True).encode()
    ).hexdigest()[:16]
    return cache_id, cache_config


def generate_candidates(
    cfg: ExperimentConfig,
    demos: List[Dict],
    splits: Dict[str, List[Dict]],
    candidates_file: str | None = None,
) -> Tuple[Dict[str, List[Dict]], Path, Dict]:
    """Attach truncated 'source' and K 'candidates' to every row across splits."""
    tokenizer = load_tokenizer(cfg, cfg.generator_id, cfg.generator_rev)

    demo_texts = [
        truncate_to_tokens(tokenizer, example["article"], cfg.demo_tokens)
        for example in demos
    ]
    for rows in splits.values():
        for row in rows:
            row["source"] = truncate_to_tokens(
                tokenizer, row["article"], cfg.article_tokens
            )

    cache_id, cache_config = _build_cache_meta(cfg, demos, splits)
    cache_path = Path(candidates_file) if candidates_file else (cfg.output_dir / f"candidates_{cache_id}.json")
    pool: Dict[str, List[str]] = (
        json.loads(cache_path.read_text(encoding="utf-8"))
        if cache_path.exists()
        else {}
    )

    batches = [
        rows[offset : offset + cfg.gen_batch_size]
        for rows in splits.values()
        for offset in range(0, len(rows), cfg.gen_batch_size)
    ]

    needs_generation = any(
        row["id"] not in pool for batch in batches for row in batch
    )
    if needs_generation:
        print(f"[Stage 1] Nạp mô hình sinh cố định: {cfg.generator_id}")
        generator = load_causal_lm(cfg, cfg.generator_id, cfg.generator_rev).eval()
        generator.generation_config.temperature = None
        generator.generation_config.top_p = None
        generator.generation_config.top_k = None

        for batch_index, batch in enumerate(batches):
            if all(row["id"] in pool for row in batch):
                continue
            set_seed(cfg.seed + batch_index)
            prompts = [
                format_chat_prompt(
                    tokenizer,
                    build_summary_messages(demos, demo_texts, row["source"], task=cfg.task),
                )
                for row in batch
            ]
            greedy = generate_texts(
                generator,
                tokenizer,
                prompts,
                device=cfg.device,
                max_new_tokens=cfg.max_new_tokens,
                sample=False,
                count=1,
            )
            sampled = generate_texts(
                generator,
                tokenizer,
                prompts,
                device=cfg.device,
                max_new_tokens=cfg.max_new_tokens,
                sample=True,
                count=cfg.k_candidates - 1,
                temperature=cfg.sample_temperature,
                top_p=cfg.sample_top_p,
            )
            stride = cfg.k_candidates - 1
            for i, row in enumerate(batch):
                pool[row["id"]] = [
                    greedy[i],
                    *sampled[i * stride : (i + 1) * stride],
                ]
            atomic_write_json(cache_path, pool)
            print(
                f"  Lô {batch_index + 1}/{len(batches)} • đã cache {len(pool)} bài",
                flush=True,
            )

        del generator
        release_memory(cfg.device)
    else:
        print(f"[Stage 1] Dùng lại cache ứng viên ({len(pool)} bài): {cache_path.name}")

    for rows in splits.values():
        for row in rows:
            row["candidates"] = pool[row["id"]]
            assert len(row["candidates"]) == cfg.k_candidates

    return splits, cache_path, cache_config
