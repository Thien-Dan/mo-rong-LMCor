"""Data loading and leakage-free splitting for XL-Sum Vietnamese."""

import csv
import hashlib
import io
import json
import random
import tarfile
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple
from huggingface_hub import hf_hub_download

from .config import ExperimentConfig
from .utils import normalize_text


SPLIT_FILES = (
    ("train", "vietnamese_train.jsonl"),
    ("dev", "vietnamese_val.jsonl"),
    ("test", "vietnamese_test.jsonl"),
)


def download_xlsum_archive(cfg: ExperimentConfig) -> Path:
    """Resolve local archive or download official XL-Sum Vietnamese tarball."""
    if cfg.local_archive:
        archive = Path(cfg.local_archive)
        if not archive.exists():
            raise FileNotFoundError(f"Không tìm thấy archive cục bộ: {archive}")
        return archive
    downloaded = hf_hub_download(
        repo_id=cfg.data_repo,
        repo_type="dataset",
        revision=cfg.data_rev,
        filename=f"data/{cfg.data_file}",
    )
    return Path(downloaded)


def read_deduplicated_splits(archive_path: Path) -> Dict[str, List[Dict]]:
    """Read train/dev/test splits while removing duplicate IDs and normalized articles."""
    splits: Dict[str, List[Dict]] = {}
    seen_ids = set()
    seen_articles = set()

    with tarfile.open(archive_path, "r:bz2") as bundle:
        members = {Path(m.name).name: m for m in bundle.getmembers() if m.isfile()}
        for split, filename in SPLIT_FILES:
            rows = []
            with bundle.extractfile(members[filename]) as stream:
                for line in stream:
                    raw = json.loads(line)
                    article = normalize_text(raw["text"])
                    reference = normalize_text(raw["summary"])
                    article_hash = hashlib.sha256(article.casefold().encode()).digest()
                    uid = str(raw["id"])
                    if (
                        not article
                        or not reference
                        or uid in seen_ids
                        or article_hash in seen_articles
                    ):
                        continue
                    seen_ids.add(uid)
                    seen_articles.add(article_hash)
                    rows.append(
                        dict(
                            id=uid,
                            article=article,
                            reference=reference,
                            title=normalize_text(raw["title"]),
                        )
                    )
            splits[split] = rows
    return splits


MT_SPLIT_FILES = (
    ("train", "train.en.txt", "train.vi.txt"),
    ("dev", "val.en.new.txt", "val.vi.new.txt"),
    ("test", "test.en.new.txt", "test.vi.new.txt"),
)


def read_medev_splits(cfg: ExperimentConfig) -> Dict[str, List[Dict]]:
    """Download and deduplicate nhuvo/MedEV En->Vi parallel text splits."""
    splits: Dict[str, List[Dict]] = {}
    seen_sources = set()

    for split, en_file, vi_file in MT_SPLIT_FILES:
        en_path = Path(
            hf_hub_download(
                repo_id=cfg.mt_data_repo, repo_type="dataset", filename=en_file
            )
        )
        vi_path = Path(
            hf_hub_download(
                repo_id=cfg.mt_data_repo, repo_type="dataset", filename=vi_file
            )
        )
        en_lines = en_path.read_text(encoding="utf-8").splitlines()
        vi_lines = vi_path.read_text(encoding="utf-8").splitlines()
        assert len(en_lines) == len(vi_lines), f"Lệch số dòng trong {split}: {len(en_lines)} vs {len(vi_lines)}"

        rows = []
        for idx, (raw_en, raw_vi) in enumerate(zip(en_lines, vi_lines)):
            src = normalize_text(raw_en)
            tgt = normalize_text(raw_vi)
            src_hash = hashlib.sha256(src.casefold().encode()).digest()
            if not src or not tgt or src_hash in seen_sources:
                continue
            seen_sources.add(src_hash)
            rows.append(
                dict(
                    id=f"medev_{split}_{idx}",
                    article=src,
                    reference=tgt,
                    title=f"MedEV {split} #{idx}",
                )
            )
        splits[split] = rows
    return splits


E2E_SPLIT_FILES = (
    ("train", "train-fixed.no-ol.csv"),
    ("dev", "devel-fixed.no-ol.csv"),
    ("test", "test-fixed.csv"),
)


def read_e2e_splits(cfg: ExperimentConfig) -> Dict[str, List[Dict]]:
    """Download official E2E NLG (cleaned) CSV splits (Dušek et al., 2019; Vernikos et al., 2024 Table 2)."""
    cache_dir = cfg.output_dir / "_e2e_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    splits: Dict[str, List[Dict]] = {}
    seen_eval_mrs = set()

    for split, fname in E2E_SPLIT_FILES:
        local_csv = cache_dir / fname
        if not local_csv.exists():
            url = f"{cfg.e2e_base_url}/{fname}"
            raw_bytes = urllib.request.urlopen(url, timeout=30).read()
            local_csv.write_bytes(raw_bytes)
        text = local_csv.read_text(encoding="utf-8")
        reader = csv.DictReader(io.StringIO(text))

        if split == "train":
            # Keep distinct (mr, ref) pairs for training; unique MR for demos handled in load_dataset_splits
            rows = []
            seen_pairs = set()
            for idx, item in enumerate(reader):
                mr = normalize_text(item["mr"])
                ref = normalize_text(item["ref"])
                if not mr or not ref or (mr, ref) in seen_pairs:
                    continue
                seen_pairs.add((mr, ref))
                rows.append(
                    dict(
                        id=f"e2e_train_{idx}",
                        article=mr,
                        reference=ref,
                        references=[ref],
                        title=f"E2E train #{idx}",
                    )
                )
            splits[split] = rows
        else:
            # Group all human references per unique MR (standard multi-ref E2E evaluation)
            grouped: Dict[str, List[str]] = {}
            for item in reader:
                mr = normalize_text(item["mr"])
                ref = normalize_text(item["ref"])
                if not mr or not ref:
                    continue
                if split == "test" and mr in seen_eval_mrs:
                    continue
                grouped.setdefault(mr, [])
                if ref not in grouped[mr]:
                    grouped[mr].append(ref)
            if split == "dev":
                seen_eval_mrs.update(grouped.keys())
            splits[split] = [
                dict(
                    id=f"e2e_{split}_{idx}",
                    article=mr,
                    reference=refs[0],
                    references=refs,
                    title=f"E2E {split} #{idx}",
                )
                for idx, (mr, refs) in enumerate(grouped.items())
            ]
    return splits


def load_dataset_splits(
    cfg: ExperimentConfig,
) -> Tuple[List[Dict], Dict[str, List[Dict]], Dict[str, int]]:
    """Return (few_shot_demos, splits_dict, full_split_counts) with zero overlap."""
    if cfg.task == "mt":
        source_splits = read_medev_splits(cfg)
    elif cfg.task == "e2e":
        source_splits = read_e2e_splits(cfg)
    else:
        archive = download_xlsum_archive(cfg)
        source_splits = read_deduplicated_splits(archive)

    train_pool = source_splits["train"].copy()
    random.Random(cfg.seed).shuffle(train_pool)

    demos = train_pool[: cfg.n_demos]
    splits = {
        "train": train_pool[cfg.n_demos : cfg.n_demos + cfg.n_train],
        "dev": random.Random(cfg.seed + 1).sample(source_splits["dev"], cfg.n_dev),
        "test": random.Random(cfg.seed + 2).sample(source_splits["test"], cfg.n_test),
    }

    expected_total = cfg.n_demos + cfg.n_train + cfg.n_dev + cfg.n_test
    all_ids = {row["id"] for row in demos + sum(splits.values(), [])}
    assert len(splits["train"]) == cfg.n_train
    assert len(all_ids) == expected_total, "Phát hiện trùng ID giữa các tập dữ liệu!"

    full_counts = {k: len(v) for k, v in source_splits.items()}
    return demos, splits, full_counts
