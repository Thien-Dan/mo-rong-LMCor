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


def _read_parquet_rows(path: Path) -> List[Dict]:
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def read_xsum_splits(cfg: ExperimentConfig) -> Dict[str, List[Dict]]:
    """Download official EdinburghNLP/xsum English summarization splits (Table 3)."""
    files = (
        ("train", "data/train-00000-of-00001.parquet"),
        ("dev", "data/validation-00000-of-00001.parquet"),
        ("test", "data/test-00000-of-00001.parquet"),
    )
    splits: Dict[str, List[Dict]] = {}
    seen_ids, seen_hashes = set(), set()
    for split, fname in files:
        p = Path(hf_hub_download(repo_id=cfg.xsum_repo, repo_type="dataset", filename=fname))
        rows = []
        for idx, item in enumerate(_read_parquet_rows(p)):
            doc = normalize_text(str(item["document"]))
            summ = normalize_text(str(item["summary"]))
            uid = str(item.get("id", f"xsum_{split}_{idx}"))
            h = hashlib.sha256(doc.casefold().encode()).digest()
            if not doc or not summ or uid in seen_ids or h in seen_hashes:
                continue
            seen_ids.add(uid)
            seen_hashes.add(h)
            rows.append(dict(id=uid, article=doc, reference=summ, title=f"XSum {split} #{uid}"))
        splits[split] = rows
    return splits


def read_wmt22_splits(cfg: ExperimentConfig) -> Dict[str, List[Dict]]:
    """Download WMT En->De train/dev (wmt/wmt19) + official WMT22 En->De test via sacrebleu (Table 4)."""
    import sacrebleu

    splits: Dict[str, List[Dict]] = {}
    seen_hashes = set()

    for split, fname in (
        ("train", "de-en/train-00000-of-00016.parquet"),
        ("dev", "de-en/validation-00000-of-00001.parquet"),
    ):
        p = Path(hf_hub_download(repo_id=cfg.wmt19_repo, repo_type="dataset", filename=fname))
        rows = []
        for idx, item in enumerate(_read_parquet_rows(p)):
            tr = item["translation"]
            en = normalize_text(str(tr["en"]))
            de = normalize_text(str(tr["de"]))
            h = hashlib.sha256(en.casefold().encode()).digest()
            if not en or not de or h in seen_hashes:
                continue
            seen_hashes.add(h)
            rows.append(dict(id=f"wmt_{split}_{idx}", article=en, reference=de, title=f"WMT En-De {split} #{idx}"))
        splits[split] = rows

    # Official WMT22 En->De test set from sacrebleu
    src_path = Path(sacrebleu.get_source_file("wmt22", "en-de"))
    ref_path = Path(sacrebleu.get_reference_files("wmt22", "en-de")[0])
    en_lines = src_path.read_text(encoding="utf-8").splitlines()
    de_lines = ref_path.read_text(encoding="utf-8").splitlines()
    test_rows = []
    for idx, (raw_en, raw_de) in enumerate(zip(en_lines, de_lines)):
        en, de = normalize_text(raw_en), normalize_text(raw_de)
        h = hashlib.sha256(en.casefold().encode()).digest()
        if not en or not de or h in seen_hashes:
            continue
        seen_hashes.add(h)
        test_rows.append(dict(id=f"wmt22_test_{idx}", article=en, reference=de, title=f"WMT22 En-De #{idx}"))
    splits["test"] = test_rows
    return splits


def read_gec_splits(cfg: ExperimentConfig) -> Dict[str, List[Dict]]:
    """Download English GEC train/dev (grammarly/coedit task='gec') + JFLEG multi-ref test (Table 1 family)."""
    splits: Dict[str, List[Dict]] = {}
    seen_hashes = set()

    for split, fname in (("train", "train.jsonl"), ("dev", "validation.jsonl")):
        p = Path(hf_hub_download(repo_id=cfg.coedit_repo, repo_type="dataset", filename=fname))
        rows = []
        with p.open(encoding="utf-8") as handle:
            for idx, line in enumerate(handle):
                raw = json.loads(line)
                if raw.get("task") != "gec":
                    continue
                src_raw = str(raw["src"])
                # Strip CoEdIT instruction prefix (e.g. "Fix grammaticality: ...")
                if ": " in src_raw:
                    src_raw = src_raw.split(": ", 1)[1]
                src = normalize_text(src_raw)
                tgt = normalize_text(str(raw["tgt"]))
                h = hashlib.sha256(src.casefold().encode()).digest()
                if not src or not tgt or h in seen_hashes:
                    continue
                seen_hashes.add(h)
                rows.append(
                    dict(
                        id=f"gec_{split}_{raw.get('_id', idx)}",
                        article=src,
                        reference=tgt,
                        references=[tgt],
                        title=f"GEC {split} #{idx}",
                    )
                )
        splits[split] = rows

    # JFLEG multi-reference English GEC test set (4 human references per sentence)
    jfleg_path = Path(
        hf_hub_download(
            repo_id=cfg.jfleg_repo,
            repo_type="dataset",
            filename="data/test-00000-of-00001.parquet",
        )
    )
    test_rows = []
    for idx, item in enumerate(_read_parquet_rows(jfleg_path)):
        src = normalize_text(str(item["sentence"]))
        refs = [normalize_text(str(r)) for r in item["corrections"] if normalize_text(str(r))]
        h = hashlib.sha256(src.casefold().encode()).digest()
        if not src or not refs or h in seen_hashes:
            continue
        seen_hashes.add(h)
        test_rows.append(
            dict(
                id=f"jfleg_test_{idx}",
                article=src,
                reference=refs[0],
                references=refs,
                title=f"JFLEG GEC #{idx}",
            )
        )
    splits["test"] = test_rows
    return splits


def load_dataset_splits(
    cfg: ExperimentConfig,
) -> Tuple[List[Dict], Dict[str, List[Dict]], Dict[str, int]]:
    """Return (few_shot_demos, splits_dict, full_split_counts) with zero overlap."""
    if cfg.task == "mt":
        source_splits = read_medev_splits(cfg)
    elif cfg.task == "e2e":
        source_splits = read_e2e_splits(cfg)
    elif cfg.task == "xsum":
        source_splits = read_xsum_splits(cfg)
    elif cfg.task == "wmt22":
        source_splits = read_wmt22_splits(cfg)
    elif cfg.task == "gec":
        source_splits = read_gec_splits(cfg)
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
