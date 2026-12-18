"""Centralized configuration for the Vietnamese LMCor system."""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Optional, Tuple
import os
import torch


# (n_train, n_dev, n_test, epochs)
PROFILES: Dict[str, Tuple[int, int, int, int]] = {
    "smoke": (8, 4, 6, 1),
    "pilot": (96, 24, 64, 3),
    "fuller": (512, 64, 256, 3),
    "scale2k": (2000, 128, 256, 3),
    "scale5k": (5000, 128, 256, 3),
    "scale10k": (10000, 128, 256, 3),
}


@dataclass
class ExperimentConfig:
    """Configuration for data, candidate generation, LoRA training, and evaluation."""

    task: str = "xlsum"  # Paper: "e2e", "xsum", "wmt22", "gec" | Vietnamese: "xlsum", "mt"
    profile: str = "pilot"
    seed: int = 42

    # Dataset repos
    data_repo: str = "csebuetnlp/xlsum"
    data_rev: str = "30fece425f9a3866e04321773ca7a80056d55ca6"
    data_file: str = "vietnamese_XLSum_v2.0.tar.bz2"
    mt_data_repo: str = "nhuvo/MedEV"
    e2e_base_url: str = "https://raw.githubusercontent.com/tuetschek/e2e-cleaning/master/cleaned-data"
    xsum_repo: str = "EdinburghNLP/xsum"
    wmt19_repo: str = "wmt/wmt19"
    coedit_repo: str = "grammarly/coedit"
    jfleg_repo: str = "jhu-clsp/jfleg"
    local_archive: Optional[str] = None

    # Models
    generator_id: str = "Qwen/Qwen2.5-1.5B-Instruct"
    generator_rev: Optional[str] = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    corrector_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    corrector_rev: Optional[str] = "7ae557604adf67be50417f59c2c2f167def9a775"
    local_model_dir: Optional[str] = None

    # Candidate generation
    k_candidates: int = 3
    n_demos: int = 2
    article_tokens: int = 448
    demo_tokens: int = 100
    max_new_tokens: int = 72
    gen_batch_size: int = 8
    sample_temperature: float = 0.8
    sample_top_p: float = 0.9
    num_beams: int = 5

    # LoRA training
    train_batch_size: int = 2
    grad_accum_steps: int = 3
    learning_rate: float = 2e-4
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    epochs: Optional[int] = None

    # Evaluation
    bootstrap_resamples: int = 2000

    # Output
    output_root: str = "outputs"

    def __post_init__(self) -> None:
        valid_tasks = ("xlsum", "mt", "e2e", "xsum", "wmt22", "gec")
        if self.task not in valid_tasks:
            raise ValueError(f"Task phải thuộc {valid_tasks}, nhận được: {self.task}")
        if self.profile not in PROFILES:
            raise ValueError(
                f"Profile phải thuộc {list(PROFILES.keys())}, nhận được: {self.profile}"
            )
        if self.k_candidates < 2:
            raise ValueError("k_candidates phải >= 2 (1 greedy + ít nhất 1 sampling).")
        if self.task in ("mt", "wmt22"):
            if self.article_tokens == 448:
                self.article_tokens = 128
            if self.max_new_tokens == 72:
                self.max_new_tokens = 128
            if self.n_demos == 2:
                self.n_demos = 4
        elif self.task == "e2e":
            if self.article_tokens == 448:
                self.article_tokens = 96
            if self.max_new_tokens == 72:
                self.max_new_tokens = 80
            if self.n_demos == 2:
                self.n_demos = 5
        elif self.task == "gec":
            if self.article_tokens == 448:
                self.article_tokens = 96
            if self.max_new_tokens == 72:
                self.max_new_tokens = 96
            if self.n_demos == 2:
                self.n_demos = 5
        elif self.task == "xsum":
            if self.max_new_tokens == 72:
                self.max_new_tokens = 64
        if self.local_archive is None:
            self.local_archive = os.getenv("LMCOR_ARCHIVE")
        if self.local_model_dir is None:
            self.local_model_dir = os.getenv("LMCOR_MODEL_DIR")

    @property
    def split_sizes(self) -> Tuple[int, int, int]:
        n_train, n_dev, n_test, _ = PROFILES[self.profile]
        return n_train, n_dev, n_test

    @property
    def n_train(self) -> int:
        return self.split_sizes[0]

    @property
    def n_dev(self) -> int:
        return self.split_sizes[1]

    @property
    def n_test(self) -> int:
        return self.split_sizes[2]

    @property
    def num_epochs(self) -> int:
        return self.epochs if self.epochs is not None else PROFILES[self.profile][3]

    @property
    def output_dir(self) -> Path:
        folder = f"{self.task}_{self.profile}" if self.task != "xlsum" else self.profile
        path = Path(self.output_root) / folder
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def device(self) -> torch.device:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @property
    def dtype(self) -> torch.dtype:
        if self.device.type == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32

    @property
    def variants(self) -> Dict[str, int]:
        return {
            "Direct": 0,
            "LMCor-1": 1,
            f"LMCor-{self.k_candidates}": self.k_candidates,
        }

    def resolve_model_location(self, model_id: str) -> str:
        if self.local_model_dir:
            candidate = Path(self.local_model_dir) / model_id.rsplit("/", 1)[-1]
            if candidate.exists():
                return str(candidate)
        return model_id

    def to_dict(self) -> Dict:
        data = asdict(self)
        data.update(
            n_train=self.n_train,
            n_dev=self.n_dev,
            n_test=self.n_test,
            num_epochs=self.num_epochs,
            device=torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU",
            dtype=str(self.dtype),
        )
        return data
