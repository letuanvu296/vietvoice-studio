# Adapted from pnnbao97/VieNeu-TTS finetune/train_lora.py + prepare_dataset.py +
# make_voice.py (Apache-2.0), revision a37952907cd2e30e4105faee9f2c2abd22e9f5c2.
# Modified for VietVoice Studio (Le Tuan Vu, 2026): runs in-process with progress /
# cancel callbacks instead of a CLI, writes JSONL instead of parquet (no pyarrow),
# and packs the voice with the averaged speaker embedding of all training clips.
"""Huấn luyện LoRA một giọng, gọi từ app (apps/voice_training.py).

Ba bước, mỗi bước một hàm, đều nhận ``on_progress(message, done, total)`` và
``should_stop()`` để giao diện hiện tiến độ và huỷ được giữa chừng:

* :func:`prepare_rows`   - (CPU) phiên âm + mã hoá codec + x-vector từng câu.
* :func:`train_lora`     - (GPU) huấn luyện LoRA, lưu adapter.
* :func:`export_voice`   - (GPU) gộp LoRA vào mô hình gốc, ghi thư mục mô hình dùng
  được với ``Vieneu(mode="v3turbo", backbone_repo=<thư mục>)`` kèm giọng dựng sẵn.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

BASE_REPO = "pnnbao-ump/VieNeu-TTS-v3-Turbo"
BASE_SUBFOLDER = "update"

Progress = Callable[[str, int, int], None]
StopCheck = Callable[[], bool]


class TrainingCancelled(RuntimeError):
    pass


@dataclass
class TrainConfig:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target: str = "backbone"
    max_length: int = 1024
    batch_size: int = 4
    grad_accum: int = 4
    lr: float = 2e-4
    weight_decay: float = 0.01
    epochs: float = 3.0
    max_steps: int = 0
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    text_loss_weight: float = 1.0
    audio_loss_weight: float = 8.0
    eval_ratio: float = 0.05
    eval_every: int = 50
    # Tắt như mặc định của tác giả: peft + checkpointing cần get_input_embeddings,
    # mô hình VieNeu không có. Mô hình nhỏ (~124M), ~6 GB VRAM là đủ.
    grad_checkpoint: bool = False
    bf16: bool = True
    seed: int = 42


# Đo trên 10.7 phút dữ liệu (66 câu): eval loss tốt nhất ở khoảng bước 125 (≈30 lượt
# qua dữ liệu), sau đó bắt đầu học vẹt. Vì vậy cấu hình theo SỐ BƯỚC chứ không theo số
# epoch cố định (3 epoch với 66 câu chỉ có 12 bước - quá ít); bản lưu luôn là bản có
# eval loss tốt nhất nên chạy dư một chút cũng không hại.
TARGET_STEPS = 160
MIN_EPOCHS, MAX_EPOCHS = 3.0, 60.0


def auto_config(n_rows: int, minutes: float, strength: float = 1.0) -> TrainConfig:
    """Cấu hình theo lượng dữ liệu; ``strength`` nhân số bước (0.5 nhanh, 2 kỹ).

    Nhiều dữ liệu (> 30 phút) thì tăng dung lượng LoRA (r=32).
    """
    cfg = TrainConfig()
    if minutes >= 30:
        cfg.r, cfg.alpha = 32, 64
    if n_rows < 40:
        cfg.grad_accum = 2
    n_train = max(1, n_rows - max(1, int(n_rows * cfg.eval_ratio)))
    steps_per_epoch = max(1, math.ceil(math.ceil(n_train / cfg.batch_size) / cfg.grad_accum))
    epochs = TARGET_STEPS * max(0.25, strength) / steps_per_epoch
    cfg.epochs = round(min(MAX_EPOCHS, max(MIN_EPOCHS, epochs)), 2)
    total = math.ceil(cfg.epochs * steps_per_epoch)
    cfg.eval_every = max(10, min(50, total // 12))
    return cfg


def _noop_progress(_m: str, _d: int, _t: int) -> None:
    pass


def _never() -> bool:
    return False


# ── 1. Dữ liệu ──────────────────────────────────────────────────────────────────

def phonemize(text: str) -> str:
    from vieneu_utils.phonemize_text import normalize_to_chunks_v3_with_gaps, phonemize_text_with_emotions
    chunks, _ = normalize_to_chunks_v3_with_gaps(text, max_chars=1_000_000)
    return " ".join(phonemize_text_with_emotions(c) for c in chunks).strip()


def prepare_rows(clips: Sequence[Dict], engine, *, on_progress: Progress = _noop_progress,
                 should_stop: StopCheck = _never, min_sec: float = 2.0, max_sec: float = 15.0
                 ) -> List[Dict]:
    """``clips`` = ``[{"path", "text"}]`` → hàng huấn luyện (phones, codes, x-vector).

    ``engine`` là engine ONNX của v3 Turbo (``Vieneu(...).engine``): dùng đúng bộ mã
    hoá codec và speaker encoder như lúc suy luận.
    """
    import soundfile as sf
    spk = engine._ensure_speaker_encoder() if hasattr(engine, "_ensure_speaker_encoder") else engine.speaker_encoder
    rows: List[Dict] = []
    total = len(clips)
    for i, c in enumerate(clips, 1):
        if should_stop():
            raise TrainingCancelled()
        wav, sr = sf.read(str(c["path"]), dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
        dur = len(wav) / sr
        text = (c.get("text") or "").strip()
        if not text or not (min_sec <= dur <= max_sec):
            continue
        phones = phonemize(text)
        if not phones:
            continue
        codes = engine._encode_ref_wav(wav, sr)
        emb = np.asarray(spk.embed(wav, sr), dtype=np.float32).reshape(-1)
        rows.append({"file_name": Path(c["path"]).name, "text": text, "phones": phones,
                     "codes": np.asarray(codes, dtype=np.int64).tolist(),
                     "speaker_embedding": emb.tolist(), "duration": float(dur)})
        on_progress(f"Chuẩn bị dữ liệu {i}/{total}", i, total)
    return rows


def write_rows(rows: Sequence[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_rows(path: Path) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ── 2. Huấn luyện ───────────────────────────────────────────────────────────────

def _load_base(device, dtype):
    from transformers import AutoTokenizer
    from vieneu._v3_turbo_engine.hub_load_v3_turbo import load_v3_turbo_checkpoint
    tokenizer = AutoTokenizer.from_pretrained(BASE_REPO, subfolder=BASE_SUBFOLDER, trust_remote_code=False)
    model = load_v3_turbo_checkpoint(BASE_REPO, subfolder=BASE_SUBFOLDER, device=device, dtype=dtype)
    return tokenizer, model


def train_lora(rows: List[Dict], out_dir: Path, cfg: TrainConfig, *,
               on_progress: Progress = _noop_progress, should_stop: StopCheck = _never,
               log: Callable[[Dict], None] = lambda _r: None) -> Dict:
    """Huấn luyện LoRA, lưu ``out_dir/adapter``. Trả về số liệu cuối (loss, eval...)."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import get_scheduler

    from .data import V3TurboLoraDataset
    from .lora import attach_lora, save_adapter, trainable_parameters
    from .model import compute_loss

    if not torch.cuda.is_available():
        raise RuntimeError("Huấn luyện giọng cần GPU NVIDIA (CUDA).")
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_config.json").write_text(json.dumps(asdict(cfg), indent=1), encoding="utf-8")

    on_progress("Đang nạp mô hình gốc lên GPU…", 0, 1)
    tokenizer, model = _load_base(device, torch.float32)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    if cfg.grad_checkpoint:
        model.semantic_backbone.gradient_checkpointing_enable()
    peft_model = attach_lora(model, r=cfg.r, alpha=cfg.alpha, dropout=cfg.dropout, target=cfg.target)

    rows = list(rows)
    rng.shuffle(rows)
    n_eval = max(1, int(len(rows) * cfg.eval_ratio)) if len(rows) >= 20 else 0
    eval_rows, train_rows = rows[:n_eval], rows[n_eval:]
    mk = lambda rs: V3TurboLoraDataset(rs, tokenizer, model.config, max_length=cfg.max_length)  # noqa: E731
    train_ds = mk(train_rows)
    eval_ds = mk(eval_rows) if eval_rows else None
    # num_workers=0: trong app (Windows, bản .exe) không spawn tiến trình con.
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=0, collate_fn=train_ds.collate, pin_memory=True)
    eval_loader = (DataLoader(eval_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=eval_ds.collate)
                   if eval_ds else None)
    steps_per_epoch = max(1, math.ceil(len(train_loader) / cfg.grad_accum))
    total_steps = cfg.max_steps or max(1, math.ceil(cfg.epochs * steps_per_epoch))

    params = list(trainable_parameters(model))
    optim = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.95))
    sched = get_scheduler("cosine", optim, num_warmup_steps=math.ceil(total_steps * cfg.warmup_ratio),
                          num_training_steps=total_steps)
    use_bf16 = cfg.bf16 and torch.cuda.is_bf16_supported()
    autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16)  # noqa: E731

    @torch.no_grad()
    def evaluate():
        model.eval()
        tot, n, acc = 0.0, 0, 0.0
        for batch in eval_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with autocast():
                loss, m = compute_loss(model, batch, cfg.text_loss_weight, cfg.audio_loss_weight)
            tot += loss.item()
            acc += m["acc_cb0"]
            n += 1
        model.train()
        return tot / max(n, 1), acc / max(n, 1)

    metrics: Dict = {"total_steps": total_steps, "train_rows": len(train_ds),
                     "eval_rows": len(eval_ds) if eval_ds else 0}
    best_eval, best_step = math.inf, 0
    if eval_loader:
        le, ae = evaluate()
        metrics["eval_loss_start"] = round(le, 4)
        best_eval = le
        log({"step": 0, "eval_loss": round(le, 4), "eval_acc_cb0": round(ae, 4)})

    model.train()
    step, micro, t0 = 0, 0, time.perf_counter()
    run_loss, run_acc, n_run = 0.0, 0.0, 0
    done = False
    while not done:
        for batch in train_loader:
            if should_stop():
                raise TrainingCancelled()
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with autocast():
                loss, m = compute_loss(model, batch, cfg.text_loss_weight, cfg.audio_loss_weight)
            (loss / cfg.grad_accum).backward()
            run_loss += loss.item()
            run_acc += m["acc_cb0"]
            n_run += 1
            micro += 1
            if micro % cfg.grad_accum:
                continue
            if cfg.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            elapsed = time.perf_counter() - t0
            eta = elapsed / step * (total_steps - step)
            rec = {"step": step, "loss": round(run_loss / max(n_run, 1), 4),
                   "acc_cb0": round(run_acc / max(n_run, 1), 4), "elapsed_s": round(elapsed), "eta_s": round(eta)}
            run_loss, run_acc, n_run = 0.0, 0.0, 0
            if eval_loader and (step % cfg.eval_every == 0 or step == total_steps):
                le, ae = evaluate()
                rec.update({"eval_loss": round(le, 4), "eval_acc_cb0": round(ae, 4)})
                if le < best_eval:
                    best_eval, best_step = le, step
                    save_adapter(peft_model, out_dir / "adapter")   # giữ bản eval tốt nhất
            log(rec)
            on_progress(f"Huấn luyện bước {step}/{total_steps} · loss {rec['loss']:.3f}"
                        f" · còn khoảng {int(eta // 60)} phút", step, total_steps)
            if step >= total_steps:
                done = True
                break

    if not eval_loader or best_step == 0:
        save_adapter(peft_model, out_dir / "adapter")
        best_step = step
    metrics.update({"steps": step, "best_step": best_step,
                    "eval_loss_best": None if math.isinf(best_eval) else round(best_eval, 4),
                    "seconds": round(time.perf_counter() - t0)})
    del peft_model, model, optim
    torch.cuda.empty_cache()
    return metrics


# ── 3. Xuất mô hình + giọng ─────────────────────────────────────────────────────

def pick_reference_row(rows: Sequence[Dict], min_sec: float = 4.0, max_sec: float = 8.0) -> Optional[Dict]:
    """Câu 4-8 s có x-vector gần trung bình nhất: làm mẫu ngữ điệu cho giọng dựng sẵn."""
    cand = [r for r in rows if min_sec <= r["duration"] <= max_sec and r.get("codes")]
    if not cand:
        return None
    embs = np.asarray([r["speaker_embedding"] for r in rows], dtype=np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8
    centre = embs.mean(axis=0)
    centre /= np.linalg.norm(centre) + 1e-8

    def score(r):
        e = np.asarray(r["speaker_embedding"], dtype=np.float32)
        return float(e @ centre / (np.linalg.norm(e) + 1e-8)) + 0.01 * r["duration"]
    return max(cand, key=score)


def export_voice(adapter_dir: Path, out_dir: Path, *, voice_name: str, speaker_embs: Sequence[Sequence[float]],
                 description: str = "", gender: str = "", ref_codes: Optional[Sequence] = None,
                 on_progress: Progress = _noop_progress) -> Path:
    """Gộp LoRA → ``out_dir`` (bố cục như repo gốc) + ``voices_v3_turbo.json``.

    Giọng dựng sẵn dùng x-vector TRUNG BÌNH của mọi câu huấn luyện (ổn định hơn một
    clip lẻ) kèm mã tham chiếu của một câu tiêu biểu (``ref_codes``): đo trên 10.7
    phút dữ liệu, có mã tham chiếu thì giống giọng hơn (0.747 so với 0.713).
    """
    import torch

    from vieneu.long_reference import average_embeddings

    from .lora import export_merged, load_adapter, merge_lora_into

    on_progress("Đang gộp LoRA vào mô hình…", 0, 1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model = _load_base(device, torch.float32)
    merged = merge_lora_into(load_adapter(model, adapter_dir))
    export_merged(merged, tokenizer, BASE_REPO, out_dir, subfolder=BASE_SUBFOLDER, dtype=torch.float32)
    del merged, model
    torch.cuda.empty_cache()

    emb, _ = average_embeddings([np.asarray(e, dtype=np.float32) for e in speaker_embs])
    data = {"presets": {voice_name: {
        "description": description, "gender": gender,
        "speaker_emb": [round(float(x), 6) for x in emb.reshape(-1)],
        "codes": [list(map(int, f)) for f in ref_codes] if ref_codes is not None else None,
    }}, "default_voice": voice_name}
    (out_dir / "voices_v3_turbo.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    on_progress("Đã xuất mô hình", 1, 1)
    return out_dir
