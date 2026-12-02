"""Huấn luyện giọng chuyên sâu (LoRA) - VietVoice Studio.

Luồng của một "phiên huấn luyện" (job), mỗi bước người dùng bấm trên giao diện:

1. Tạo phiên: tên giọng + cam kết quyền sử dụng giọng (như nhân bản giọng).
2. Thêm âm thanh: thu micro hoặc nhập file, KHÔNG giới hạn thời lượng. Máy chủ đọc
   từng khối 2 phút (file dài hàng giờ không ngốn RAM), tự tách câu theo khoảng
   nghỉ, ghép thành câu 3-15 giây, chuẩn hoá âm lượng, chấm điểm và tự loại câu vỡ
   tiếng / quá ồn (người dùng bật lại được).
3. Nhận dạng chữ: PhoWhisper (VinAI, BSD-3-Clause) trên GPU viết lời từng câu;
   người dùng nghe lại và sửa chữ nếu sai.
4. Huấn luyện: chuẩn bị dữ liệu (CPU) → LoRA (GPU) → gộp mô hình + giọng dựng sẵn.
5. Dùng: nạp mô hình đã huấn luyện ("trained:<id>") như một mô hình trong app.

Dữ liệu nằm trong ``<models>/trained_voices/<id>/`` cạnh giọng tuỳ chỉnh, không gửi
đi đâu. Tất cả việc nặng chạy ở MỘT luồng nền (một việc một lúc), huỷ được.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from apps import remote_access, terms

ASR_MODEL = os.getenv("VIETVOICE_ASR_MODEL", "vinai/PhoWhisper-medium")
CLIP_MIN_SECONDS = 3.0
CLIP_TARGET_SECONDS = 12.0
CLIP_MAX_SECONDS = 15.0
BLOCK_SECONDS = 120.0
MIN_TRAIN_MINUTES = 2.0          # ít hơn thế thì nhân bản thường còn tốt hơn
RECOMMENDED_MINUTES = 10.0
_ID_RE = re.compile(r"^[a-z0-9]{12}$")

router = APIRouter(prefix="/api/training")
_THIS_MACHINE = [Depends(remote_access.require_this_machine)]

_lock = threading.RLock()        # bảo vệ file job.json
_worker_lock = threading.Lock()  # một việc nền một lúc
_worker: Dict[str, Any] = {"thread": None, "job": None, "task": None, "cancel": None}
_onnx_engine: Any = None


# ── Thư mục & lưu trữ ──────────────────────────────────────────────────────────

def root_dir() -> Path:
    """``<app>/models/trained_voices`` nếu ghi được, không thì ``%LOCALAPPDATA%``."""
    override = os.getenv("VIETVOICE_TRAINING_DIR")
    if override:
        p = Path(override)
    else:
        # Chọn một lần rồi giữ nguyên: phép thử ghi (.write_test) chạy đồng thời ở
        # hai luồng có thể thất bại ngẫu nhiên → phiên bị tìm nhầm thư mục (404).
        with _root_lock:
            p = _root_cache.get("dir")
            if p is None:
                from apps.runtime_paths import _is_writable, app_root
                d = app_root() / "models"
                if (d / "trained_voices").is_dir() or _is_writable(d):
                    p = d / "trained_voices"
                else:
                    base = os.getenv("LOCALAPPDATA") or str(Path.home())
                    p = Path(base) / "VietVoiceStudio" / "trained_voices"
                _root_cache["dir"] = p
    p.mkdir(parents=True, exist_ok=True)
    return p


_root_lock = threading.Lock()
_root_cache: Dict[str, Path] = {}


def job_dir(job_id: str) -> Path:
    if not _ID_RE.match(job_id or ""):
        raise HTTPException(status_code=404, detail="Không tìm thấy phiên huấn luyện.")
    d = root_dir() / job_id
    # Kiểm tra thư mục, không kiểm tra job.json: trên Windows, lúc job.json vừa bị
    # os.replace mà phần mềm khác (Defender, Search) còn giữ bản cũ, stat() lỗi
    # trong chốc lát và is_file() trả False - từng làm API báo 404 nhầm.
    if not d.is_dir():
        raise HTTPException(status_code=404, detail="Không tìm thấy phiên huấn luyện.")
    return d


def load_job(job_id: str) -> Dict[str, Any]:
    path = job_dir(job_id) / "job.json"
    with _lock:
        for attempt in range(40):            # chờ tối đa ~2 s qua lúc file đang bị thay
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                if attempt == 39:
                    if not path.parent.is_dir():
                        break
                    raise
                time.sleep(0.05)
    raise HTTPException(status_code=404, detail="Không tìm thấy phiên huấn luyện.")


def save_job(job: Dict[str, Any]) -> None:
    with _lock:
        d = root_dir() / job["id"]
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "job.json.tmp"
        tmp.write_text(json.dumps(job, ensure_ascii=False, indent=1), encoding="utf-8")
        for attempt in range(40):            # Windows: file đích có thể đang bị quét/đọc
            try:
                os.replace(tmp, d / "job.json")
                break
            except PermissionError:
                if attempt == 39:
                    raise
                time.sleep(0.05)


def update_job(job_id: str, fn: Callable[[Dict[str, Any]], None]) -> Dict[str, Any]:
    with _lock:
        job = load_job(job_id)
        fn(job)
        job["updated_at"] = _now()
        save_job(job)
        return job


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def list_jobs() -> List[Dict[str, Any]]:
    out = []
    for d in sorted(root_dir().iterdir()):
        f = d / "job.json"
        if f.is_file():
            try:
                out.append(json.loads(f.read_text(encoding="utf-8")))
            except Exception:  # noqa: BLE001 - file hỏng: bỏ qua, không làm sập danh sách
                continue
    return out


def summary(job: Dict[str, Any]) -> Dict[str, Any]:
    clips = job.get("clips", [])
    used = [c for c in clips if c.get("include")]
    return {
        "clips_total": len(clips),
        "clips_included": len(used),
        "clips_transcribed": sum(1 for c in used if (c.get("text") or "").strip()),
        "minutes_included": round(sum(c["duration"] for c in used) / 60.0, 2),
    }


def public_job(job: Dict[str, Any], with_clips: bool = True) -> Dict[str, Any]:
    out = {k: v for k, v in job.items() if k != "clips" and k != "authorization"}
    out["summary"] = summary(job)
    out["running"] = _worker.get("job") == job["id"] and _is_running()
    if with_clips:
        out["clips"] = job.get("clips", [])
    return out


# ── Tách câu từ âm thanh dài ───────────────────────────────────────────────────

def _wait_readable(path: Path, tries: int = 50) -> None:
    """File vừa ghi xong có thể đang bị trình diệt virus khoá tạm (Windows): chờ đọc được."""
    for attempt in range(tries):
        try:
            with open(path, "rb") as f:
                f.read(16)
            return
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(0.1)


def _blocks(path: Path) -> Tuple[int, Any]:
    """``(sr, iterator các khối mono float32)``: soundfile đọc dần; định dạng khác thì librosa."""
    _wait_readable(path)
    try:
        info = sf.info(str(path))
        sr = int(info.samplerate)
        block = int(BLOCK_SECONDS * sr)

        def gen():
            for b in sf.blocks(str(path), blocksize=block, dtype="float32", always_2d=True):
                yield b.mean(axis=1)
        return sr, gen()
    except Exception:  # noqa: BLE001
        import librosa
        data, sr = librosa.load(str(path), sr=None, mono=True)
        block = int(BLOCK_SECONDS * sr)
        return int(sr), (data[i:i + block] for i in range(0, len(data), block))


def group_phrases(spans: List[Tuple[int, int]], wav: np.ndarray, sr: int) -> List[Tuple[int, int]]:
    """Ghép các cụm có tiếng liền nhau thành câu 3-15 giây (mục tiêu ~12 giây).

    Không cắt giữa cụm; cụm đơn dài hơn 15 giây thì cắt ở chỗ êm nhất.
    """
    from vieneu.long_reference import _quietest_cut
    lo, target, hi = int(CLIP_MIN_SECONDS * sr), int(CLIP_TARGET_SECONDS * sr), int(CLIP_MAX_SECONDS * sr)
    pad = int(0.15 * sr)
    out: List[Tuple[int, int]] = []
    cur: Optional[Tuple[int, int]] = None
    for a, b in spans:
        a, b = max(0, a - pad), min(len(wav), b + pad)
        while b - a > hi:
            if cur is not None and cur[1] - cur[0] >= lo:
                out.append(cur)
            cur = None
            cut = _quietest_cut(wav, sr, a + lo, a + target)
            out.append((a, cut))
            a = cut
        if cur is None:
            cur = (a, b)
        elif b - cur[0] <= target or (cur[1] - cur[0] < lo and b - cur[0] <= hi):
            cur = (cur[0], b)
        else:
            if cur[1] - cur[0] >= lo:
                out.append(cur)
            cur = (a, b)
    if cur is not None and cur[1] - cur[0] >= lo:
        out.append(cur)
    return out


def segment_file(path: Path, clips_dir: Path, source: str, start_index: int,
                 should_stop: Callable[[], bool] = lambda: False,
                 on_progress: Callable[[float], None] = lambda _s: None) -> List[Dict[str, Any]]:
    """Cắt ``path`` thành các câu ``clips_dir/cNNNNN.wav`` → danh sách mô tả câu."""
    from vieneu.long_reference import condition_audio, score_window, speech_intervals
    clips_dir.mkdir(parents=True, exist_ok=True)
    sr, blocks = _blocks(path)
    carry = np.zeros(0, dtype=np.float32)
    carry_t0 = 0.0
    t_read = 0.0
    out: List[Dict[str, Any]] = []
    idx = start_index

    def emit(wav: np.ndarray, t0: float, final: bool) -> Tuple[np.ndarray, float]:
        nonlocal idx
        spans = speech_intervals(wav, sr)
        keep_from = len(wav)
        if not final and spans:
            # Cụm cuối có thể bị khối sau cắt đôi: để lại, ghép với khối sau.
            keep_from = spans[-1][0]
            spans = spans[:-1]
        for a, b in group_phrases(spans, wav, sr):
            seg = wav[a:b]
            sc = score_window(seg, sr, 0, len(seg))
            name = f"c{idx:05d}.wav"
            sf.write(str(clips_dir / name), condition_audio(seg, sr), sr, subtype="PCM_16")
            bad = sc.clipped_ratio > 0.002 or sc.snr_db < 12
            out.append({
                "id": name[:-4], "file": name, "source": source,
                "start": round(t0 + a / sr, 2), "duration": round((b - a) / sr, 2),
                "text": "", "include": not bad,
                "quality": round(sc.score, 3), "notes": sc.notes,
            })
            idx += 1
        rest = wav[keep_from:] if keep_from < len(wav) else np.zeros(0, dtype=np.float32)
        return rest, t0 + keep_from / sr

    for block in blocks:
        if should_stop():
            break
        wav = np.concatenate([carry, np.asarray(block, dtype=np.float32)])
        t_read += len(block) / sr
        carry, carry_t0 = emit(wav, carry_t0, final=False)
        if len(carry) > int(3 * CLIP_MAX_SECONDS * sr):       # không có khoảng nghỉ nào: cắt bớt
            carry, carry_t0 = emit(carry, carry_t0, final=True)
        on_progress(t_read)
    if len(carry) and not should_stop():
        emit(carry, carry_t0, final=True)
    return out


# ── Nhận dạng chữ (PhoWhisper) ─────────────────────────────────────────────────

def _tidy_text(text: str) -> str:
    t = re.sub(r"\s+", " ", (text or "")).strip()
    if not t:
        return ""
    t = t[0].upper() + t[1:]
    if t[-1] not in ".!?…,;:":
        t += "."
    return t


def transcribe_clips(paths: List[Path], on_progress: Callable[[int, int], None],
                     should_stop: Callable[[], bool], batch_size: int = 8) -> List[str]:
    import torch
    from transformers import pipeline
    if not torch.cuda.is_available():
        raise RuntimeError("Nhận dạng chữ cần GPU NVIDIA. Hãy cài hỗ trợ GPU trong Cài đặt.")
    asr = pipeline("automatic-speech-recognition", model=ASR_MODEL, device=0, torch_dtype=torch.float16)
    texts: List[str] = []
    for i in range(0, len(paths), batch_size):
        if should_stop():
            break
        batch = []
        for p in paths[i:i + batch_size]:
            wav, sr = sf.read(str(p), dtype="float32")
            if sr != 16000:
                import soxr
                wav = soxr.resample(wav, sr, 16000).astype(np.float32)
            batch.append({"raw": wav, "sampling_rate": 16000})
        res = asr(batch, batch_size=len(batch))
        texts += [_tidy_text(r.get("text", "")) for r in res]
        on_progress(min(len(paths), i + batch_size), len(paths))
    del asr
    torch.cuda.empty_cache()
    return texts


# ── Việc nền ───────────────────────────────────────────────────────────────────

def _is_running() -> bool:
    t = _worker.get("thread")
    return bool(t and t.is_alive())


def _progress(job_id: str, message: str, done: float = 0, total: float = 0) -> None:
    def fn(j):
        j["progress"] = {"message": message, "done": done, "total": total, "at": _now()}
    try:
        update_job(job_id, fn)
    except Exception:  # noqa: BLE001 - phiên bị xoá giữa chừng
        pass


def _start(job_id: str, task: str, target: Callable[[threading.Event], None]) -> None:
    with _worker_lock:
        if _is_running():
            raise HTTPException(status_code=409, detail="Đang có việc huấn luyện khác chạy. Chờ xong hoặc huỷ việc đó.")
        cancel = threading.Event()

        def run():
            try:
                update_job(job_id, lambda j: j.update(status=task, error=None))
                target(cancel)
            except Exception as e:  # noqa: BLE001
                # TrainingCancelled so theo tên: không import trainer (kéo torch) ở đây.
                cancelled = cancel.is_set() or type(e).__name__ == "TrainingCancelled"
                if not cancelled:
                    import traceback
                    print(f"⚠️ Huấn luyện giọng [{task}] lỗi:\n{traceback.format_exc()}", flush=True)
                try:
                    update_job(job_id, lambda j: j.update(
                        status="cancelled" if cancelled else "failed",
                        error=None if cancelled else f"{type(e).__name__}: {e}"))
                except Exception:  # noqa: BLE001
                    pass
            finally:
                _worker.update(thread=None, job=None, task=None, cancel=None)

        t = threading.Thread(target=run, name=f"voice-training-{task}", daemon=True)
        _worker.update(thread=t, job=job_id, task=task, cancel=cancel)
        t.start()


def _task_segment(job_id: str, uploads: List[Path], sources: List[str]) -> Callable[[threading.Event], None]:
    def run(cancel: threading.Event):
        d = job_dir(job_id)
        for up, src in zip(uploads, sources):
            if cancel.is_set():
                break
            start = len(load_job(job_id).get("clips", []))
            _progress(job_id, f"Đang tách câu: {src}", 0, 0)
            clips = segment_file(up, d / "clips", src, start, cancel.is_set,
                                 lambda s, src=src: _progress(job_id, f"Đang tách câu: {src} · {int(s // 60)} phút", s, 0))
            update_job(job_id, lambda j, clips=clips: j.setdefault("clips", []).extend(clips))
            try:
                up.unlink()          # chỉ giữ các câu đã cắt, không giữ file gốc
            except OSError:
                pass
        update_job(job_id, lambda j: j.update(status="cancelled" if cancel.is_set() else "collected",
                                              progress=None))
    return run


def _task_transcribe(job_id: str, only_missing: bool) -> Callable[[threading.Event], None]:
    def run(cancel: threading.Event):
        d = job_dir(job_id)
        job = load_job(job_id)
        todo = [c for c in job.get("clips", []) if c.get("include") and (not only_missing or not c.get("text"))]
        _progress(job_id, f"Đang nạp mô hình nhận dạng chữ ({ASR_MODEL})…", 0, len(todo))
        texts = transcribe_clips([d / "clips" / c["file"] for c in todo],
                                 lambda n, t: _progress(job_id, f"Nhận dạng chữ {n}/{t}", n, t), cancel.is_set)
        by_id = {c["id"]: t for c, t in zip(todo, texts)}

        def fn(j):
            for c in j.get("clips", []):
                if c["id"] in by_id:
                    c["text"] = by_id[c["id"]]
                    c["asr"] = True
            j["status"] = "cancelled" if cancel.is_set() else "transcribed"
            j["progress"] = None
        update_job(job_id, fn)
    return run


def _get_onnx_engine():
    global _onnx_engine
    if _onnx_engine is None:
        from vieneu import Vieneu
        _onnx_engine = Vieneu(mode="v3turbo", backend="onnx", precision="int8").engine
    return _onnx_engine


def _task_train(job_id: str, epochs: Optional[float], strength: float = 1.0) -> Callable[[threading.Event], None]:
    def run(cancel: threading.Event):
        from vieneu.finetune import trainer as tr
        d = job_dir(job_id)
        job = load_job(job_id)
        clips = [{"path": d / "clips" / c["file"], "text": c["text"]}
                 for c in job.get("clips", []) if c.get("include") and (c.get("text") or "").strip()]
        _progress(job_id, "Chuẩn bị dữ liệu…", 0, len(clips))
        rows = tr.prepare_rows(clips, _get_onnx_engine(), should_stop=cancel.is_set,
                               on_progress=lambda m, a, b: _progress(job_id, m, a, b))
        if not rows:
            raise RuntimeError("Không có câu nào dùng được (cần có chữ và dài 2-15 giây).")
        tr.write_rows(rows, d / "dataset.jsonl")
        minutes = sum(r["duration"] for r in rows) / 60.0
        cfg = tr.auto_config(len(rows), minutes, strength)
        if epochs:
            cfg.epochs = float(epochs)
        _progress(job_id, "Đang tải trọng số PyTorch của mô hình gốc (lần đầu)…", 0, 1)
        from huggingface_hub import snapshot_download
        snapshot_download(tr.BASE_REPO, allow_patterns=[f"{tr.BASE_SUBFOLDER}/*", "config.json",
                                                        "speaker_encoder.onnx", "denoiser.onnx"])
        log_path = d / "train_log.jsonl"

        def log(rec):
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        metrics = tr.train_lora(rows, d / "output", cfg, should_stop=cancel.is_set, log=log,
                                on_progress=lambda m, a, b: _progress(job_id, m, a, b))
        model_dir = d / "model"
        if model_dir.exists():
            shutil.rmtree(model_dir)
        tr.export_voice(d / "output" / "adapter", model_dir, voice_name=job["name"],
                        speaker_embs=[r["speaker_embedding"] for r in rows],
                        description=f"Giọng huấn luyện · {minutes:.0f} phút dữ liệu",
                        ref_codes=(tr.pick_reference_row(rows) or {}).get("codes"),
                        on_progress=lambda m, a, b: _progress(job_id, m, a, b))

        def fn(j):
            j.update(status="done", progress=None, model_dir=str(model_dir), trained_at=_now(),
                     metrics={**metrics, "minutes": round(minutes, 2), "rows": len(rows),
                              "epochs": cfg.epochs, "r": cfg.r})
        update_job(job_id, fn)
    return run


# ── Môi trường ─────────────────────────────────────────────────────────────────

def environment() -> Dict[str, Any]:
    import importlib.util
    has_torch = importlib.util.find_spec("torch") is not None
    has_peft = importlib.util.find_spec("peft") is not None
    cuda, name, vram = False, None, None
    if has_torch:
        try:
            import torch
            cuda = torch.cuda.is_available()
            if cuda:
                name = torch.cuda.get_device_name(0)
                vram = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1)
        except Exception:  # noqa: BLE001
            cuda = False
    ready = has_torch and has_peft and cuda
    reason = None
    if not has_torch or not cuda:
        reason = "Cần GPU NVIDIA và bộ hỗ trợ GPU. Mở Cài đặt → Cài hỗ trợ GPU."
    elif not has_peft:
        reason = "Thiếu thư viện huấn luyện (peft). Bấm Cài thư viện huấn luyện (khoảng 1 MB)."
    elif vram is not None and vram < 6:
        reason = f"GPU chỉ có {vram} GB, cần khoảng 6 GB để huấn luyện."
        ready = False
    return {"ready": ready, "reason": reason, "torch": has_torch, "peft": has_peft, "cuda": cuda,
            "gpu_name": name, "vram_gb": vram, "asr_model": ASR_MODEL,
            "min_minutes": MIN_TRAIN_MINUTES, "recommended_minutes": RECOMMENDED_MINUTES}


# ── API ────────────────────────────────────────────────────────────────────────

class CreateJobReq(BaseModel):
    name: str
    rights_confirmed: bool = False
    rights_version: str = ""


class ClipPatch(BaseModel):
    text: Optional[str] = None
    include: Optional[bool] = None


class TrainReq(BaseModel):
    epochs: Optional[float] = None       # đặt tay số epoch (bỏ qua strength)
    strength: float = Field(1.0, ge=0.25, le=4.0)   # 0.5 nhanh · 1 tự động · 2 kỹ


@router.get("/env")
async def get_env():
    return environment()


@router.post("/env/install", dependencies=_THIS_MACHINE)
async def install_env():
    """Cài bổ sung thư viện huấn luyện (peft) vào bộ hỗ trợ GPU đã có."""
    import asyncio

    from apps import gpu_installer
    try:
        await asyncio.to_thread(gpu_installer.install_training_deps)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Không cài được thư viện huấn luyện: {e}")
    return environment()


@router.get("/jobs")
async def get_jobs():
    return {"jobs": [public_job(j, with_clips=False) for j in list_jobs()]}


@router.post("/jobs", dependencies=_THIS_MACHINE)
async def create_job(req: CreateJobReq):
    name = (req.name or "").strip()
    if not name or len(name) > 60:
        raise HTTPException(status_code=400, detail="Tên giọng cần 1-60 ký tự.")
    if not req.rights_confirmed:
        raise HTTPException(status_code=400, detail="Hãy xác nhận quyền sử dụng giọng trước khi huấn luyện.")
    if req.rights_version != terms.TERMS_VERSION:
        raise HTTPException(status_code=409, detail="Cam kết đã được cập nhật. Tải lại trang và xác nhận lại.")
    job = {
        "id": secrets.token_hex(6), "name": name, "status": "collecting", "created_at": _now(),
        "updated_at": _now(), "clips": [], "progress": None, "error": None,
        "authorization": {"confirmed": True, "statement": terms.VOICE_RIGHTS_STATEMENT,
                          "terms_version": terms.TERMS_VERSION, "accepted_at": _now(),
                          "verification": "user_declaration"},
    }
    save_job(job)
    return public_job(job)


@router.get("/jobs/{job_id}")
async def get_job(job_id: str, clips: bool = True):
    """``clips=false``: chỉ trạng thái/tiến độ (giao diện hỏi liên tục khi đang chạy)."""
    return public_job(load_job(job_id), with_clips=clips)


@router.delete("/jobs/{job_id}", dependencies=_THIS_MACHINE)
async def delete_job(job_id: str):
    d = job_dir(job_id)
    if _worker.get("job") == job_id and _is_running():
        raise HTTPException(status_code=409, detail="Phiên đang chạy. Huỷ việc đang chạy trước khi xoá.")
    shutil.rmtree(d, ignore_errors=True)
    return {"status": "ok"}


_AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".webm", ".opus"}


@router.post("/jobs/{job_id}/audio", dependencies=_THIS_MACHINE)
async def add_audio(job_id: str, files: List[UploadFile] = File(...)):
    d = job_dir(job_id)
    up_dir = d / "uploads"
    up_dir.mkdir(parents=True, exist_ok=True)
    saved, names = [], []
    for f in files:
        ext = Path(f.filename or "").suffix.lower()
        if ext not in _AUDIO_EXT:
            raise HTTPException(status_code=400, detail=f"Không nhận định dạng {ext or 'không rõ'}.")
        p = up_dir / f"{int(time.time() * 1000)}_{len(saved)}{ext}"
        with open(p, "wb") as out:
            while True:
                chunk = await f.read(4 * 1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        saved.append(p)
        names.append(Path(f.filename or p.name).name)
    _start(job_id, "segmenting", _task_segment(job_id, saved, names))
    return public_job(load_job(job_id), with_clips=False)


@router.patch("/jobs/{job_id}/clips/{clip_id}", dependencies=_THIS_MACHINE)
async def patch_clip(job_id: str, clip_id: str, req: ClipPatch):
    def fn(j):
        for c in j.get("clips", []):
            if c["id"] == clip_id:
                if req.text is not None:
                    c["text"] = req.text.strip()[:500]
                    c["asr"] = False
                if req.include is not None:
                    c["include"] = bool(req.include)
                return
        raise HTTPException(status_code=404, detail="Không tìm thấy câu.")
    return {"clip": next(c for c in update_job(job_id, fn)["clips"] if c["id"] == clip_id)}


@router.get("/jobs/{job_id}/clips/{clip_id}/audio")
async def clip_audio(job_id: str, clip_id: str):
    if not re.match(r"^c\d{5}$", clip_id):
        raise HTTPException(status_code=404, detail="Không tìm thấy câu.")
    p = job_dir(job_id) / "clips" / f"{clip_id}.wav"
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy câu.")
    return FileResponse(str(p), media_type="audio/wav")


@router.post("/jobs/{job_id}/transcribe", dependencies=_THIS_MACHINE)
async def start_transcribe(job_id: str, only_missing: bool = True):
    env = environment()
    if not (env["torch"] and env["cuda"]):
        raise HTTPException(status_code=400, detail=env["reason"])
    job_dir(job_id)
    _start(job_id, "transcribing", _task_transcribe(job_id, only_missing))
    return public_job(load_job(job_id), with_clips=False)


@router.post("/jobs/{job_id}/train", dependencies=_THIS_MACHINE)
async def start_train(job_id: str, req: TrainReq):
    env = environment()
    if not env["ready"]:
        raise HTTPException(status_code=400, detail=env["reason"])
    s = summary(load_job(job_id))
    if s["clips_transcribed"] < 10 or s["minutes_included"] < MIN_TRAIN_MINUTES:
        raise HTTPException(status_code=400, detail=(
            f"Cần ít nhất {MIN_TRAIN_MINUTES:.0f} phút giọng nói có chữ (hiện có "
            f"{s['minutes_included']:.1f} phút, {s['clips_transcribed']} câu có chữ). "
            f"Nên có {RECOMMENDED_MINUTES:.0f}-30 phút."))
    _start(job_id, "training", _task_train(job_id, req.epochs, req.strength))
    return public_job(load_job(job_id), with_clips=False)


@router.post("/jobs/{job_id}/cancel", dependencies=_THIS_MACHINE)
async def cancel_job(job_id: str):
    if _worker.get("job") == job_id and _is_running() and _worker.get("cancel") is not None:
        _worker["cancel"].set()
    return {"status": "ok"}


def trained_models() -> List[Dict[str, Any]]:
    """Giọng đã huấn luyện xong, dạng mục trong danh sách mô hình (id ``trained:<id>``)."""
    out = []
    for j in list_jobs():
        md = j.get("model_dir")
        if j.get("status") == "done" and md and (Path(md) / "update" / "model.safetensors").is_file():
            out.append({"id": f"trained:{j['id']}", "job_id": j["id"], "name": j["name"],
                        "model_dir": md, "metrics": j.get("metrics", {}), "trained_at": j.get("trained_at")})
    return out


def trained_model_dir(model_id: str) -> Optional[Path]:
    for m in trained_models():
        if m["id"] == model_id:
            return Path(m["model_dir"])
    return None
