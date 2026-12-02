"""Nhân bản giọng từ mẫu DÀI (VietVoice Studio).

Vì sao cần: engine v3 Turbo chỉ nhìn 8 giây đầu của đoạn mẫu. Người dùng có nói
30-60 giây thì phần còn lại bị bỏ, dù chính phần đó giúp mô hình bắt âm sắc
chuẩn hơn. Module này tách việc "nghe nhiều" ra khỏi engine:

1. ``condition_audio``  - lọc ù tần thấp (high-pass ~70 Hz) và đưa âm lượng giọng
   nói về mức chuẩn, chặn đỉnh để không vỡ tiếng. Mic rẻ / nói xa mic đều ổn hơn.
2. ``split_windows``    - cắt bản thu thành các khúc 3-8 giây, mỗi khúc là các câu
   liền nhau (giữ nguyên khoảng nghỉ tự nhiên giữa câu), không cắt giữa từ.
3. ``score_window``     - chấm điểm từng khúc: độ sạch (khoảng cách tiếng nói - nền),
   tỉ lệ có tiếng, vỡ tiếng, quá nhỏ.
4. ``average_embeddings`` - dấu vân giọng (x-vector) = trung bình các khúc tốt, bỏ
   khúc lệch hẳn (người khác chen vào, tiếng ồn lớn).

Khúc điểm cao nhất được dùng làm đoạn mẫu mã hoá (ngữ điệu), các khúc tốt còn lại
góp vào dấu vân giọng. Chỉ dùng numpy (+ scipy/librosa nếu có) để chạy được cả
bản CPU lẫn GPU.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

# Mẫu có ít hơn mức này giây tiếng nói thì đi đường cũ (một khúc, như trước đây).
LONG_REF_MIN_SPEECH_SECONDS = 10.0
WINDOW_MIN_SECONDS = 3.0
WINDOW_MAX_SECONDS = 8.0
MAX_WINDOWS = 12            # đủ để dấu vân giọng ổn định, không bắt chờ quá lâu
OUTLIER_COSINE = 0.70       # khúc lệch tâm hơn mức này coi là người khác / ồn
TARGET_SPEECH_DBFS = -20.0  # âm lượng giọng nói sau chuẩn hoá
PEAK_LIMIT = 0.89           # ~ -1 dBFS
HIGHPASS_HZ = 70.0

_FRAME = 0.025
_HOP = 0.010


def _db(x: np.ndarray | float) -> np.ndarray | float:
    return 20.0 * np.log10(np.maximum(x, 1e-8))


def frame_rms(wav: np.ndarray, sr: int) -> np.ndarray:
    """RMS theo khung 25 ms, bước 10 ms."""
    n, hop = max(1, int(_FRAME * sr)), max(1, int(_HOP * sr))
    if len(wav) < n:
        return np.array([float(np.sqrt(np.mean(wav ** 2))) if len(wav) else 0.0])
    count = 1 + (len(wav) - n) // hop
    idx = np.arange(n)[None, :] + hop * np.arange(count)[:, None]
    return np.sqrt(np.mean(wav[idx] ** 2, axis=1))


def _highpass(wav: np.ndarray, sr: int, cutoff: float = HIGHPASS_HZ) -> np.ndarray:
    try:
        from scipy.signal import butter, sosfiltfilt
        sos = butter(2, cutoff, btype="highpass", fs=sr, output="sos")
        return sosfiltfilt(sos, wav).astype(np.float32)
    except Exception:  # noqa: BLE001 - thiếu scipy: chỉ bỏ thành phần một chiều
        return (wav - float(np.mean(wav))).astype(np.float32)


def condition_audio(wav: np.ndarray, sr: int) -> np.ndarray:
    """Lọc ù + chuẩn hoá âm lượng phần CÓ TIẾNG về ``TARGET_SPEECH_DBFS``, chặn đỉnh."""
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if wav.size == 0:
        return wav
    wav = _highpass(wav, sr)
    rms = frame_rms(wav, sr)
    if not np.any(rms > 1e-6):
        return wav
    # Mức tiếng nói = trung bình các khung to (trên phân vị 60): không bị khoảng
    # lặng kéo xuống, nên câu nói nhỏ và câu nói to được đưa về cùng mặt bằng.
    loud = rms[rms >= np.percentile(rms, 60)]
    speech_db = float(_db(np.sqrt(np.mean(loud ** 2))))
    gain = 10.0 ** ((TARGET_SPEECH_DBFS - speech_db) / 20.0)
    gain = float(np.clip(gain, 0.1, 20.0))   # không khuếch đại vô hạn tiếng ồn nền
    out = wav * gain
    peak = float(np.max(np.abs(out)))
    if peak > PEAK_LIMIT:
        out = out * (PEAK_LIMIT / peak)
    return out.astype(np.float32)


def speech_intervals(wav: np.ndarray, sr: int, merge_gap: float = 0.35) -> List[Tuple[int, int]]:
    """Các đoạn có tiếng ``[(start, end)]`` (mẫu), gộp các đoạn cách nhau < ``merge_gap`` s.

    Ngưỡng tự thích nghi theo nền ồn của chính bản thu (phân vị 10 của mức âm) thay
    vì "thấp hơn đỉnh X dB": bản thu micro có ồn nền thì khoảng nghỉ giữa câu vẫn
    được nhận ra, không bị coi cả bản thu là một câu dài.
    """
    rms = frame_rms(wav, sr)
    hop = max(1, int(_HOP * sr))
    db = _db(rms)
    noise_db = float(np.percentile(db, 10))
    peak_db = float(np.percentile(db, 99))
    thr = max(noise_db + 8.0, peak_db - 45.0)
    on = db > thr
    spans: List[Tuple[int, int]] = []
    start = None
    for i, v in enumerate(on):
        if v and start is None:
            start = i
        elif not v and start is not None:
            spans.append((start * hop, min(len(wav), i * hop + hop)))
            start = None
    if start is not None:
        spans.append((start * hop, len(wav)))
    merged: List[Tuple[int, int]] = []
    for a, b in spans:
        if merged and a - merged[-1][1] < merge_gap * sr:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    # Bỏ tiếng "tách", tiếng gõ phím ngắn hơn 0.25 s.
    return [(a, b) for a, b in merged if b - a >= 0.25 * sr]


def _quietest_cut(wav: np.ndarray, sr: int, a: int, b: int) -> int:
    """Điểm cắt êm nhất (khung nhỏ tiếng nhất) trong ``[a, b)`` - tránh cắt giữa từ."""
    seg = wav[a:b]
    rms = frame_rms(seg, sr)
    if rms.size == 0:
        return b
    return a + int(np.argmin(rms)) * max(1, int(_HOP * sr))


def speech_seconds(wav: np.ndarray, sr: int) -> float:
    return sum(b - a for a, b in speech_intervals(wav, sr)) / float(sr)


def split_windows(wav: np.ndarray, sr: int, min_s: float = WINDOW_MIN_SECONDS,
                  max_s: float = WINDOW_MAX_SECONDS, pad_s: float = 0.15
                  ) -> List[Tuple[int, int]]:
    """Ghép các câu liền nhau thành khúc ``[min_s, max_s]`` giây, không cắt giữa câu.

    Câu đơn dài hơn ``max_s`` thì cắt cứng thành các khúc ``max_s`` (hiếm khi nói
    liền 8 giây không ngắt hơi).
    """
    pad, lo, hi = int(pad_s * sr), int(min_s * sr), int(max_s * sr)
    windows: List[Tuple[int, int]] = []
    cur: Optional[Tuple[int, int]] = None
    for a, b in speech_intervals(wav, sr):
        a, b = max(0, a - pad), min(len(wav), b + pad)
        while b - a > hi:                       # câu quá dài: cắt ở chỗ êm nhất
            if cur is not None and cur[1] - cur[0] >= lo:
                windows.append(cur)
            cur = None
            cut = _quietest_cut(wav, sr, a + lo, a + hi)
            windows.append((a, cut))
            a = cut
        if cur is None:
            cur = (a, b)
        elif b - cur[0] <= hi:
            cur = (cur[0], b)
        else:
            if cur[1] - cur[0] >= lo:
                windows.append(cur)
            cur = (a, b)
    if cur is not None and cur[1] - cur[0] >= lo:
        windows.append(cur)
    return windows


@dataclass
class WindowScore:
    start: float            # giây, trong bản thu gốc
    end: float
    score: float
    snr_db: float
    speech_ratio: float
    clipped_ratio: float
    level_db: float
    notes: List[str] = field(default_factory=list)


def score_window(raw: np.ndarray, sr: int, start: int, end: int) -> WindowScore:
    """Chấm khúc ``raw[start:end]`` (âm thanh GỐC, chưa chuẩn hoá) - càng cao càng tốt."""
    seg = np.asarray(raw[start:end], dtype=np.float32)
    rms = frame_rms(seg, sr)
    hi_db = float(_db(np.percentile(rms, 95)))
    lo_db = float(_db(np.percentile(rms, 10)))
    snr = hi_db - lo_db
    speech_ratio = float(np.mean(rms > np.percentile(rms, 95) * 0.1)) if rms.size else 0.0
    clipped = float(np.mean(np.abs(seg) >= 0.985)) if seg.size else 0.0
    level = hi_db
    notes: List[str] = []
    score = min(snr, 45.0) / 45.0                    # độ sạch: 0..1
    score += 0.5 * min(speech_ratio, 0.85) / 0.85    # nói liền mạch, ít khoảng lặng
    # Khúc dài cho x-vector ổn định hơn và mẫu ngữ điệu đủ câu: ưu tiên 6-8 giây.
    score += 0.4 * min((end - start) / sr, 6.0) / 6.0
    if clipped > 0.001:
        score -= min(1.0, clipped * 200)             # vỡ tiếng: phạt nặng
        notes.append("vỡ tiếng")
    if level < -38:
        score -= 0.3
        notes.append("nói nhỏ")
    if snr < 20:
        notes.append("ồn nền")
    return WindowScore(start / sr, end / sr, float(score), snr, speech_ratio, clipped, level, notes)


def average_embeddings(embs: Sequence[np.ndarray], weights: Optional[Sequence[float]] = None,
                       outlier_cos: float = OUTLIER_COSINE) -> Tuple[np.ndarray, List[int]]:
    """Trung bình x-vector của nhiều khúc → ``(emb, chỉ_số_khúc_được_dùng)``.

    Trung bình trên vector đã chuẩn hoá (theo hướng), bỏ khúc lệch tâm, rồi trả về
    đúng độ lớn trung bình của các khúc - giữ vector trong vùng mô hình đã học.
    """
    arr = np.stack([np.asarray(e, dtype=np.float32).reshape(-1) for e in embs])
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    unit = arr / np.maximum(norms, 1e-8)
    w = np.ones(len(arr), dtype=np.float32) if weights is None else np.asarray(weights, dtype=np.float32)
    w = np.maximum(w, 1e-3)
    keep = np.arange(len(arr))
    for _ in range(2):                               # tâm → bỏ lệch → tâm lại
        centroid = (unit[keep] * w[keep, None]).sum(0)
        centroid /= max(float(np.linalg.norm(centroid)), 1e-8)
        cos = unit @ centroid
        new_keep = np.where(cos >= outlier_cos)[0]
        if len(new_keep) == 0:
            new_keep = np.array([int(np.argmax(cos))])
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    centroid = (unit[keep] * w[keep, None]).sum(0)
    centroid /= max(float(np.linalg.norm(centroid)), 1e-8)
    emb = centroid * float(np.mean(norms[keep]))
    return emb.astype(np.float32), [int(i) for i in keep]


def pick_prosody_window(scores: Sequence[WindowScore], candidates: Sequence[int],
                        min_seconds: float = 5.0) -> int:
    """Khúc làm mẫu ngữ điệu: điểm cao nhất trong các khúc đủ dài (>= ``min_seconds``)."""
    long_enough = [i for i in candidates if scores[i].end - scores[i].start >= min_seconds]
    pool = long_enough or list(candidates)
    return max(pool, key=lambda i: scores[i].score)


def quality_label(scores: Sequence[WindowScore]) -> str:
    """Nhận xét tổng thể cho giao diện: tot / kha / kem."""
    if not scores:
        return "kem"
    best = sorted((s.score for s in scores), reverse=True)[: max(1, len(scores) // 2)]
    m = float(np.mean(best))
    if m >= 1.05:
        return "tot"
    if m >= 0.75:
        return "kha"
    return "kem"
