"""Nhân bản giọng từ mẫu dài (vieneu.long_reference + V3TurboVieNeuTTS)."""
from pathlib import Path

import numpy as np
import soundfile as sf

from vieneu import long_reference as lr

SR = 16000


def _speech_like(seconds: float, sr: int = SR, freq: float = 180.0, amp: float = 0.3,
                 seed: int = 0) -> np.ndarray:
    """Các "câu" 1.2 s có tiếng xen 0.5 s lặng - đủ giống giọng nói cho VAD."""
    rng = np.random.default_rng(seed)
    out, t = [], 0.0
    while t < seconds:
        n = int(1.2 * sr)
        x = np.arange(n) / sr
        tone = amp * np.sin(2 * np.pi * freq * x) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * x))
        out.append(tone.astype(np.float32) + 0.001 * rng.standard_normal(n).astype(np.float32))
        out.append(0.001 * rng.standard_normal(int(0.5 * sr)).astype(np.float32))
        t += 1.7
    return np.concatenate(out)[: int(seconds * sr)]


def test_condition_audio_dua_giong_nho_ve_muc_chuan_va_khong_vo():
    quiet = _speech_like(6, amp=0.01)
    out = lr.condition_audio(quiet, SR)
    assert out.shape == quiet.shape
    assert np.max(np.abs(out)) <= lr.PEAK_LIMIT + 1e-6
    assert np.sqrt(np.mean(out ** 2)) > 5 * np.sqrt(np.mean(quiet ** 2))


def test_condition_audio_chan_dinh_khi_qua_to():
    loud = np.clip(_speech_like(4, amp=2.0), -1, 1)
    assert np.max(np.abs(lr.condition_audio(loud, SR))) <= lr.PEAK_LIMIT + 1e-6


def test_split_windows_trong_khoang_3_8_giay_va_khong_cat_giua_cau():
    wav = _speech_like(40)
    wins = lr.split_windows(wav, SR)
    assert len(wins) >= 4
    for a, b in wins:
        assert lr.WINDOW_MIN_SECONDS * SR <= b - a <= lr.WINDOW_MAX_SECONDS * SR + 1
    for (a1, b1), (a2, b2) in zip(wins, wins[1:]):
        assert b1 <= a2


def test_score_window_phat_khuc_vo_tieng_va_on():
    clean = _speech_like(6)
    noisy = clean + 0.05 * np.random.default_rng(1).standard_normal(len(clean)).astype(np.float32)
    clipped = np.clip(clean * 8, -1, 1)
    s_clean = lr.score_window(clean, SR, 0, len(clean))
    assert s_clean.score > lr.score_window(noisy, SR, 0, len(noisy)).score
    s_clip = lr.score_window(clipped, SR, 0, len(clipped))
    assert s_clip.score < s_clean.score and "vỡ tiếng" in s_clip.notes


def test_average_embeddings_bo_khuc_lech_va_giu_do_lon():
    rng = np.random.default_rng(0)
    base = rng.standard_normal(192).astype(np.float32)
    same = [base * 10 + 0.5 * rng.standard_normal(192).astype(np.float32) for _ in range(5)]
    other = rng.standard_normal(192).astype(np.float32) * 10
    emb, kept = lr.average_embeddings(same + [other])
    assert 5 not in kept and len(kept) == 5
    cos = emb @ base / (np.linalg.norm(emb) * np.linalg.norm(base))
    assert cos > 0.99
    assert abs(np.linalg.norm(emb) - np.mean([np.linalg.norm(e) for e in same])) < 1.0


class _FakeEngine:
    """Ghi lại các khúc engine nhận; x-vector = vector cố định + nhiễu nhỏ."""

    def __init__(self):
        self.calls = []
        self._rng = np.random.default_rng(3)
        self._base = self._rng.standard_normal(192).astype(np.float32) * 8

    def prepare_reference(self, path, denoise=True, use_ref_codes=True):
        wav, sr = sf.read(path, dtype="float32")
        self.calls.append((len(wav) / sr, denoise, use_ref_codes))
        emb = self._base + 0.1 * self._rng.standard_normal(192).astype(np.float32)
        codes = np.zeros((int(len(wav) / sr * 12.5), 16), dtype=np.int64) if use_ref_codes else None
        return emb, codes


def _tts(engine):
    from collections import OrderedDict

    from vieneu.v3turbo import V3TurboVieNeuTTS
    tts = V3TurboVieNeuTTS.__new__(V3TurboVieNeuTTS)
    tts.engine = engine
    tts._ref_cache = OrderedDict()
    return tts


def test_mau_dai_dung_nhieu_khuc_va_mot_doan_ngu_dieu(tmp_path: Path):
    path = tmp_path / "dai.wav"
    sf.write(path, _speech_like(45), SR)
    engine = _FakeEngine()
    tts = _tts(engine)
    emb, codes = tts._enroll_reference(path, denoise=True, use_ref_codes=True)
    rep = tts.last_enroll_report
    assert rep["mode"] == "long"
    assert rep["windows_used"] >= 4 and rep["seconds_used"] > 20
    assert codes is not None and emb.shape == (192,)
    # Một lần mã hoá ngữ điệu (khúc tốt nhất, <= 8 s), các lần còn lại chỉ lấy x-vector.
    assert sum(1 for _, _, c in engine.calls if c) == 1
    assert all(d <= lr.WINDOW_MAX_SECONDS + 0.01 for d, _, _ in engine.calls)
    # Gọi lại cùng file: lấy từ cache, báo cáo vẫn còn.
    n = len(engine.calls)
    tts._enroll_reference(path, denoise=True, use_ref_codes=True)
    assert len(engine.calls) == n and tts.last_enroll_report["mode"] == "long"


def test_mau_ngan_van_di_duong_cu(tmp_path: Path):
    path = tmp_path / "ngan.wav"
    sf.write(path, _speech_like(6), SR)
    engine = _FakeEngine()
    tts = _tts(engine)
    tts._enroll_reference(path, denoise=False, use_ref_codes=True)
    assert tts.last_enroll_report == {"mode": "short"}
    assert len(engine.calls) == 1 and engine.calls[0][1:] == (False, True)


def test_nhan_ra_khoang_nghi_giua_cau_ca_khi_co_on_nen():
    rng = np.random.default_rng(5)
    wav = _speech_like(30, amp=0.075) + 0.004 * rng.standard_normal(30 * SR).astype(np.float32)
    spans = lr.speech_intervals(wav, SR)
    assert len(spans) >= 10                     # từng "câu" 1.2 s, không gộp thành một
    assert lr.speech_seconds(wav, SR) < 25      # khoảng nghỉ không bị tính là tiếng nói
