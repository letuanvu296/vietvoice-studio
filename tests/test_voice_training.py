"""Huấn luyện giọng chuyên sâu: tách câu từ file dài, API phiên huấn luyện.

Phần GPU (nhận dạng chữ, LoRA) được thay bằng hàm giả; phần CPU chạy thật.
"""
import io
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from apps import terms
from apps import voice_training as vt

SR = 16000


def _speech(seconds: float, sr: int = SR, seed: int = 0) -> np.ndarray:
    """Các "câu" 2.5 s có tiếng xen 0.6 s lặng, có ồn nền nhẹ."""
    rng = np.random.default_rng(seed)
    out, t = [], 0.0
    while t < seconds:
        n = int(2.5 * sr)
        x = np.arange(n) / sr
        out.append((0.2 * np.sin(2 * np.pi * 170 * x) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * x))).astype(np.float32))
        out.append(np.zeros(int(0.6 * sr), np.float32))
        t += 3.1
    wav = np.concatenate(out)[: int(seconds * sr)]
    return wav + 0.002 * rng.standard_normal(len(wav)).astype(np.float32)


@pytest.fixture()
def tmp_root(tmp_path, monkeypatch):
    monkeypatch.setenv("VIETVOICE_TRAINING_DIR", str(tmp_path / "trained"))
    return tmp_path


def test_tach_cau_file_dai_qua_nhieu_khoi(tmp_root, monkeypatch):
    monkeypatch.setattr(vt, "BLOCK_SECONDS", 20.0)          # buộc đi qua nhiều khối
    src = tmp_root / "dai.wav"
    sf.write(src, _speech(130), SR)
    clips = vt.segment_file(src, tmp_root / "clips", "dai.wav", 0)
    assert len(clips) >= 8
    total = sum(c["duration"] for c in clips)
    assert total > 100                                       # gần như không mất tiếng nói
    for c in clips:
        assert vt.CLIP_MIN_SECONDS - 0.01 <= c["duration"] <= vt.CLIP_MAX_SECONDS + 0.31
        assert (tmp_root / "clips" / c["file"]).is_file()
    starts = [c["start"] for c in clips]
    assert starts == sorted(starts)
    for a, b in zip(clips, clips[1:]):                       # không chồng lấn qua ranh giới khối
        assert a["start"] + a["duration"] <= b["start"] + 0.31
    assert [c["id"] for c in clips] == [f"c{i:05d}" for i in range(len(clips))]


def test_cau_vo_tieng_bi_bo_ra_mac_dinh(tmp_root):
    src = tmp_root / "vo.wav"
    sf.write(src, np.clip(_speech(30) * 20, -1, 1), SR)
    clips = vt.segment_file(src, tmp_root / "clips", "vo.wav", 0)
    assert clips and not any(c["include"] for c in clips)


def test_lam_gon_chu_nhan_dang():
    assert vt._tidy_text("  xin chào   các bạn ") == "Xin chào các bạn."
    assert vt._tidy_text("thật sao?") == "Thật sao?"
    assert vt._tidy_text("") == ""


def _client():
    from apps import web_stream as ws
    return TestClient(ws.app, base_url="http://127.0.0.1:8001")


def _wait_idle(timeout=30.0):
    t0 = time.time()
    while vt._is_running():
        if time.time() - t0 > timeout:
            raise TimeoutError
        time.sleep(0.05)


def test_phien_huan_luyen_tu_dau_den_cuoi(tmp_root, monkeypatch):
    c = _client()
    r = c.post("/api/training/jobs", json={"name": "Giọng tôi", "rights_confirmed": False,
                                            "rights_version": terms.TERMS_VERSION})
    assert r.status_code == 400                               # chưa cam kết quyền giọng
    r = c.post("/api/training/jobs", json={"name": "Giọng tôi", "rights_confirmed": True,
                                            "rights_version": terms.TERMS_VERSION})
    assert r.status_code == 200, r.text
    job = r.json()
    jid = job["id"]
    assert "authorization" not in job

    buf = io.BytesIO()
    sf.write(buf, _speech(200), SR, format="WAV")
    r = c.post(f"/api/training/jobs/{jid}/audio", files=[("files", ("thu.wav", buf.getvalue(), "audio/wav"))])
    assert r.status_code == 200, r.text
    _wait_idle()
    job = c.get(f"/api/training/jobs/{jid}").json()
    assert job["status"] == "collected"
    assert job["summary"]["clips_total"] >= 10
    assert not list((vt.root_dir() / jid / "uploads").glob("*"))   # file gốc không giữ lại

    # Chưa có chữ: chưa cho huấn luyện.
    monkeypatch.setattr(vt, "environment", lambda: {"ready": True, "reason": None, "torch": True, "cuda": True})
    r = c.post(f"/api/training/jobs/{jid}/train", json={})
    assert r.status_code == 400 and "phút" in r.json()["detail"]

    # Nhận dạng chữ (giả) rồi sửa tay một câu, bỏ một câu.
    monkeypatch.setattr(vt, "transcribe_clips",
                        lambda paths, on_progress, should_stop: [f"Câu số {i}." for i in range(len(paths))])
    assert c.post(f"/api/training/jobs/{jid}/transcribe").status_code == 200
    _wait_idle()
    job = c.get(f"/api/training/jobs/{jid}").json()
    assert job["status"] == "transcribed" and job["summary"]["clips_transcribed"] == job["summary"]["clips_included"]
    first = job["clips"][0]["id"]
    r = c.patch(f"/api/training/jobs/{jid}/clips/{first}", json={"text": "Sửa lại cho đúng."})
    assert r.json()["clip"]["text"] == "Sửa lại cho đúng." and r.json()["clip"]["asr"] is False
    r = c.patch(f"/api/training/jobs/{jid}/clips/{job['clips'][1]['id']}", json={"include": False})
    assert r.json()["clip"]["include"] is False
    assert c.get(f"/api/training/jobs/{jid}/clips/{first}/audio").status_code == 200
    assert c.get(f"/api/training/jobs/{jid}/clips/..%2Fjob/audio").status_code == 404

    # Huấn luyện (giả): đúng thứ tự các bước, ghi model_dir, hiện trong danh sách mô hình.
    from vieneu.finetune.trainer import auto_config as real_auto_config
    calls = []

    class FakeTrainer:
        BASE_REPO, BASE_SUBFOLDER = "x", "update"

        class TrainingCancelled(RuntimeError):
            pass

        @staticmethod
        def prepare_rows(clips, engine, should_stop, on_progress):
            calls.append(("prepare", len(clips)))
            return [{"duration": 10.0, "speaker_embedding": [1.0] * 192, "text": cl["text"]} for cl in clips]

        @staticmethod
        def write_rows(rows, path):
            calls.append(("write", len(rows)))

        @staticmethod
        def auto_config(n, minutes, strength=1.0):
            return real_auto_config(n, minutes, strength)

        @staticmethod
        def train_lora(rows, out_dir, cfg, should_stop, log, on_progress):
            calls.append(("train", cfg.epochs))
            log({"step": 1, "loss": 1.0})
            return {"steps": 1}

        @staticmethod
        def pick_reference_row(rows):
            return None

        @staticmethod
        def export_voice(adapter, model_dir, voice_name, speaker_embs, description, ref_codes, on_progress):
            calls.append(("export", voice_name))
            (model_dir / "update").mkdir(parents=True)
            (model_dir / "update" / "model.safetensors").write_bytes(b"x")

    import sys
    import types
    fake_mod = types.ModuleType("vieneu.finetune.trainer")
    fake_mod.__dict__.update({k: getattr(FakeTrainer, k) for k in dir(FakeTrainer) if not k.startswith("__")})
    monkeypatch.setitem(sys.modules, "vieneu.finetune.trainer", fake_mod)
    import vieneu.finetune as vf
    monkeypatch.setattr(vf, "trainer", fake_mod, raising=False)
    monkeypatch.setattr(vt, "_get_onnx_engine", lambda: object())
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: None)

    r = c.post(f"/api/training/jobs/{jid}/train", json={"strength": 9})
    assert r.status_code == 422                               # ngoài khoảng cho phép
    r = c.post(f"/api/training/jobs/{jid}/train", json={"epochs": 1})
    assert r.status_code == 200, r.text
    _wait_idle()
    job = c.get(f"/api/training/jobs/{jid}").json()
    assert job["status"] == "done", job.get("error")
    assert [k for k, _ in calls] == ["prepare", "write", "train", "export"]
    assert calls[2] == ("train", 1.0) and calls[3] == ("export", "Giọng tôi")
    assert job["metrics"]["rows"] == job["summary"]["clips_transcribed"]
    models = vt.trained_models()
    assert [m["id"] for m in models] == [f"trained:{jid}"]
    assert vt.trained_model_dir(f"trained:{jid}") == Path(job["model_dir"])

    assert c.delete(f"/api/training/jobs/{jid}").status_code == 200
    assert vt.trained_models() == []


def test_id_phien_la_bi_tu_choi(tmp_root):
    c = _client()
    assert c.get("/api/training/jobs/..%2F..%2Fetc").status_code == 404
    assert c.get("/api/training/jobs/abcdefabcdef").status_code == 404


def test_trang_web_la_khong_tao_duoc_phien(tmp_root):
    c = _client()
    r = c.post("/api/training/jobs", headers={"Origin": "https://evil.example"},
               json={"name": "x", "rights_confirmed": True, "rights_version": terms.TERMS_VERSION})
    assert r.status_code == 403


def test_cau_hinh_tu_dong_theo_so_buoc():
    from vieneu.finetune.trainer import TARGET_STEPS, auto_config
    import math
    for rows, minutes in ((66, 10.7), (360, 60), (1500, 240)):
        cfg = auto_config(rows, minutes)
        n_train = rows - max(1, int(rows * cfg.eval_ratio))
        spe = math.ceil(math.ceil(n_train / cfg.batch_size) / cfg.grad_accum)
        steps = math.ceil(cfg.epochs * spe)
        assert steps >= TARGET_STEPS * 0.9 or cfg.epochs == 3.0
        assert cfg.epochs >= 3.0 and cfg.eval_every >= 10
    assert auto_config(66, 10.7, 2).epochs > auto_config(66, 10.7).epochs > auto_config(66, 10.7, 0.5).epochs
    assert auto_config(360, 60).r == 32


def test_chon_cau_mau_ngu_dieu():
    from vieneu.finetune.trainer import pick_reference_row
    rng = np.random.default_rng(0)
    centre = rng.standard_normal(192)
    rows = [{"duration": d, "codes": [[1] * 16], "speaker_embedding": (centre + n * rng.standard_normal(192)).tolist()}
            for d, n in ((10.0, 0.0), (6.0, 2.0), (5.0, 0.1), (2.5, 0.0))]
    assert pick_reference_row(rows)["duration"] == 5.0      # 4-8 s, gần trung bình nhất
    assert pick_reference_row([rows[0], rows[3]]) is None
