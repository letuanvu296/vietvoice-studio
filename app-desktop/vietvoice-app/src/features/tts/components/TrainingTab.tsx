import {
  AlertTriangle,
  Brain,
  CheckCircle2,
  Cpu,
  FileUp,
  Mic,
  Play,
  Plus,
  Square,
  Trash2,
  Wand2,
  X,
} from "lucide-react";
import type React from "react";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  type ConsentInfo,
  fetchConsentInfo,
  switchModel,
  type TrainingClip,
  type TrainingEnv,
  type TrainingJob,
  trainingApi,
} from "../api";
import { READING_SCRIPT } from "../reading-script";
import { encodeWav } from "../ref-audio";

interface TrainingTabProps {
  apiUrl: string;
  isActive: boolean;
  onModelSwitched: (modelName: string) => void;
}

const errorText = (err: unknown, fallback: string) =>
  err instanceof Error && err.message ? err.message : fallback;

// Máy chủ tự đọc các định dạng này (libsndfile); định dạng khác được giải mã ngay
// trong app rồi gửi WAV.
const SERVER_FORMATS = [".wav", ".mp3", ".flac", ".ogg"];
const ACCEPT = ".wav,.mp3,.flac,.ogg,.m4a,.aac,.webm,.opus,audio/*";
// Thu micro: gửi lên từng phần 60 giây để bản thu dài bao lâu cũng không đầy RAM.
const RECORD_CHUNK_SECONDS = 60;
const CLIPS_PER_PAGE = 40;

const STATUS_TEXT: Record<TrainingJob["status"], string> = {
  collecting: "Chưa có âm thanh",
  segmenting: "Đang tách câu",
  collected: "Đã tách câu",
  transcribing: "Đang nhận dạng chữ",
  transcribed: "Đã có chữ",
  training: "Đang huấn luyện",
  done: "Đã huấn luyện xong",
  failed: "Lỗi",
  cancelled: "Đã huỷ",
};

const mmss = (s: number) =>
  `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

async function decodeToWav(file: File): Promise<Blob> {
  const ctx = new AudioContext();
  try {
    const buf = await ctx.decodeAudioData(await file.arrayBuffer());
    const mono = new Float32Array(buf.length);
    for (let ch = 0; ch < buf.numberOfChannels; ch++) {
      const data = buf.getChannelData(ch);
      for (let i = 0; i < data.length; i++) {
        mono[i] += data[i] / buf.numberOfChannels;
      }
    }
    return encodeWav(mono, buf.sampleRate);
  } finally {
    ctx.close().catch(() => undefined);
  }
}

export const TrainingTab: React.FC<TrainingTabProps> = ({
  apiUrl,
  isActive,
  onModelSwitched,
}) => {
  const [env, setEnv] = useState<TrainingEnv | null>(null);
  const [consent, setConsent] = useState<ConsentInfo | null>(null);
  const [jobs, setJobs] = useState<TrainingJob[]>([]);
  const [job, setJob] = useState<TrainingJob | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [newName, setNewName] = useState("Giọng của tôi");
  const [agreed, setAgreed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [page, setPage] = useState(0);
  const [strength, setStrength] = useState(1);
  const [usingModel, setUsingModel] = useState(false);
  // Xoá cần bấm hai lần (không dùng hộp thoại confirm của trình duyệt).
  const [confirmDelete, setConfirmDelete] = useState(false);
  useEffect(() => setConfirmDelete(false), [job?.id]);
  const fileRef = useRef<HTMLInputElement>(null);

  // Thu micro (PCM trực tiếp, gửi từng phần).
  const [recording, setRecording] = useState(false);
  const [recSeconds, setRecSeconds] = useState(0);
  const [scriptIndex, setScriptIndex] = useState(0);
  const recRef = useRef<{
    ctx: AudioContext;
    node: ScriptProcessorNode;
    stream: MediaStream;
    buffers: Float32Array[];
    samples: number;
    part: number;
  } | null>(null);

  const refreshJobs = useCallback(async () => {
    try {
      setJobs((await trainingApi.list(apiUrl)).jobs);
    } catch (err) {
      setError(errorText(err, "Không tải được danh sách phiên huấn luyện."));
    }
  }, [apiUrl]);

  const openJob = useCallback(
    async (id: string) => {
      try {
        setJob(await trainingApi.get(apiUrl, id));
        setPage(0);
        setError(null);
      } catch (err) {
        setError(errorText(err, "Không mở được phiên huấn luyện."));
      }
    },
    [apiUrl]
  );

  useEffect(() => {
    if (!isActive) {
      return;
    }
    trainingApi
      .env(apiUrl)
      .then(setEnv)
      .catch(() => setEnv(null));
    fetchConsentInfo(apiUrl)
      .then(setConsent)
      .catch(() => setConsent(null));
    refreshJobs();
  }, [apiUrl, isActive, refreshJobs]);

  // Đang chạy việc nền: hỏi tiến độ (không kèm danh sách câu), xong thì nạp đủ.
  const running = job?.running ?? false;
  const jobId = job?.id;
  useEffect(() => {
    if (!(isActive && running && jobId)) {
      return;
    }
    const timer = setInterval(async () => {
      try {
        const light = await trainingApi.get(apiUrl, jobId, false);
        if (light.running) {
          setJob((prev) =>
            prev ? { ...prev, ...light, clips: prev.clips } : light
          );
        } else {
          await openJob(jobId);
          refreshJobs();
        }
      } catch {
        // mạng chập chờn: lần sau hỏi lại
      }
    }, 1500);
    return () => clearInterval(timer);
  }, [apiUrl, isActive, running, jobId, openJob, refreshJobs]);

  const run = async (fn: () => Promise<unknown>, fallback: string) => {
    setBusy(true);
    setError(null);
    try {
      await fn();
    } catch (err) {
      setError(errorText(err, fallback));
    } finally {
      setBusy(false);
    }
  };

  const createJob = () =>
    run(async () => {
      const created = await trainingApi.create(apiUrl, {
        name: newName.trim(),
        rights_confirmed: agreed,
        rights_version: consent?.terms_version ?? "",
      });
      await refreshJobs();
      await openJob(created.id);
    }, "Không tạo được phiên huấn luyện.");

  const uploadFiles = (files: FileList | null) => {
    if (!(job && files && files.length)) {
      return;
    }
    const list = Array.from(files);
    run(async () => {
      const prepared: { blob: Blob; name: string }[] = [];
      for (const f of list) {
        const lower = f.name.toLowerCase();
        if (SERVER_FORMATS.some((ext) => lower.endsWith(ext))) {
          prepared.push({ blob: f, name: f.name });
        } else {
          prepared.push({
            blob: await decodeToWav(f),
            name: `${f.name.replace(/\.[^.]+$/, "")}.wav`,
          });
        }
      }
      setJob(await trainingApi.addAudio(apiUrl, job.id, prepared));
    }, "Không gửi được file âm thanh.");
  };

  const flushRecording = useCallback(
    async (final: boolean) => {
      const rec = recRef.current;
      if (!(rec && job) || rec.samples === 0) {
        return;
      }
      const all = new Float32Array(rec.samples);
      let off = 0;
      for (const b of rec.buffers) {
        all.set(b, off);
        off += b.length;
      }
      rec.buffers = [];
      rec.samples = 0;
      rec.part += 1;
      const blob = encodeWav(all, rec.ctx.sampleRate);
      const name = `thu-am-phan-${rec.part}.wav`;
      try {
        const updated = await trainingApi.addAudio(apiUrl, job.id, [
          { blob, name },
        ]);
        if (final) {
          setJob(updated);
        }
      } catch (err) {
        setError(
          errorText(
            err,
            "Không gửi được phần ghi âm. Chờ việc tách câu trước xong rồi thử lại."
          )
        );
      }
    },
    [apiUrl, job]
  );

  const startRecording = async () => {
    if (!job) {
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          autoGainControl: false,
          channelCount: 1,
          echoCancellation: false,
          noiseSuppression: false,
        },
      });
      const ctx = new AudioContext();
      const src = ctx.createMediaStreamSource(stream);
      const node = ctx.createScriptProcessor(4096, 1, 1);
      recRef.current = { ctx, node, stream, buffers: [], samples: 0, part: 0 };
      node.onaudioprocess = (e) => {
        const rec = recRef.current;
        if (!rec) {
          return;
        }
        const data = new Float32Array(e.inputBuffer.getChannelData(0));
        rec.buffers.push(data);
        rec.samples += data.length;
      };
      src.connect(node);
      node.connect(ctx.destination);
      setRecording(true);
      setRecSeconds(0);
      setError(null);
    } catch (err) {
      setError(
        `Không mở được micro: ${errorText(err, String(err))}. Hãy cho phép ứng dụng dùng micro.`
      );
    }
  };

  const stopRecording = useCallback(async () => {
    const rec = recRef.current;
    if (!rec) {
      return;
    }
    rec.node.disconnect();
    for (const t of rec.stream.getTracks()) {
      t.stop();
    }
    setRecording(false);
    await flushRecording(true);
    rec.ctx.close().catch(() => undefined);
    recRef.current = null;
  }, [flushRecording]);

  // Đồng hồ + gửi từng phần 60 giây. Phần giữa chừng chỉ gửi khi máy chủ rảnh
  // (đang tách câu phần trước thì giữ lại, gộp vào lần sau).
  useEffect(() => {
    if (!recording) {
      return;
    }
    const timer = setInterval(() => {
      setRecSeconds((s) => s + 1);
      const rec = recRef.current;
      if (
        rec &&
        rec.samples >= RECORD_CHUNK_SECONDS * rec.ctx.sampleRate &&
        !job?.running
      ) {
        flushRecording(false);
      }
    }, 1000);
    return () => clearInterval(timer);
  }, [recording, flushRecording, job?.running]);

  useEffect(() => {
    if (!isActive && recording) {
      stopRecording();
    }
  }, [isActive, recording, stopRecording]);

  const patchClip = async (
    clip: TrainingClip,
    body: { include?: boolean; text?: string }
  ) => {
    if (!job) {
      return;
    }
    try {
      const { clip: updated } = await trainingApi.patchClip(
        apiUrl,
        job.id,
        clip.id,
        body
      );
      setJob((prev) =>
        prev
          ? {
              ...prev,
              clips: prev.clips?.map((c) =>
                c.id === updated.id ? updated : c
              ),
            }
          : prev
      );
    } catch (err) {
      setError(errorText(err, "Không lưu được thay đổi."));
    }
  };

  const useTrainedVoice = () =>
    run(async () => {
      if (!job) {
        return;
      }
      setUsingModel(true);
      try {
        const model = `trained:${job.id}`;
        await switchModel(apiUrl, model);
        onModelSwitched(model);
      } finally {
        setUsingModel(false);
      }
    }, "Không nạp được giọng đã huấn luyện.");

  const s = job?.summary;
  const minutes = s?.minutes_included ?? 0;
  const recommended = env?.recommended_minutes ?? 10;
  const clips = job?.clips ?? [];
  const pageClips = clips.slice(
    page * CLIPS_PER_PAGE,
    (page + 1) * CLIPS_PER_PAGE
  );
  const pages = Math.max(1, Math.ceil(clips.length / CLIPS_PER_PAGE));
  const canTrain =
    !!env?.ready &&
    !!s &&
    s.clips_transcribed >= 10 &&
    minutes >= (env?.min_minutes ?? 2) &&
    !running;

  return (
    <div className="studio-tab-grid fade-in-50 animate-in duration-300">
      {/* Cột trái: giới thiệu, môi trường, danh sách phiên */}
      <div className="studio-span-5 space-y-3">
        <div className="studio-tab-card space-y-2 rounded-[14px] border border-border bg-card p-4 shadow-sm">
          <div className="flex items-center gap-2 border-border/60 border-b pb-2.5">
            <Brain className="h-4 w-4 text-brand-500" />
            <h3 className="font-bold text-foreground text-sm">
              Huấn luyện giọng chuyên sâu
            </h3>
          </div>
          <p className="text-[12px] text-muted-foreground leading-relaxed">
            Dạy riêng mô hình đọc bằng giọng của bạn (LoRA). Càng nhiều giọng
            nói sạch càng giống: tối thiểu {env?.min_minutes ?? 2} phút, nên{" "}
            {recommended}–30 phút, không giới hạn tối đa. App tự tách câu, tự
            nhận dạng chữ (bạn nghe lại và sửa), rồi huấn luyện trên GPU.
          </p>
          {env && (
            <div
              className={`flex items-start gap-2 rounded-lg border px-3 py-2 text-[12px] ${env.ready ? "border-emerald-500/30 bg-emerald-500/5 text-emerald-700 dark:text-emerald-300" : "border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-300"}`}
            >
              <Cpu className="mt-0.5 h-3.5 w-3.5 shrink-0" />
              <span className="flex-1">
                {env.ready
                  ? `Sẵn sàng: ${env.gpu_name} (${env.vram_gb} GB).`
                  : env.reason}
              </span>
              {env.torch && env.cuda && !env.peft && (
                <button
                  className="shrink-0 rounded-md bg-amber-600 px-2 py-0.5 font-semibold text-white disabled:opacity-50"
                  disabled={busy}
                  onClick={() =>
                    run(
                      async () => setEnv(await trainingApi.installEnv(apiUrl)),
                      "Không cài được thư viện huấn luyện."
                    )
                  }
                  type="button"
                >
                  {busy ? "Đang cài…" : "Cài thư viện huấn luyện"}
                </button>
              )}
            </div>
          )}
        </div>

        <div className="studio-tab-card space-y-2.5 rounded-[14px] border border-border bg-card p-4 shadow-sm">
          <h3 className="font-bold text-foreground text-sm">Tạo giọng mới</h3>
          <input
            aria-label="Tên giọng huấn luyện"
            className="w-full rounded-lg border border-border/80 bg-background px-2.5 py-1.5 text-xs outline-none focus:border-brand-500"
            onChange={(e) => setNewName(e.target.value)}
            value={newName}
          />
          <label className="flex cursor-pointer items-start gap-2 rounded-lg border border-brand-500/20 bg-brand-500/5 px-3 py-2 text-brand-800 text-xs leading-relaxed dark:text-brand-200">
            <input
              checked={agreed}
              className="mt-0.5 h-4 w-4 shrink-0 accent-brand-600"
              disabled={!consent?.rights_statement}
              onChange={(e) => setAgreed(e.target.checked)}
              type="checkbox"
            />
            <span>{consent?.rights_statement}</span>
          </label>
          <button
            className="studio-primary flex w-full items-center justify-center gap-2 rounded-lg bg-brand-600 px-4 py-2 font-semibold text-white text-xs disabled:opacity-50"
            disabled={busy || !agreed || !newName.trim()}
            onClick={createJob}
            type="button"
          >
            <Plus className="h-4 w-4" /> Tạo phiên huấn luyện
          </button>
        </div>

        {jobs.length > 0 && (
          <div className="studio-tab-card space-y-1.5 rounded-[14px] border border-border bg-card p-4 shadow-sm">
            <h3 className="font-bold text-foreground text-sm">
              Các giọng đã tạo
            </h3>
            {jobs.map((j) => (
              <button
                className={`flex w-full items-center gap-2 rounded-lg border px-3 py-2 text-left text-xs ${job?.id === j.id ? "border-brand-500 bg-brand-500/10" : "border-border bg-card hover:bg-secondary/50"}`}
                key={j.id}
                onClick={() => openJob(j.id)}
                type="button"
              >
                <span className="flex-1 font-semibold text-foreground">
                  {j.name}
                </span>
                <span className="text-muted-foreground">
                  {j.summary.minutes_included.toFixed(1)} phút ·{" "}
                  {STATUS_TEXT[j.status]}
                </span>
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Cột phải: phiên đang mở */}
      <div className="studio-span-7 space-y-3">
        {error && (
          <div
            className="flex items-center gap-2 rounded-lg border border-rose-500/20 bg-rose-500/10 px-3 py-2 text-rose-600 text-xs dark:text-rose-400"
            role="alert"
          >
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span className="flex-1">{error}</span>
            <button
              aria-label="Đóng thông báo lỗi"
              onClick={() => setError(null)}
              type="button"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}
        {!job && (
          <div className="studio-tab-card rounded-[14px] border border-border bg-card p-6 text-center text-muted-foreground text-xs shadow-sm">
            Tạo phiên mới hoặc chọn một giọng ở cột trái.
          </div>
        )}
        {job && (
          <>
            <div className="studio-tab-card space-y-2.5 rounded-[14px] border border-border bg-card p-4 shadow-sm">
              <div className="flex items-center gap-2 border-border/60 border-b pb-2.5">
                <h3 className="flex-1 font-bold text-foreground text-sm">
                  {job.name}{" "}
                  <span className="font-normal text-muted-foreground text-xs">
                    · {STATUS_TEXT[job.status]}
                  </span>
                </h3>
                {confirmDelete && (
                  <span className="text-[11px] text-rose-600">
                    Xoá hẳn mọi câu đã thu và mô hình? Không khôi phục được.
                  </span>
                )}
                <button
                  aria-label={
                    confirmDelete
                      ? "Bấm lần nữa để xoá hẳn phiên huấn luyện"
                      : "Xoá phiên huấn luyện"
                  }
                  className={`flex items-center gap-1 rounded-md border p-1.5 text-xs disabled:opacity-40 ${confirmDelete ? "border-rose-500 bg-rose-500 px-2 font-semibold text-white" : "border-border text-muted-foreground hover:text-rose-600"}`}
                  disabled={running || busy}
                  onClick={() => {
                    if (!confirmDelete) {
                      setConfirmDelete(true);
                      return;
                    }
                    run(async () => {
                      await trainingApi.remove(apiUrl, job.id);
                      setJob(null);
                      await refreshJobs();
                    }, "Không xoá được.");
                  }}
                  type="button"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  {confirmDelete && "Xoá hẳn"}
                </button>
              </div>

              {/* Tiến độ dữ liệu */}
              <div className="space-y-1">
                <div className="flex justify-between text-[12px]">
                  <span className="text-foreground">
                    <strong>{minutes.toFixed(1)} phút</strong> giọng nói ·{" "}
                    {s?.clips_included}/{s?.clips_total} câu được dùng ·{" "}
                    {s?.clips_transcribed} câu có chữ
                  </span>
                  <span className="text-muted-foreground">
                    nên ≥ {recommended} phút
                  </span>
                </div>
                <div className="h-1.5 overflow-hidden rounded-full bg-secondary">
                  <div
                    className={`h-full ${minutes >= recommended ? "bg-emerald-500" : "bg-brand-500"}`}
                    style={{ width: `${Math.min(100, (minutes / 30) * 100)}%` }}
                  />
                </div>
              </div>

              {job.progress && running && (
                <div className="space-y-1 rounded-lg border border-brand-500/30 bg-brand-500/5 px-3 py-2 text-[12px]">
                  <div className="flex items-center gap-2">
                    <span className="flex-1 text-foreground">
                      {job.progress.message}
                    </span>
                    <button
                      className="rounded-md border border-border bg-card px-2 py-0.5 font-semibold"
                      onClick={() => trainingApi.cancel(apiUrl, job.id)}
                      type="button"
                    >
                      Huỷ
                    </button>
                  </div>
                  {job.progress.total > 0 && (
                    <div className="h-1.5 overflow-hidden rounded-full bg-secondary">
                      <div
                        className="h-full bg-brand-500"
                        style={{
                          width: `${Math.min(100, (job.progress.done / job.progress.total) * 100)}%`,
                        }}
                      />
                    </div>
                  )}
                </div>
              )}
              {job.status === "failed" && job.error && (
                <p className="text-[12px] text-rose-600">Lỗi: {job.error}</p>
              )}
            </div>

            {/* Bước 1: thêm âm thanh */}
            <div className="studio-tab-card space-y-2.5 rounded-[14px] border border-border bg-card p-4 shadow-sm">
              <h3 className="font-bold text-foreground text-sm">
                1. Thêm giọng nói (không giới hạn thời lượng)
              </h3>
              <div className="flex gap-2">
                {recording ? (
                  <button
                    className="flex flex-1 animate-pulse items-center justify-center gap-2 rounded-lg bg-slate-800 px-3 py-2 font-semibold text-white text-xs"
                    onClick={stopRecording}
                    type="button"
                  >
                    <Square className="h-3.5 w-3.5 fill-white" /> Dừng thu ·{" "}
                    {mmss(recSeconds)}
                  </button>
                ) : (
                  <button
                    className="flex flex-1 items-center justify-center gap-2 rounded-lg bg-rose-500 px-3 py-2 font-semibold text-white text-xs disabled:opacity-50"
                    disabled={busy || running}
                    onClick={startRecording}
                    type="button"
                  >
                    <Mic className="h-3.5 w-3.5" /> Thu micro
                  </button>
                )}
                <input
                  accept={ACCEPT}
                  aria-label="Chọn file âm thanh để huấn luyện"
                  className="hidden"
                  multiple
                  onChange={(e) => {
                    uploadFiles(e.target.files);
                    e.target.value = "";
                  }}
                  ref={fileRef}
                  type="file"
                />
                <button
                  className="flex flex-1 items-center justify-center gap-2 rounded-lg border border-border bg-card px-3 py-2 font-semibold text-foreground text-xs disabled:opacity-50"
                  disabled={busy || running || recording}
                  onClick={() => fileRef.current?.click()}
                  type="button"
                >
                  <FileUp className="h-3.5 w-3.5" /> Nhập file (nhiều file)
                </button>
              </div>
              {recording && (
                <div className="space-y-1 rounded-lg border border-border/60 bg-secondary/30 px-3 py-2">
                  <div className="flex items-center gap-2 text-[12px] text-muted-foreground">
                    <span className="flex-1">
                      Gợi ý đọc · câu {scriptIndex + 1}/{READING_SCRIPT.length}{" "}
                      (đọc hết thì đọc tiếp sách, báo, kịch bản bất kỳ)
                    </span>
                    <button
                      className="rounded-md border border-border bg-card px-2 py-0.5"
                      onClick={() =>
                        setScriptIndex((i) => (i + 1) % READING_SCRIPT.length)
                      }
                      type="button"
                    >
                      Câu tiếp
                    </button>
                  </div>
                  <p className="font-semibold text-foreground text-sm">
                    “{READING_SCRIPT[scriptIndex]}”
                  </p>
                </div>
              )}
              <p className="text-[12px] text-muted-foreground">
                Một người nói, nơi yên tĩnh, không nhạc nền. Nhận podcast, ghi
                âm bài giảng, livestream… dài bao lâu cũng được (WAV, MP3, FLAC,
                OGG, M4A). Bản thu micro được gửi từng phần 60 giây.
              </p>
            </div>

            {/* Bước 2: nhận dạng chữ + duyệt câu */}
            <div className="studio-tab-card space-y-2.5 rounded-[14px] border border-border bg-card p-4 shadow-sm">
              <div className="flex items-center gap-2">
                <h3 className="flex-1 font-bold text-foreground text-sm">
                  2. Nhận dạng chữ và nghe lại
                </h3>
                <button
                  className="flex items-center gap-1.5 rounded-lg bg-brand-600 px-3 py-1.5 font-semibold text-white text-xs disabled:opacity-50"
                  disabled={
                    busy ||
                    running ||
                    !env?.cuda ||
                    (s?.clips_included ?? 0) === (s?.clips_transcribed ?? 0)
                  }
                  onClick={() =>
                    run(
                      async () =>
                        setJob(await trainingApi.transcribe(apiUrl, job.id)),
                      "Không bắt đầu được nhận dạng chữ."
                    )
                  }
                  type="button"
                >
                  <Wand2 className="h-3.5 w-3.5" /> Nhận dạng chữ tự động
                </button>
              </div>
              <p className="text-[12px] text-muted-foreground">
                Chữ phải khớp đúng lời nói. Nghe lại vài câu và sửa chỗ sai; bỏ
                tích những câu lẫn tiếng người khác, nhạc hoặc ồn.
              </p>
              {clips.length > 0 && (
                <div className="max-h-[480px] space-y-1.5 overflow-y-auto pr-1">
                  {pageClips.map((c) => (
                    <ClipRow
                      apiUrl={apiUrl}
                      clip={c}
                      disabled={running}
                      jobId={job.id}
                      key={c.id}
                      onPatch={(body) => patchClip(c, body)}
                    />
                  ))}
                </div>
              )}
              {pages > 1 && (
                <div className="flex items-center justify-center gap-2 text-[12px]">
                  <button
                    className="rounded-md border border-border px-2 py-0.5 disabled:opacity-40"
                    disabled={page === 0}
                    onClick={() => setPage((p) => p - 1)}
                    type="button"
                  >
                    Trước
                  </button>
                  <span>
                    Trang {page + 1}/{pages}
                  </span>
                  <button
                    className="rounded-md border border-border px-2 py-0.5 disabled:opacity-40"
                    disabled={page >= pages - 1}
                    onClick={() => setPage((p) => p + 1)}
                    type="button"
                  >
                    Sau
                  </button>
                </div>
              )}
            </div>

            {/* Bước 3: huấn luyện */}
            <div className="studio-tab-card space-y-2.5 rounded-[14px] border border-border bg-card p-4 shadow-sm">
              <h3 className="font-bold text-foreground text-sm">
                3. Huấn luyện
              </h3>
              <div className="flex items-center gap-2 text-xs">
                <label htmlFor="train-strength">Mức luyện</label>
                <select
                  className="rounded-lg border border-border bg-background px-2 py-1"
                  id="train-strength"
                  onChange={(e) => setStrength(Number(e.target.value))}
                  value={strength}
                >
                  <option value={1}>Tự động (khuyên dùng)</option>
                  <option value={0.5}>Nhanh (bằng nửa thời gian)</option>
                  <option value={2}>Kỹ (gấp đôi thời gian)</option>
                </select>
                <button
                  className="studio-primary ml-auto flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-brand-500 to-teal-600 px-4 py-1.5 font-bold text-white text-xs disabled:opacity-50"
                  disabled={!canTrain || busy}
                  onClick={() =>
                    run(
                      async () =>
                        setJob(
                          await trainingApi.train(apiUrl, job.id, strength)
                        ),
                      "Không bắt đầu được huấn luyện."
                    )
                  }
                  type="button"
                >
                  <Brain className="h-3.5 w-3.5" />
                  {job.status === "done"
                    ? "Huấn luyện lại"
                    : "Bắt đầu huấn luyện"}
                </button>
              </div>
              <p className="text-[12px] text-muted-foreground">
                Cần GPU NVIDIA khoảng 6 GB. Khoảng 10–30 phút dữ liệu thường mất
                20–60 phút trên RTX 3060; có thể dùng app bình thường trong lúc
                chờ. Lần đầu app tải thêm trọng số mô hình gốc.
              </p>
              {job.status === "done" && (
                <div className="space-y-1.5 rounded-lg border border-emerald-500/30 bg-emerald-500/5 px-3 py-2 text-[12px]">
                  <p className="flex items-center gap-1.5 font-semibold text-emerald-700 dark:text-emerald-300">
                    <CheckCircle2 className="h-4 w-4" /> Đã huấn luyện xong từ{" "}
                    {job.metrics?.minutes} phút dữ liệu ({job.metrics?.rows}{" "}
                    câu, {job.metrics?.steps} bước).
                  </p>
                  <p className="text-muted-foreground">
                    Giọng nằm trong Cài đặt → Mô hình với tên “Giọng huấn luyện:{" "}
                    {job.name}”. Khi dùng, chọn giọng “{job.name}”.
                  </p>
                  <button
                    className="flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 font-semibold text-white text-xs disabled:opacity-50"
                    disabled={usingModel || busy}
                    onClick={useTrainedVoice}
                    type="button"
                  >
                    <Play className="h-3.5 w-3.5" />
                    {usingModel ? "Đang nạp lên GPU…" : "Dùng giọng này ngay"}
                  </button>
                </div>
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
};

const ClipRow: React.FC<{
  apiUrl: string;
  clip: TrainingClip;
  disabled: boolean;
  jobId: string;
  onPatch: (body: { include?: boolean; text?: string }) => void;
}> = ({ apiUrl, clip, disabled, jobId, onPatch }) => {
  const [text, setText] = useState(clip.text);
  useEffect(() => setText(clip.text), [clip.text]);
  return (
    <div
      className={`space-y-1 rounded-lg border px-2.5 py-1.5 ${clip.include ? "border-border bg-card" : "border-border/50 bg-secondary/30 opacity-70"}`}
    >
      <div className="flex items-center gap-2 text-[11px] text-muted-foreground">
        <input
          aria-label={`Dùng câu ${clip.id}`}
          checked={clip.include}
          className="h-3.5 w-3.5 accent-brand-600"
          disabled={disabled}
          onChange={(e) => onPatch({ include: e.target.checked })}
          type="checkbox"
        />
        <span className="font-mono">{clip.duration.toFixed(1)}s</span>
        <span className="truncate">
          {clip.source} · {mmss(clip.start)}
        </span>
        {clip.notes.length > 0 && (
          <span className="text-amber-600">({clip.notes.join(", ")})</span>
        )}
        {/* biome-ignore lint/a11y/useMediaCaption: lời của câu nằm ngay ô chữ bên dưới */}
        <audio
          className="ml-auto h-7 w-44"
          controls
          preload="none"
          src={trainingApi.clipUrl(apiUrl, jobId, clip.id)}
        />
      </div>
      <input
        aria-label={`Lời của câu ${clip.id}`}
        className="w-full rounded-md border border-border/70 bg-background px-2 py-1 text-[13px] text-foreground outline-none focus:border-brand-500"
        disabled={disabled}
        onBlur={() => {
          if (text.trim() !== clip.text) {
            onPatch({ text });
          }
        }}
        onChange={(e) => setText(e.target.value)}
        placeholder="Chưa có chữ - bấm Nhận dạng chữ tự động hoặc gõ lời câu này"
        value={text}
      />
    </div>
  );
};
