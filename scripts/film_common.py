#!/usr/bin/env python3
"""生产模块共用工具：常量、ffprobe、网格计算、QC 调用、产物元数据。

三个模块（生成 / 画面质检修复 / 缩放裁剪）通过 out/film_<tag>_work/meta.json
共享产物路径，网页端只需要一个 tag 就能把模块串起来。
"""
import json
import hashlib
import math
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "out")
FPS = 24
TARGET_W, TARGET_H = 1080, 1920
# 窗口化实测：768x1344 全片 3286 帧 62 min -> 1.13 s/帧，其余按像素线性折算
SEC_PER_FRAME_768 = 1.13
BASE_PX = 768 * 1344
# 分段生成的最小段长：5 帧 = 17*0+5（tela/VAE 允许的最小合法输出）
# 注意：这是模型网格允许的最小值；旧 make_video 出于观感把下限设成了 22 帧。
MIN_SEG_FRAMES = 5
SELFLIFT_DEFAULT_SCALE = 1.5
# 窗口化渲染参数（生成模块写入 meta，质检据此定位真实接缝）
WINDOW_FRAMES = 124
WINDOW_OVERLAP = 22
WINDOW_STRIDE = WINDOW_FRAMES - WINDOW_OVERLAP


TRACE_CMD = os.environ.get("FILM_TRACE_CMD", "").strip().lower() in ("1", "true", "yes", "on")
QC_STATUS_ZH = {"PASS": "通过", "WARN": "警告", "FAIL": "不通过",
                "SKIP": "跳过", "NEED FIX": "需要修复"}


def fmt_duration(seconds):
    """把秒数转成中文易读的耗时。"""
    seconds = max(0, int(round(float(seconds or 0))))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h} 小时 {m} 分 {s:02d} 秒"
    if m:
        return f"{m} 分 {s:02d} 秒"
    return f"{s} 秒"


def log_info(msg):
    """过程日志的摘要行（带缩进与中点，便于网页阅读）。"""
    print(f"  · {msg}", flush=True)


def log_detail(msg):
    """过程日志的细节行。"""
    print(f"      - {msg}", flush=True)


def qc_status_zh(status):
    return QC_STATUS_ZH.get(status, str(status or "未知"))


def qc_checks_text(qc):
    """把 qc_video 的 checks 字典概括为中文一行。"""
    checks = (qc or {}).get("checks") or {}
    labels = (("brightness", "亮度"), ("color", "颜色"), ("seams", "接缝"),
              ("sharpness", "锐度"), ("freeze", "冻结"), ("flash", "闪帧"),
              ("flicker", "闪烁"), ("audio", "音频"), ("audio_source", "源音频"))
    return "；".join(f"{label}{qc_status_zh(checks.get(key))}"
                    for key, label in labels if key in checks)


def sh(cmd, **kw):
    argv = [str(c) for c in cmd]
    shown = " ".join(os.path.basename(c) if i == 0 else c
                     for i, c in enumerate(argv))
    if TRACE_CMD:
        print("  $", shown, flush=True)
    r = subprocess.run(argv, **kw)
    if r.returncode != 0:
        if len(shown) > 700:
            shown = shown[:700] + " …"
        print(f"  ！外部命令失败（退出码 {r.returncode}）：{shown}", flush=True)
    return r


def run_with_heartbeat(cmd, *, label, env=None, every=30.0):
    """运行子进程并继承 stdout/stderr；长时间无新日志时定期打印中文心跳。"""
    argv = [str(c) for c in cmd]
    if TRACE_CMD:
        print("  $", " ".join(argv), flush=True)
    proc = subprocess.Popen(argv, env=env)
    t0 = time.time()
    while True:
        try:
            return proc.wait(timeout=every)
        except subprocess.TimeoutExpired:
            print(f"  … {label}仍在进行（已等待 {fmt_duration(time.time() - t0)}）",
                  flush=True)


def ffprobe_duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "csv=p=0", path], check=True, stdout=subprocess.PIPE)
    return float(r.stdout.decode().strip())


def ffprobe_wh(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream=width,height", "-of", "csv=p=0", path],
                       check=True, stdout=subprocess.PIPE)
    w, h = r.stdout.decode().strip().split(",")
    return int(w), int(h)


def grid_frames(duration):
    """官方网格：ceil(时长*24/17) 块 * 17 + 5 尾帧。"""
    return math.ceil(duration * FPS / 17) * 17 + 5


def tail_frames(frames):
    """从给定帧数向上补齐到最小的 5+17k（k>=0，即最小 5 帧）。"""
    frames = max(int(frames), 1)
    chunks = max(0, math.ceil((frames - 5) / 17))
    return chunks * 17 + 5


def normalize_selflift_scale(value):
    """把放大倍率限制在 1~2 并按 0.1 步进取整。"""
    value = min(2.0, max(1.0, float(value)))
    return math.floor(value * 10.0 + 0.5) / 10.0


def round_to_32(value):
    """与 tela 的 round_to_32 一致：就近取 32 的倍数（平局取偶）。"""
    return max(32, int(round(float(value) / 32.0)) * 32)


def selflift_target_size(size, scale):
    """按底段尺寸和放大倍率计算合法的放大目标（宽高均为 32 的倍数）。"""
    sw, sh_ = (int(x) for x in size.lower().split("x"))
    s = normalize_selflift_scale(scale)
    return round_to_32(sw * s), round_to_32(sh_ * s)


def _nearest_grid_frame(desired, residue, lo, hi):
    """在 [lo, hi] 内找距 desired 最近的、帧数 ≡ residue (mod 17) 的帧。"""
    first = lo + ((residue - lo) % 17)
    if first > hi:
        return None
    last = hi - ((hi - residue) % 17)
    if desired <= first:
        return first
    if desired >= last:
        return last
    lower = desired - ((desired - residue) % 17)
    upper = lower + 17
    return lower if desired - lower <= upper - desired else upper


def plan_timeline(duration, times):
    """把用户打点位置吸附到模型合规的切点，并给出分段帧数。

    每段帧数必须是 5+17k（k>=0，最小 5 帧）；从起点累加 i 段后，
    第 i 个切点帧数必然 ≡ 5*i (mod 17)。因此第 i 个打点只落在
    frame ≡ 5*i (mod 17) 的合规位置上，取离期望时间最近的一个。
    尾段从最后一个切点到音频末尾，向上取最小的 5+17k 帧（不足部分补静音）。
    返回 None 表示当前打点数量/位置在音频长度内放不下。
    """
    duration = float(duration)
    end_frame = max(1, math.ceil(duration * FPS))
    times = sorted(float(t) for t in times)
    if any(t < 0 for t in times):
        return None
    n = len(times)
    frames = []
    prev = 0
    for i, t in enumerate(times, 1):
        remaining_after = n - i
        lo = prev + MIN_SEG_FRAMES
        # 后面每个打点 + 最后一段都至少需要 MIN_SEG_FRAMES
        hi = end_frame - MIN_SEG_FRAMES * (remaining_after + 1)
        if lo > hi:
            return None
        f = _nearest_grid_frame(int(round(t * FPS)), (5 * i) % 17, lo, hi)
        if f is None:
            return None
        frames.append(f)
        prev = f

    segments = []
    prev = 0
    for f in frames:
        segments.append({"start_frame": prev, "frames": f - prev,
                         "start": prev / FPS, "duration": (f - prev) / FPS})
        prev = f
    last_len = tail_frames(end_frame - prev)
    segments.append({"start_frame": prev, "frames": last_len,
                     "start": prev / FPS, "duration": last_len / FPS})
    total = prev + last_len
    return {
        "duration": duration,
        "end_frame": end_frame,
        "marker_frames": frames,
        "markers": [{"frame": f, "time": f / FPS} for f in frames],
        "segments": segments,
        "total_frames": total,
        "total_duration": total / FPS,
    }


def first_end_index(markers):
    """返回第一个勾选“结束”的打点下标；没有则返回 None。

    markers 需按时间排序。多个打点同时带 end 标记时，取时间上最早的那个，
    后面的全部不生成。
    """
    for i, m in enumerate(markers):
        if m.get("end"):
            return i
    return None


def first_start_index(markers):
    """返回第一个勾选“开始”的打点下标；没有则返回 None。

    markers 需按时间排序。UI 保证只有一个开始点；手写 timeline 时取最早的那个。
    """
    for i, m in enumerate(markers):
        if m.get("start"):
            return i
    return None


def effective_segments(plan, end_idx=None, start_idx=None):
    """按开始/结束打点截取有效分段并平移时间，返回 (segments, total_frames)。

    start_idx / end_idx 是打点在 markers 里的 0 基下标。开始点之前的段不参与；
    结束点本身就是最后一个片段的右边界，所以只取到 segments[end_idx+1] 为止。
    返回的分段以有效起点为 0，start_frame / start 均已减去起点偏移，供音频裁剪与
    后续逐段渲染直接使用。
    """
    all_segs = plan.get("segments") or []
    if start_idx is not None and end_idx is not None and start_idx >= end_idx:
        return [], 0
    first = start_idx + 1 if start_idx is not None else 0
    end_excl = end_idx + 1 if end_idx is not None else len(all_segs)
    if first < 0 or end_excl > len(all_segs) or first >= end_excl:
        return [], 0
    base = int(all_segs[first].get("start_frame") or 0)
    segs = []
    for s in all_segs[first:end_excl]:
        out = dict(s)
        out["start_frame"] = int(s.get("start_frame") or 0) - base
        out["start"] = out["start_frame"] / FPS
        segs.append(out)
    return segs, sum(s["frames"] for s in segs)


def normalize_tag(name):
    """与 make_film 原有规则一致：只保留 ASCII 字母数字、下划线和连字符。"""
    tag = "".join(c if c.isascii() and (c.isalnum() or c in "_-") else "_"
                  for c in name)[:40]
    return tag or "film"


def tag_from_video(path):
    """从视频路径推断 tag：优先识别 out/film_<tag>_work/ 下的文件。"""
    parent = os.path.basename(os.path.dirname(os.path.abspath(path)))
    if parent.startswith("film_") and parent.endswith("_work"):
        return parent[len("film_"):-len("_work")] or "film"
    return normalize_tag(os.path.splitext(os.path.basename(path))[0])


def work_dir(tag):
    return os.path.join(OUT, f"film_{tag}_work")


def ensure_work(tag):
    d = work_dir(tag)
    os.makedirs(d, exist_ok=True)
    return d


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


# 生成任务的过程文件：续跑复用 windows/；重新开始从这些目录与派生音频重来。
GENERATE_PROCESS_DIRS = ("frames", "segments", "windows")
GENERATE_PROCESS_FILES = ("audio_full.wav", "probe.wav", "ref.png")


def clean_generate_process(work):
    """清理生成过程文件，保留 master.mp4、meta.json 及非生成模块产物。"""
    removed = []
    for name in GENERATE_PROCESS_DIRS:
        p = os.path.join(work, name)
        if os.path.isdir(p):
            shutil.rmtree(p)
            removed.append(p)
    for name in GENERATE_PROCESS_FILES:
        p = os.path.join(work, name)
        if os.path.isfile(p):
            os.remove(p)
            removed.append(p)
    return removed


def meta_path(tag):
    return os.path.join(work_dir(tag), "meta.json")


def load_meta(tag):
    try:
        with open(meta_path(tag), "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def save_meta(tag, meta):
    os.makedirs(work_dir(tag), exist_ok=True)
    meta = dict(meta)
    meta["tag"] = tag
    meta["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    tmp = meta_path(tag) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, meta_path(tag))


def update_meta(tag, **fields):
    """更新 meta；artifacts/inputs 等 dict 字段按 key 合并，其余字段直接覆盖。"""
    meta = load_meta(tag)
    for k, v in fields.items():
        if isinstance(v, dict) and isinstance(meta.get(k), dict):
            meta[k].update(v)
        else:
            meta[k] = v
    save_meta(tag, meta)
    return meta


def resolve_meta_video(meta, keys):
    """按优先级从 meta.artifacts 中取一个存在的视频路径。"""
    arts = meta.get("artifacts") or {}
    for key in keys:
        p = arts.get(key)
        if p and os.path.isfile(p):
            return p, key
    return "", ""


def build_render_seams(segments, windowed=True):
    """根据分段列表和窗口化模式推算接缝起始帧（回退用，新产物直接存 meta）。"""
    seams = set()
    for i, seg in enumerate(segments or []):
        start = int((seg or {}).get("start_frame") or 0)
        if i > 0:
            seams.add(start)
        if windowed:
            frames = int((seg or {}).get("frames") or 0)
            k = WINDOW_STRIDE
            while k < frames:
                seams.add(start + k)
                k += WINDOW_STRIDE
    return sorted(s for s in seams if s > 0)


def artifact_key(meta, path):
    """返回 path 在 meta.artifacts 中对应的键；没有则返回空串。"""
    try:
        ap = os.path.normcase(os.path.abspath(path))
    except (TypeError, ValueError):
        return ""
    arts = meta.get("artifacts") or {}
    order = [k for k in ("master", "probe", "qc_video", "final") if k in arts]
    order += [k for k in arts if k not in order]
    for key in order:
        p = arts.get(key)
        if p:
            try:
                if os.path.normcase(os.path.abspath(str(p))) == ap:
                    return key
            except (TypeError, ValueError):
                continue
    return ""


def artifact_chain_key(meta, artifact):
    """沿 qc.source / delivery.source 回溯，返回产物最初的来源键。"""
    key = artifact
    seen = set()
    while key in ("qc_video", "final") and key not in seen:
        seen.add(key)
        section = meta.get("qc") if key == "qc_video" else meta.get("delivery")
        src = (section or {}).get("source")
        sk = artifact_key(meta, src) if src else ""
        if not sk or sk == key:
            break
        key = sk
    return key


def seams_from_meta(meta, artifact="", total_frames=None):
    """读取生成时写入的接缝；旧产物按 timeline/窗口默认参数回退。"""
    key = artifact_chain_key(meta, artifact)
    renders = meta.get("renders") or {}
    entry = renders.get(key) if isinstance(renders, dict) else None
    if not isinstance(entry, dict):
        entry = {}
    render = meta.get("render") or {}
    seams = entry.get("seams")
    if not isinstance(seams, list) and key != "probe":
        seams = render.get("seams")
    if isinstance(seams, list):
        out = {int(s) for s in seams if s is not None}
    elif key == "probe":
        out = set()
    elif key not in ("master", "probe"):
        out = set()
    else:
        mode = entry.get("mode") or render.get("mode") or "window"
        segs = (meta.get("timeline") or {}).get("effective_segments") or []
        if not segs:
            n = total_frames or meta.get("frames") or 0
            segs = [{"start_frame": 0, "frames": int(n)}]
        out = set(build_render_seams(segs, windowed=(mode != "selflift")))
    if total_frames is not None:
        out = {s for s in out if 0 < s < int(total_frames)}
    return sorted(s for s in out if s > 0)


def qc_source_audio(meta, tag, video):
    """对能识别的当前 tag 产物，自动提供本次生成实际使用的音频。

    优先用工作目录里的 audio_full.wav：它已经按时间线的开始/结束点做过
    截头/截尾与补齐，成片音轨正是从它切出来的。旧产物没有该文件时回退
    到 inputs.audio（原始输入音频）。
    """
    key = artifact_chain_key(meta, artifact_key(meta, video))
    if key not in ("master", "probe"):
        return ""
    p = os.path.join(work_dir(tag), "audio_full.wav")
    if os.path.isfile(p):
        return os.path.abspath(p)
    audio = (meta.get("inputs") or {}).get("audio")
    candidates = []
    if audio:
        candidates.append(audio)
        if not os.path.isabs(audio):
            candidates.append(os.path.join(ROOT, audio))
    for p in candidates:
        if p and os.path.isfile(p):
            return os.path.abspath(p)
    return ""


def run_qc(path, seams=None, audio_ref="", stream=False):
    cmd = [sys.executable, os.path.join(HERE, "qc_video.py"), path]
    if seams is not None:
        if isinstance(seams, (list, tuple)):
            seam_arg = ",".join(str(int(s)) for s in seams)
        else:
            seam_arg = str(seams)
        cmd += ["--seams", seam_arg]
    if audio_ref:
        cmd += ["--audio-ref", audio_ref]
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    stdout_text = ""
    stderr_text = ""
    rc = 0
    if stream:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace",
                                env=env, bufsize=1)
        raw_lines = []
        for raw in proc.stdout:
            line = raw.rstrip("\n")
            raw_lines.append(line)
            if line.lstrip().startswith('{"drift":'):
                continue  # 最后一行是给程序解析的 JSON，不刷到过程日志里
            print(line, flush=True)
        rc = proc.wait()
        stdout_text = "\n".join(raw_lines)
        if rc != 0:
            print(f"  ！qc_video.py 退出码 {rc}", flush=True)
    else:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env=env)
        rc = r.returncode
        stdout_text = r.stdout or ""
        stderr_text = r.stderr or ""
    lines = [l for l in stdout_text.splitlines() if l.strip()]
    try:
        return json.loads(lines[-1]), stdout_text
    except (json.JSONDecodeError, IndexError):
        verbose = stdout_text
        if stderr_text:
            verbose += ("\n" if verbose else "") + stderr_text
        if rc:
            verbose += ("\n" if verbose else "") + f"qc_video.py 退出码: {rc}"
        return {"verdict": "UNKNOWN", "drift": 0, "seam_fail": [],
                "sharp_ratio": 0, "failures": ["qc_video.py 执行失败"],
                "warnings": []}, verbose
