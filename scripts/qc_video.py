#!/usr/bin/env python3
"""成片质检：亮度/颜色漂移、接缝、锐度、冻结、闪帧、闪烁与音频检查。

验收门槛（tela-Realita 工作台约定）：
  - 亮度慢变漂移 <= 起始值的 15%
  - 锐度末/首 >= 0.80；单调下滑时要求 >= 0.95；中段最低/中位 >= 0.65
  - 接缝亮度/结构跳变不超过全片正常帧间跳变的 p99
  - 冻结帧（几乎相同的连续帧）最长 < 12 帧（0.5s）
  - 单帧异常/闪帧没有孤立离群帧
  - 颜色白平衡 / 对比度 / 饱和度漂移在门槛内
  - 高帧间亮度/锐度起伏（闪烁）在门槛内
  - 音频有流、音画时长一致、不静音、不削波；有源音频时校验一致性与延迟

用法：
    python scripts/qc_video.py out/film_xxx_work/master.mp4
    python scripts/qc_video.py out/film_xxx_work/master.mp4 --audio-ref refs/talk.wav
    python scripts/qc_video.py out/film_xxx_work/master.mp4 --seams 102,158,260

兼容说明：保留旧的 drift / seam_fail / sharp_ratio / verdict 字段，新增检查结果
放在各自字段中；任何一项 FAIL 则总判定为 NEED FIX，WARN 只提示不改变总判定。
"""
import argparse
import json
import math
import os
import re
import subprocess
from fractions import Fraction

import numpy as np

FPS_FALLBACK = 24.0
GRAY_W, GRAY_H = 128, 224
RGB_W, RGB_H = 64, 112
SHARP_SAMPLES = 17


def _status_text(status):
    return {"PASS": "PASS（通过）", "WARN": "WARN（警告）",
            "FAIL": "FAIL（不通过）", "SKIP": "SKIP（跳过）"}.get(status, str(status))

# 亮度/接缝（沿用原有门槛）
BRIGHT_DRIFT_GATE = 0.15
SEAM_CONTENT_FLOOR = 1.0

# 颜色/对比度
WB_WARN, WB_FAIL = 0.04, 0.08
CONTRAST_WARN, CONTRAST_FAIL = 0.10, 0.20
SAT_WARN, SAT_FAIL = 0.10, 0.20

# 冻结/重复帧
FREEZE_DIFF = 0.15
FREEZE_WARN_FRAMES = 6
FREEZE_FAIL_FRAMES = 12

# 单帧异常/闪帧
FLASH_LUMA_DEV = 4.0
FLASH_LUMA_RATIO = 2.0
FLASH_FRAME_DEV = 8.0
FLASH_FRAME_RATIO = 2.0
FLASH_SPIKE_DEV = 4.0

# 锐度
SHARP_FAIL = 0.80
SHARP_DIP_WARN, SHARP_DIP_FAIL = 0.80, 0.65

# 闪烁
FLICKER_LUMA_WARN, FLICKER_LUMA_FAIL = 0.008, 0.020
FLICKER_SHARP_WARN, FLICKER_SHARP_FAIL = 0.025, 0.060
FLICKER_SHARP_RANGE_WARN, FLICKER_SHARP_RANGE_FAIL = 0.20, 0.35
FLICKER_WINDOW_SEC = 1.0

# 音频
AUDIO_SR = 48000
AUDIO_ENV_HOP = 0.02
AUDIO_ENV_WIN = 0.04
AUDIO_AV_DIFF_FAIL = 0.15
AUDIO_ALL_SILENT_DB = -60.0
AUDIO_SILENCE_DB = -55.0
AUDIO_ACTIVE_DB = -45.0
AUDIO_SILENCE_MIN_S = 0.25
AUDIO_UNEXP_SILENCE_WARN = 0.25
AUDIO_UNEXP_SILENCE_FAIL = 0.50
AUDIO_LUFS_WARN_LOW = -40.0
AUDIO_LUFS_WARN_HIGH = -8.0
AUDIO_CLIP_FAIL = 0.001
AUDIO_TP_WARN = 0.0
AUDIO_TP_FAIL = 0.5
SRC_CORR_WARN, SRC_CORR_FAIL = 0.90, 0.75
SRC_DELAY_WARN_MS, SRC_DELAY_FAIL_MS = 40.0, 100.0
SRC_RMS_WARN_DB, SRC_RMS_FAIL_DB = 1.5, 3.0


def _run(cmd):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _parse_fps(s):
    try:
        v = float(Fraction(str(s)))
        if math.isfinite(v) and v > 0:
            return v
    except (ValueError, ZeroDivisionError):
        pass
    return None


def probe_media(path):
    cmd = ["ffprobe", "-v", "error", "-show_entries",
           "stream=index,codec_type,width,height,r_frame_rate,avg_frame_rate,"
           "codec_name,sample_rate,channels:format=duration",
           "-of", "json", path]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    if r.returncode != 0:
        raise RuntimeError("ffprobe 失败: " + r.stderr.strip()[-500:])
    data = json.loads(r.stdout or "{}")
    v = next((s for s in data.get("streams") or [] if s.get("codec_type") == "video"), None)
    a = next((s for s in data.get("streams") or [] if s.get("codec_type") == "audio"), None)
    if not v:
        raise RuntimeError("文件里没有视频流")
    fps = _parse_fps(v.get("r_frame_rate")) or _parse_fps(v.get("avg_frame_rate")) or FPS_FALLBACK
    return {
        "width": int(v["width"]), "height": int(v["height"]), "fps": fps,
        "has_audio": a is not None,
        "video_codec": v.get("codec_name"),
        "audio_codec": (a or {}).get("codec_name"),
        "audio_rate": (a or {}).get("sample_rate"),
        "audio_channels": (a or {}).get("channels"),
    }


def extract_gray(path, w=GRAY_W, h=GRAY_H):
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0",
           "-vf", f"scale={w}:{h}", "-fps_mode", "passthrough", "-an",
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    r = _run(cmd)
    if r.returncode != 0 or not r.stdout or len(r.stdout) % (w * h):
        raise RuntimeError("ffmpeg 灰度缩略解码失败: " +
                           r.stderr.decode("utf-8", "replace")[-400:])
    return np.frombuffer(r.stdout, np.uint8).reshape(-1, h, w).astype(np.float32)


def extract_rgb(path, w=RGB_W, h=RGB_H):
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0",
           "-vf", f"scale={w}:{h}", "-fps_mode", "passthrough", "-an",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    r = _run(cmd)
    if r.returncode != 0 or not r.stdout or len(r.stdout) % (w * h * 3):
        raise RuntimeError("ffmpeg RGB 缩略解码失败: " +
                           r.stderr.decode("utf-8", "replace")[-400:])
    return np.frombuffer(r.stdout, np.uint8).reshape(-1, h, w, 3)


def extract_selected_gray(path, w, h, indices):
    expr = "+".join(f"eq(n\\,{int(i)})" for i in indices)
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0",
           "-vf", f"select='{expr}'", "-fps_mode", "passthrough", "-an",
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    r = _run(cmd)
    if r.returncode != 0 or not r.stdout or len(r.stdout) % (w * h):
        raise RuntimeError("ffmpeg 原分辨率抽帧失败: " +
                           r.stderr.decode("utf-8", "replace")[-400:])
    frames = np.frombuffer(r.stdout, np.uint8).reshape(-1, h, w).astype(np.float32)
    if len(frames) != len(indices):
        raise RuntimeError(f"锐度抽样帧数不符：期望 {len(indices)}，实际 {len(frames)}")
    return frames


def frame_luma(g):
    return g.mean(axis=(1, 2))


def transition_metrics(g, chunk=64):
    """返回相邻帧的平均绝对差与去均值后的结构差（均为 0~255 灰阶）。"""
    n = len(g)
    m = max(n - 1, 0)
    d = np.empty(m, dtype=np.float32)
    s = np.empty(m, dtype=np.float32)
    for i in range(0, m, chunk):
        j = min(m, i + chunk)
        a = g[i:j]
        b = g[i + 1:j + 1]
        d[i:j] = np.abs(b - a).mean(axis=(1, 2))
        an = a - a.mean(axis=(1, 2), keepdims=True)
        bn = b - b.mean(axis=(1, 2), keepdims=True)
        s[i:j] = np.abs(bn - an).mean(axis=(1, 2))
    return d, s


def sharpness_series(g, chunk=64):
    n = len(g)
    out = np.zeros(n, dtype=np.float32)
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        b = g[i:j]
        lap = (4 * b[:, 1:-1, 1:-1] - b[:, :-2, 1:-1] - b[:, 2:, 1:-1]
               - b[:, 1:-1, :-2] - b[:, 1:-1, 2:])
        out[i:j] = lap.var(axis=(1, 2))
    return out


def rgb_stats(rgb, chunk=64):
    n = len(rgb)
    means = np.zeros((n, 3), dtype=np.float64)
    contrast = np.zeros(n, dtype=np.float64)
    sat = np.zeros(n, dtype=np.float64)
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        x = rgb[i:j].astype(np.float32)
        means[i:j] = x.mean(axis=(1, 2))
        y = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
        contrast[i:j] = y.std(axis=(1, 2))
        sat[i:j] = (x.max(axis=3) - x.min(axis=3)).mean(axis=(1, 2))
    return means, contrast, sat


def runs(mask):
    out = []
    start = None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i - start))
            start = None
    if start is not None:
        out.append((start, len(mask) - start))
    return out


def detrend(x, window):
    n = len(x)
    k = max(3, min(int(window), max(3, n)))
    if n <= 3:
        return x - x.mean()
    k = min(k, n)
    pad = k // 2
    padded = np.pad(x, (pad, pad), mode="edge")
    trend = np.convolve(padded, np.ones(k) / k, mode="valid")[:n]
    return x - trend


def clean_spikes(x, frames):
    """把孤立闪帧从序列中线性插值掉，避免闪烁项与单帧异常重复报警。"""
    y = x.astype(np.float64).copy()
    n = len(y)
    fs = sorted({int(f) for f in frames if 1 <= int(f) < n - 1})
    if not fs:
        return y
    groups = []
    for f in fs:
        if groups and f == groups[-1][-1] + 1:
            groups[-1].append(f)
        else:
            groups.append([f])
    for group in groups:
        a, b = group[0], group[-1]
        left, right = y[a - 1], y[b + 1]
        span = b + 1 - (a - 1)
        for i in range(a, b + 1):
            y[i] = left + (right - left) * (i - (a - 1)) / span
    return y


def flash_events(g, luma, fps):
    n = len(g)
    if n < 3:
        return [], 0
    fdev = np.empty(n - 2, dtype=np.float64)
    ndev = np.empty(n - 2, dtype=np.float64)
    chunk = 64
    for i in range(0, n - 2, chunk):
        j = min(n - 2, i + chunk)
        a = g[i:j]
        b = g[i + 1:j + 1]
        c = g[i + 2:j + 2]
        fdev[i:j] = np.abs(b - (a + c) * 0.5).mean(axis=(1, 2))
        ndev[i:j] = np.abs(a - c).mean(axis=(1, 2)) * 0.5
    ldev = np.abs(luma[1:-1] - (luma[:-2] + luma[2:]) * 0.5)
    lndev = np.abs(luma[:-2] - luma[2:]) * 0.5
    spike = np.zeros(n, dtype=np.float64)
    for i in range(2, n - 2):
        nb = np.concatenate([luma[i - 2:i], luma[i + 1:i + 3]])
        spike[i] = abs(float(luma[i] - np.median(nb)))
    candidates = []
    for k in range(n - 2):
        i = k + 1
        kinds = []
        if ldev[k] > FLASH_LUMA_DEV and ldev[k] > FLASH_LUMA_RATIO * lndev[k]:
            kinds.append("亮度闪帧")
        if spike[i] > FLASH_SPIKE_DEV:
            kinds.append("亮度突跳")
        if fdev[k] > FLASH_FRAME_DEV and fdev[k] > FLASH_FRAME_RATIO * ndev[k]:
            kinds.append("单帧异常")
        if kinds:
            candidates.append({
                "frame": i, "time": round(i / fps, 3), "kind": "/".join(kinds),
                "luma_dev": round(float(ldev[k]), 2),
                "luma_spike": round(float(spike[i]), 2),
                "frame_dev": round(float(fdev[k]), 2),
                "frame_neighbor": round(float(ndev[k]), 2),
            })
    # 只有孤立 1~2 帧的异常才算闪帧；连续大片候选属于高频闪烁，交给 [6] 判定
    groups = []
    for item in candidates:
        if groups and item["frame"] == groups[-1][-1]["frame"] + 1:
            groups[-1].append(item)
        else:
            groups.append([item])
    events, sustained = [], 0
    for group in groups:
        if len(group) <= 2:
            events.extend(group)
        else:
            sustained += len(group)
    return events, sustained


def read_pcm(path, limit=None, sr=AUDIO_SR):
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-map", "0:a:0", "-vn",
           "-ac", "1", "-ar", str(sr)]
    if limit and limit > 0:
        cmd += ["-t", f"{limit:.3f}"]
    cmd += ["-f", "f32le", "-"]
    r = _run(cmd)
    if r.returncode != 0 or not r.stdout:
        return None
    return np.frombuffer(r.stdout, dtype=np.float32).copy()


def envelope(x, sr=AUDIO_SR, hop_s=AUDIO_ENV_HOP, win_s=AUDIO_ENV_WIN):
    hop = int(round(sr * hop_s))
    win = int(round(sr * win_s))
    if len(x) < win or hop <= 0:
        return np.zeros(0, dtype=np.float64)
    starts = np.arange(0, len(x) - win + 1, hop)
    csum = np.concatenate(([0.0], np.cumsum(np.square(x.astype(np.float64)))))
    ms = (csum[starts + win] - csum[starts]) / win
    return np.sqrt(np.maximum(ms, 0.0))


def env_to_db(env):
    return 20 * np.log10(np.maximum(env, 1e-9))


def rms_db(x):
    if len(x) == 0:
        return -999.0
    v = float(np.sqrt(np.mean(np.square(x.astype(np.float64)))))
    return 20 * math.log10(max(v, 1e-9))


def measure_loudness(path):
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-map", "0:a:0",
           "-af", "ebur128=peak=true", "-f", "null", "-"]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       text=True, encoding="utf-8", errors="replace")
    tail = (r.stderr or "").split("Summary:")[-1]
    if r.returncode != 0 or not tail:
        return {"lufs": None, "lra": None, "true_peak": None, "ok": False}

    def pick(pattern):
        m = re.search(pattern, tail)
        if not m:
            return None
        s = m.group(1)
        if "inf" in s.lower() or "nan" in s.lower():
            return None
        try:
            return float(s)
        except ValueError:
            return None

    return {
        "lufs": pick("I" + r":\s+(-?(?:\d+(?:\.\d+)?|inf))\s+LUFS"),
        "lra": pick("LRA" + r":\s+(-?(?:\d+(?:\.\d+)?|inf))\s+LU"),
        "true_peak": pick("Peak" + r":\s+(-?(?:\d+(?:\.\d+)?|inf))\s+dBFS"),
        "ok": True,
    }


def align_env(eo, es, lag):
    if lag >= 0:
        m = min(len(eo), len(es) - lag)
        if m <= 0:
            return None
        return eo[:m], es[lag:lag + m]
    m = min(len(eo) + lag, len(es))
    if m <= 0:
        return None
    return eo[-lag:-lag + m], es[:m]


def compare_audio(out_pcm, src_pcm, sr=AUDIO_SR):
    eo = envelope(out_pcm, sr)
    es = envelope(src_pcm, sr)
    if len(eo) < 10 or len(es) < 10:
        return None
    hop_s = AUDIO_ENV_HOP
    max_lag = int(round(0.5 / hop_s))
    best_r, best_lag = -2.0, 0
    zero_r = None
    for lag in range(-max_lag, max_lag + 1):
        ab = align_env(eo, es, lag)
        if ab is None:
            continue
        a, b = ab
        if len(a) < 10 or a.std() < 1e-7 or b.std() < 1e-7:
            continue
        r = float(np.corrcoef(a, b)[0, 1])
        if lag == 0:
            zero_r = r
        if r > best_r:
            best_r, best_lag = r, lag
    if best_r < -1:
        return None
    # 周期性音乐可能在非零 lag 出现同样高的相关；零延迟本身已经很好时不报偏移
    if best_lag != 0 and zero_r is not None and (best_r - zero_r) < 0.05:
        best_lag, best_r = 0, zero_r
    ab = align_env(eo, es, best_lag)
    if ab is None:
        return None
    a, b = ab
    a_db, b_db = env_to_db(a), env_to_db(b)
    delay_ms = -best_lag * hop_s * 1000.0
    rms_diff = (20 * math.log10(max(float(np.sqrt(np.mean(a * a))), 1e-9))
                - 20 * math.log10(max(float(np.sqrt(np.mean(b * b))), 1e-9)))
    unexpected = []
    mask = (b_db > AUDIO_ACTIVE_DB) & (a_db < AUDIO_SILENCE_DB)
    for start, length in runs(mask):
        dur = length * hop_s
        if dur >= AUDIO_UNEXP_SILENCE_WARN:
            unexpected.append({
                "time": round(start * hop_s, 2),
                "duration": round(dur, 2),
            })
    return {
        "correlation": round(best_r, 4),
        "delay_ms": round(delay_ms, 1),
        "rms_diff_db": round(rms_diff, 2),
        "overlap_s": round(len(a) * hop_s, 2),
        "coverage": round(len(a) * hop_s / max(len(eo) * hop_s, 1e-9), 3),
        "unexpected_silence": unexpected,
    }


def main():
    ap = argparse.ArgumentParser(description="成片质检")
    ap.add_argument("video")
    ap.add_argument("--seams", default=None,
                    help="逗号分隔的真实接缝起始帧；缺省按 window/overlap 等间距推算，空串表示不检查接缝")
    ap.add_argument("--window", type=int, default=124)
    ap.add_argument("--overlap", type=int, default=22)
    ap.add_argument("--audio-ref", default="",
                    help="源音频路径（可选，用于校验输出音轨是否与源音频一致）")
    a = ap.parse_args()

    print("开始质检：读取视频基础信息…", flush=True)
    failures, warnings = [], []

    def fail(msg):
        failures.append(msg)

    def warn(msg):
        warnings.append(msg)

    info = probe_media(a.video)
    W, H = info["width"], info["height"]
    fps = info["fps"]
    print(f"分辨率 {W}x{H}  帧率 {fps:.3f} fps", flush=True)

    print("  正在抽取灰度帧，供后续逐项分析…", flush=True)
    g = extract_gray(a.video)
    n = len(g)
    if n == 0:
        raise RuntimeError("视频没有可解码的帧")
    video_dur = n / fps
    print(f"帧数 {n}  时长 {video_dur:.2f}s", flush=True)
    print("  检查顺序：亮度/颜色 → 接缝 → 锐度 → 冻结/闪帧/闪烁 → 音频 → 源音频一致性", flush=True)
    print("  状态说明：PASS=通过，WARN=警告，FAIL=不通过，SKIP=跳过", flush=True)

    luma = frame_luma(g)
    med = np.median(g.reshape(n, -1), axis=1)

    # 1. 亮度、颜色与对比度
    kdrift = min(48, n)
    m0, m1 = med[:kdrift].mean(), med[-kdrift:].mean()
    drift = float((m1 - m0) / max(m0, 1e-6))
    print("\n[1] 亮度、颜色与对比度")
    print(f"  灰度中位亮度 起点 {m0:.1f} 终点 {m1:.1f} 慢变漂移 {drift:+.1%}（门槛 15%）"
          f" -> {_status_text('PASS' if abs(drift) <= BRIGHT_DRIFT_GATE else 'FAIL')}")
    if abs(drift) > BRIGHT_DRIFT_GATE:
        fail(f"亮度漂移 {drift:+.1%} 超过 {BRIGHT_DRIFT_GATE:.0%}")
    brightness_status = "FAIL" if abs(drift) > BRIGHT_DRIFT_GATE else "PASS"

    color_metrics = {"status": "SKIP"}
    try:
        print("  正在抽取 RGB 帧并统计颜色/对比度…", flush=True)
        rgb = extract_rgb(a.video)
        means, contrast, sat = rgb_stats(rgb)
        nrgb = len(rgb)
        kc = min(24, max(1, nrgb // 4))
        means0, means1 = means[:kc].mean(axis=0), means[-kc:].mean(axis=0)
        ch_drift = {c: float((means1[i] - means0[i]) / max(abs(means0[i]), 1e-6))
                    for i, c in enumerate("rgb")}
        luma_drift_c = float((np.mean(means1) - np.mean(means0))
                            / max(np.mean(means0), 1e-6))
        contrast_drift = float((contrast[-kc:].mean() - contrast[:kc].mean())
                               / max(contrast[:kc].mean(), 1e-6))
        sat_drift = float((sat[-kc:].mean() - sat[:kc].mean())
                          / max(sat[:kc].mean(), 1e-6))
        wb = {}
        for name, i1, i2 in (("r/g", 0, 1), ("b/g", 2, 1)):
            r0 = means0[i1] / max(means0[i2], 1e-6)
            r1 = means1[i1] / max(means1[i2], 1e-6)
            wb[name] = float((r1 - r0) / max(r0, 1e-6))
        c_fail = (max(abs(v) for v in wb.values()) > WB_FAIL
                  or abs(contrast_drift) > CONTRAST_FAIL
                  or abs(sat_drift) > SAT_FAIL)
        c_warn = (max(abs(v) for v in wb.values()) > WB_WARN
                  or abs(contrast_drift) > CONTRAST_WARN
                  or abs(sat_drift) > SAT_WARN)
        color_status = "FAIL" if c_fail else ("WARN" if c_warn else "PASS")
        color_metrics = {
            "status": color_status,
            "luma_drift": round(luma_drift_c, 4),
            "channel_drift": {k: round(v, 4) for k, v in ch_drift.items()},
            "white_balance_drift": {k: round(v, 4) for k, v in wb.items()},
            "contrast_drift": round(contrast_drift, 4),
            "saturation_drift": round(sat_drift, 4),
        }
        print(f"  颜色漂移 R/G {wb['r/g']:+.1%} B/G {wb['b/g']:+.1%} | "
              f"对比度 {contrast_drift:+.1%} | 饱和度 {sat_drift:+.1%} -> {_status_text(color_status)}")
        if c_fail:
            fail(f"颜色/对比度漂移：R/G {wb['r/g']:+.1%}，B/G {wb['b/g']:+.1%}，"
                 f"对比度 {contrast_drift:+.1%}，饱和度 {sat_drift:+.1%}")
        elif c_warn:
            warn(f"颜色/对比度接近门槛：R/G {wb['r/g']:+.1%}，B/G {wb['b/g']:+.1%}，"
                 f"对比度 {contrast_drift:+.1%}，饱和度 {sat_drift:+.1%}")
    except Exception as e:
        warn(f"颜色/对比度检查失败：{e}")
        color_metrics = {"status": "SKIP", "error": str(e)}
        print(f"  颜色/对比度检查失败，已跳过: {e}")

    # 2. 接缝：亮度跳变 + 结构内容连续性
    if a.seams is None:
        stride = a.window - a.overlap
        seams = ([] if n <= a.window
                 else list(range(max(stride, 1), max(n - 1, 0), max(stride, 1))))
    else:
        seams = [int(x) for x in a.seams.split(",") if x.strip()]
    seams = sorted({s for s in seams if 0 < s < n})
    print(f"\n[2] 接缝（{len(seams)} 个）", flush=True)
    if seams:
        print("  正在计算全片正常帧间跳变，并与接缝位置对比…", flush=True)
    d, sdiff = transition_metrics(g)
    seam_metrics = {"status": "SKIP", "positions": seams, "bright_fail": [],
                    "content_fail": []}
    seam_fail = []
    if seams:
        seam_idx = {s - 1 for s in seams}
        dt = np.abs(np.diff(med))
        seam_idx = {i for i in seam_idx if 0 <= i < len(dt)}
        normal_b = np.delete(dt, sorted(seam_idx))
        normal_c = np.delete(sdiff, sorted(i for i in seam_idx if i < len(sdiff)))
        bright_fail, content_fail = [], []
        if len(normal_b) > 0:
            pb50, pb90, pb99 = np.percentile(normal_b, [50, 90, 99])
            print(f"  正常亮度帧间跳变 p50 {pb50:.2f} / p90 {pb90:.2f} / p99 {pb99:.2f}")
            for s in seams:
                jump = float(dt[s - 1])
                if jump > pb99:
                    bright_fail.append({"frame": s, "time": round(s / fps, 3),
                                        "jump": round(jump, 2)})
                    seam_fail.append([round(s / fps, 2), round(jump, 1)])
            seam_metrics["bright_p50"] = round(float(pb50), 3)
            seam_metrics["bright_p90"] = round(float(pb90), 3)
            seam_metrics["bright_p99"] = round(float(pb99), 3)
        else:
            print("  正常帧间跳变不足，亮度接缝检查跳过")
        if len(normal_c) > 0:
            pc50, pc90, pc99 = np.percentile(normal_c, [50, 90, 99])
            threshold_c = max(float(pc99), SEAM_CONTENT_FLOOR)
            print(f"  正常结构帧间跳变 p50 {pc50:.2f} / p90 {pc90:.2f} / p99 {pc99:.2f}"
                  f"（内容门槛 {threshold_c:.2f}）")
            for s in seams:
                jump = float(sdiff[s - 1])
                if jump > threshold_c:
                    content_fail.append({"frame": s, "time": round(s / fps, 3),
                                         "jump": round(jump, 2)})
            seam_metrics["content_p50"] = round(float(pc50), 3)
            seam_metrics["content_p90"] = round(float(pc90), 3)
            seam_metrics["content_p99"] = round(float(pc99), 3)
            seam_metrics["content_threshold"] = round(threshold_c, 3)
        else:
            print("  正常帧间跳变不足，结构接缝检查跳过")
        seam_metrics["bright_fail"] = bright_fail
        seam_metrics["content_fail"] = content_fail
        if bright_fail or content_fail:
            seam_metrics["status"] = "FAIL"
            if bright_fail:
                fail("接缝亮度跳变超标: " + ", ".join(
                    f"{x['time']:.2f}s({x['jump']})" for x in bright_fail))
                print("  亮度超标接缝: " + ", ".join(
                    f"{x['time']:.2f}s={x['jump']}" for x in bright_fail))
            if content_fail:
                fail("接缝内容跳变超标: " + ", ".join(
                    f"{x['time']:.2f}s({x['jump']})" for x in content_fail))
                print("  内容超标接缝: " + ", ".join(
                    f"{x['time']:.2f}s={x['jump']}" for x in content_fail))
        else:
            seam_metrics["status"] = "PASS"
            print(f"  接缝亮度/内容连续性 -> {_status_text('PASS')}")
    else:
        print("  无接缝位置，跳过")

    # 3. 锐度曲线（原分辨率抽 SHARP_SAMPLES 点，一次解码）
    print(f"\n[3] 锐度曲线（拉普拉斯方差，原分辨率抽 {SHARP_SAMPLES} 点）")
    if n == 1:
        ratio = 1.0
        sharp_points = []
        sharp_min_ratio = 1.0
        sharp_min_to_median = 1.0
        monotonic = False
    else:
        print("  正在按时间抽帧并计算拉普拉斯锐度…", flush=True)
        idxs = np.unique(np.linspace(0, n - 1, min(SHARP_SAMPLES, n)).astype(int))
        try:
            sfr = extract_selected_gray(a.video, W, H, idxs)
            svals = sharpness_series(sfr, chunk=len(sfr))
        except Exception as e:
            warn(f"原分辨率锐度抽帧失败，改用缩略图锐度: {e}")
            idxs = np.unique(np.linspace(0, n - 1, min(SHARP_SAMPLES, n)).astype(int))
            svals = sharpness_series(g[idxs], chunk=len(idxs))
        ratio = float(svals[-1] / max(svals[0], 1e-6))
        sharp_min_ratio = float(svals.min() / max(svals[0], 1e-6))
        sharp_min_to_median = float(svals.min() / max(float(np.median(svals)), 1e-6))
        monotonic = bool(np.all(np.diff(svals) < 0))
        sharp_points = [{"frame": int(i), "time": round(float(i) / fps, 2),
                         "value": round(float(v), 1),
                         "ratio": round(float(v / max(svals[0], 1e-6)), 3)}
                        for i, v in zip(idxs, svals)]
        print("  " + "  ".join(f"{p['time']:.1f}s:{p['value']:.0f}" for p in sharp_points))
    profile = {
        "ratio": round(ratio, 4),
        "min_ratio": round(sharp_min_ratio, 4),
        "min_to_median": round(sharp_min_to_median, 4),
        "monotonic_decline": monotonic,
        "points": sharp_points,
    }
    if ratio >= SHARP_FAIL and not (monotonic and ratio < 0.95):
        if sharp_min_to_median >= SHARP_DIP_WARN:
            sharp_status = "PASS"
        else:
            sharp_status = "WARN" if sharp_min_to_median >= SHARP_DIP_FAIL else "FAIL"
    else:
        sharp_status = "FAIL"
    if sharp_status == "FAIL":
        fail(f"锐度末/首 {ratio:.2f}，中段最低/中位 {sharp_min_to_median:.2f}"
             + ("，且单调下滑" if monotonic else ""))
    elif sharp_status == "WARN":
        warn(f"锐度曲线中段最低/中位 {sharp_min_to_median:.2f}，低于 {SHARP_DIP_WARN:.2f}")
    profile["status"] = sharp_status
    print(f"  末/首 {ratio:.2f}（门槛 {SHARP_FAIL:.2f}），"
          f"中段最低/中位 {sharp_min_to_median:.2f}"
          f"（告警 <{SHARP_DIP_WARN:.2f}，失败 <{SHARP_DIP_FAIL:.2f}）"
          + ("，单调下滑" if monotonic else "") + f" -> {_status_text(sharp_status)}")

    # 3b. 低分辨率逐帧锐度，供闪烁检查使用
    print("  正在计算逐帧低分辨率锐度（供闪烁检查使用）…", flush=True)
    try:
        low_sharp = sharpness_series(g, chunk=64)
    except Exception as e:
        warn(f"逐帧锐度统计失败: {e}")
        low_sharp = None

    # 4. 冻结/重复帧
    print("\n[4] 冻结/重复帧")
    freeze_events = []
    for start, length in runs(d < FREEZE_DIFF):
        if length >= FREEZE_WARN_FRAMES:
            freeze_events.append({
                "start_frame": start, "frames": int(length),
                "time": round(start / fps, 2), "duration": round(length / fps, 2),
            })
    freeze_fail = [e for e in freeze_events if e["frames"] >= FREEZE_FAIL_FRAMES]
    freeze_warn = [e for e in freeze_events if e["frames"] < FREEZE_FAIL_FRAMES]
    longest_freeze = max(freeze_events, key=lambda e: e["frames"]) if freeze_events else None
    if freeze_fail:
        freeze_status = "FAIL"
        fail(f"冻结/重复帧 {len(freeze_fail)} 处达到失败门槛，最长 "
             f"{longest_freeze['duration']:.2f}s @ {longest_freeze['time']:.2f}s")
    elif freeze_warn:
        freeze_status = "WARN"
        warn(f"短时冻结/重复帧 {len(freeze_warn)} 处，最长 "
             f"{max(e['duration'] for e in freeze_warn):.2f}s")
    else:
        freeze_status = "PASS"
    if freeze_events:
        print(f"  最长 {longest_freeze['frames']} 帧（{longest_freeze['duration']:.2f}s）"
              f" @ {longest_freeze['time']:.2f}s；"
              f"门槛 >= {FREEZE_FAIL_FRAMES} 帧失败、>= {FREEZE_WARN_FRAMES} 帧告警")
        for e in freeze_events[:10]:
            print(f"    {e['time']:.2f}s 起 {e['frames']} 帧（{e['duration']:.2f}s）")
    else:
        print(f"  未发现连续 >= {FREEZE_WARN_FRAMES} 帧的低帧差片段 -> {_status_text('PASS')}")

    # 5. 单帧异常/闪帧
    print("\n[5] 单帧异常/闪帧")
    flashes, sustained_candidates = flash_events(g, luma, fps)
    if flashes:
        flash_status = "FAIL"
        fail("单帧异常/闪帧: " + ", ".join(
            f"{e['time']:.2f}s[{e['kind']}]" for e in flashes[:6]))
        print(f"  发现 {len(flashes)} 个异常帧: " + ", ".join(
            f"{e['time']:.2f}s[{e['kind']}]" for e in flashes[:10]))
    else:
        flash_status = "PASS"
        print(f"  未发现孤立单帧异常或闪帧 -> {_status_text('PASS')}")
    if sustained_candidates:
        print(f"  另有 {sustained_candidates} 个连续候选帧，按闪烁项判定")

    # 6. 闪烁（高频帧间起伏）
    print("\n[6] 闪烁（高频帧间起伏）")
    flicker_metrics = {"status": "SKIP"}
    if n >= 4:
        kf = min(int(round(FLICKER_WINDOW_SEC * fps)), max(3, n // 4))
        flash_frames = [e["frame"] for e in flashes]
        luma_f = clean_spikes(luma, flash_frames)
        if flash_frames:
            print(f"  已剔除孤立闪帧 {len(flash_frames)} 帧再统计")
        rl = detrend(luma_f, kf)
        luma_rel = float(np.sqrt(np.mean(rl * rl)) / max(float(luma_f.mean()), 1e-6))
        print(f"  亮度相对起伏 {luma_rel * 100:.2f}%")
        f_fail = luma_rel > FLICKER_LUMA_FAIL
        f_warn = luma_rel > FLICKER_LUMA_WARN
        flicker_metrics = {"luma_rel": round(luma_rel, 4)}
        if low_sharp is not None:
            low_sharp_f = clean_spikes(low_sharp, flash_frames)
            smed = max(float(np.median(low_sharp_f)), 1e-6)
            rs = detrend(low_sharp_f, kf)
            sharp_rel = float(np.sqrt(np.mean(rs * rs)) / smed)
            sharp_range = float((low_sharp_f.max() - low_sharp_f.min()) / smed)
            flicker_metrics.update({
                "sharp_rel": round(sharp_rel, 4),
                "sharp_range": round(sharp_range, 4),
            })
            print(f"  锐度相对起伏 {sharp_rel * 100:.2f}%，锐度极差/中位 {sharp_range * 100:.1f}%")
            f_fail = f_fail or sharp_rel > FLICKER_SHARP_FAIL or sharp_range > FLICKER_SHARP_RANGE_FAIL
            f_warn = f_warn or sharp_rel > FLICKER_SHARP_WARN or sharp_range > FLICKER_SHARP_RANGE_WARN
        flicker_status = "FAIL" if f_fail else ("WARN" if f_warn else "PASS")
        flicker_metrics["status"] = flicker_status
        if f_fail:
            fail(f"闪烁/高频起伏超标: 亮度 {luma_rel * 100:.2f}%"
                 + (f"，锐度 {flicker_metrics.get('sharp_rel', 0) * 100:.2f}%"
                    f"，极差 {flicker_metrics.get('sharp_range', 0) * 100:.1f}%"
                    if low_sharp is not None else ""))
        elif f_warn:
            warn(f"闪烁接近门槛: 亮度 {luma_rel * 100:.2f}%"
                 + (f"，锐度 {flicker_metrics.get('sharp_rel', 0) * 100:.2f}%"
                    f"，极差 {flicker_metrics.get('sharp_range', 0) * 100:.1f}%"
                    if low_sharp is not None else ""))
        print(f"  闪烁 -> {_status_text(flicker_status)}")
    else:
        print("  视频过短，跳过")

    # 7. 音频：响度/削波/静音/时长
    print("\n[7] 音频（时长/响度/削波/静音段）")
    audio_metrics = {"present": bool(info["has_audio"]), "status": "SKIP"}
    out_pcm = None
    if not info["has_audio"]:
        audio_metrics["status"] = "FAIL"
        fail("视频没有音轨")
        print(f"  没有音轨 -> {_status_text('FAIL')}")
        out_pcm = None
    else:
        print("  正在解码音频并测量响度、削波与静音段…", flush=True)
        out_pcm = read_pcm(a.video)
        if out_pcm is None or len(out_pcm) == 0:
            audio_metrics["status"] = "FAIL"
            fail("音轨无法解码")
            print(f"  音轨无法解码 -> {_status_text('FAIL')}")
            out_pcm = None
        else:
            audio_dur = len(out_pcm) / AUDIO_SR
            peak = float(np.max(np.abs(out_pcm)))
            peak_db = 20 * math.log10(max(peak, 1e-9))
            clip = int(np.sum(np.abs(out_pcm) >= 0.999))
            clip_ratio = clip / max(len(out_pcm), 1)
            loud = measure_loudness(a.video)
            av_diff = audio_dur - video_dur
            env = envelope(out_pcm)
            edb = env_to_db(env)
            silence_events = []
            for start, length in runs(edb < AUDIO_SILENCE_DB):
                dur = length * AUDIO_ENV_HOP
                if dur >= AUDIO_SILENCE_MIN_S:
                    silence_events.append({"time": round(start * AUDIO_ENV_HOP, 2),
                                           "duration": round(dur, 2)})
            silent_seconds = float(np.sum(edb < AUDIO_SILENCE_DB) * AUDIO_ENV_HOP)
            silence_ratio = float(np.mean(edb < AUDIO_SILENCE_DB)) if len(edb) else 0.0
            all_silent = peak_db < AUDIO_ALL_SILENT_DB
            audio_metrics.update({
                "duration": round(audio_dur, 3),
                "video_duration": round(video_dur, 3),
                "av_duration_diff": round(av_diff, 3),
                "lufs": loud.get("lufs"),
                "lra": loud.get("lra"),
                "true_peak": loud.get("true_peak"),
                "rms_dbfs": round(rms_db(out_pcm), 2),
                "peak_dbfs": round(peak_db, 2),
                "clip_samples": clip,
                "clip_ratio": round(clip_ratio, 6),
                "silence_seconds": round(silent_seconds, 2),
                "silence_ratio": round(silence_ratio, 3),
                "silent_segments": silence_events[:20],
                "silent_segments_total": len(silence_events),
            })
            print(f"  音画时长 视频 {video_dur:.2f}s / 音频 {audio_dur:.2f}s"
                  f"（差 {av_diff:+.2f}s）")
            print(f"  响度 " + (f"{loud['lufs']:.1f} LUFS" if loud.get("lufs") is not None
                                else "未知")
                  + (f"，LRA {loud['lra']:.1f} LU" if loud.get("lra") is not None else "")
                  + (f"，真峰值 {loud['true_peak']:.1f} dBFS"
                     if loud.get("true_peak") is not None else ""))
            print(f"  RMS {rms_db(out_pcm):.1f} dBFS，采样峰值 {peak_db:.1f} dBFS，"
                  f"削波样本 {clip}（{clip_ratio * 100:.4f}%）")
            print(f"  静音段（< {AUDIO_SILENCE_DB:.0f} dBFS，>={AUDIO_SILENCE_MIN_S:.2f}s）"
                  f"{len(silence_events)} 段，合计 {silent_seconds:.2f}s"
                  f"（占 {silence_ratio * 100:.1f}%），最长 "
                  f"{(max((x['duration'] for x in silence_events), default=0.0)):.2f}s")
            a_fail = False
            a_warn = False
            if abs(av_diff) > AUDIO_AV_DIFF_FAIL:
                a_fail = True
                fail(f"音画时长差 {av_diff:+.2f}s 超过 {AUDIO_AV_DIFF_FAIL:.2f}s")
            if all_silent:
                a_fail = True
                fail("音频几乎全静音")
            if clip_ratio > AUDIO_CLIP_FAIL:
                a_fail = True
                fail(f"削波样本比例 {clip_ratio * 100:.4f}% 超过上限")
            if clip > 0 and clip_ratio <= AUDIO_CLIP_FAIL:
                a_warn = True
                warn(f"发现削波样本 {clip} 个")
            if loud.get("true_peak") is not None:
                if loud["true_peak"] > AUDIO_TP_FAIL:
                    a_fail = True
                    fail(f"真峰值 {loud['true_peak']:.1f} dBFS 超过上限")
                elif loud["true_peak"] > AUDIO_TP_WARN:
                    a_warn = True
                    warn(f"真峰值 {loud['true_peak']:.1f} dBFS 偏高")
            if loud.get("lufs") is None:
                a_warn = True
                warn("响度测量失败（ebur128 无结果）")
            else:
                if loud["lufs"] < AUDIO_LUFS_WARN_LOW or loud["lufs"] > AUDIO_LUFS_WARN_HIGH:
                    a_warn = True
                    warn(f"响度 {loud['lufs']:.1f} LUFS 偏离常见范围")
            audio_metrics["status"] = "FAIL" if a_fail else ("WARN" if a_warn else "PASS")

    # 8. 源音频一致性
    print("\n[8] 源音频一致性")
    source_metrics = {"provided": bool(a.audio_ref), "status": "SKIP"}
    if not a.audio_ref:
        print("  未提供源音频，跳过")
    elif out_pcm is None:
        print("  成片无可用音轨，跳过")
        source_metrics["status"] = "SKIP"
    else:
        print(f"  源音频: {a.audio_ref}")
        if not os.path.isfile(a.audio_ref):
            source_metrics["status"] = "WARN"
            warn(f"源音频不存在，跳过一致性检查: {a.audio_ref}")
            print("  源音频不存在，跳过")
        else:
            print("  正在读取源音频并对比相关度、延迟与响度…", flush=True)
            src_pcm = read_pcm(a.audio_ref, limit=(len(out_pcm) / AUDIO_SR) + 0.6)
            if src_pcm is None or len(src_pcm) == 0:
                source_metrics["status"] = "WARN"
                warn("源音频没有可用音轨，跳过一致性检查")
                print("  源音频无法解码，跳过")
            else:
                res = compare_audio(out_pcm, src_pcm)
                source_metrics["path"] = a.audio_ref
                if res is None:
                    source_metrics["status"] = "WARN"
                    warn("音频过短或信号过弱，无法对齐并校验与源音频的一致性")
                    print("  音频过短或无法对齐，跳过")
                else:
                    r = res["correlation"]
                    delay = res["delay_ms"]
                    rd = res["rms_diff_db"]
                    unexpected = res["unexpected_silence"]
                    unexpected_fail = [x for x in unexpected
                                       if x["duration"] >= AUDIO_UNEXP_SILENCE_FAIL]
                    coverage = res.get("coverage", 1.0)
                    source_metrics.update(res)
                    print(f"  相关性 r={r:.3f}，输出相对源延迟 {delay:+.0f} ms，"
                          f"RMS 差 {rd:+.2f} dB，重叠 {res['overlap_s']:.2f}s"
                          f"（覆盖成片 {coverage:.0%}）")
                    metric_bad = (r < SRC_CORR_FAIL or abs(delay) > SRC_DELAY_FAIL_MS
                                  or abs(rd) > SRC_RMS_FAIL_DB)
                    metric_warn = (r < SRC_CORR_WARN or abs(delay) > SRC_DELAY_WARN_MS
                                   or abs(rd) > SRC_RMS_WARN_DB)
                    s_fail = metric_bad or bool(unexpected_fail)
                    s_warn = metric_warn or bool(unexpected) or coverage < 0.8
                    source_metrics["unexpected_silence"] = unexpected
                    source_metrics["status"] = ("FAIL" if s_fail else
                                                ("WARN" if s_warn else "PASS"))
                    if metric_bad:
                        fail(f"音频与源不一致（相关 {r:.3f}，延迟 {delay:+.0f}ms，"
                             f"RMS 差 {rd:+.2f}dB）")
                    elif metric_warn:
                        warn(f"音频与源接近门槛（相关 {r:.3f}，延迟 {delay:+.0f}ms，"
                             f"RMS 差 {rd:+.2f}dB）")
                    if coverage < 0.8:
                        warn(f"源音频只覆盖成片音频的 {coverage:.0%}")
                    if unexpected:
                        print("  源音频有声但成片静音: " + ", ".join(
                            f"{x['time']:.2f}s({x['duration']:.2f}s)" for x in unexpected[:10]))
                        if unexpected_fail:
                            fail("成片出现源音频有内容但静音的片段: " + ", ".join(
                                f"{x['time']:.2f}s({x['duration']:.2f}s)"
                                for x in unexpected_fail[:6]))
                        else:
                            warn("成片出现短时静音（源音频有声）: " + ", ".join(
                                f"{x['time']:.2f}s({x['duration']:.2f}s)"
                                for x in unexpected[:6]))
                    print(f"  源音频一致性 -> {_status_text(source_metrics['status'])}")

    # 汇总
    verdict = "NEED FIX" if failures else "PASS"
    checks = {
        "brightness": brightness_status,
        "color": color_metrics.get("status", "SKIP"),
        "seams": seam_metrics["status"],
        "sharpness": profile["status"],
        "freeze": freeze_status,
        "flash": flash_status,
        "flicker": flicker_metrics["status"],
        "audio": audio_metrics["status"],
        "audio_source": source_metrics["status"],
    }
    print("\n正在汇总质检结果…", flush=True)
    verdict_zh = {"PASS": "通过", "NEED FIX": "需要修复"}.get(verdict, verdict)
    print(f"\n=== 总判定: {verdict}（{verdict_zh}） ===", flush=True)
    if failures:
        print("不通过项:")
        for x in failures:
            print("  - " + x)
    if warnings:
        print("警告:")
        for x in warnings:
            print("  - " + x)
    result = {
        # 兼容旧字段
        "drift": drift, "seam_fail": seam_fail, "sharp_ratio": ratio,
        "verdict": verdict,
        "failures": failures, "warnings": warnings, "checks": checks,
        "brightness": {"status": brightness_status, "drift": drift,
                       "gate": BRIGHT_DRIFT_GATE},
        "color": color_metrics,
        "seams": seam_metrics,
        "sharpness": profile,
        "freeze": {"status": freeze_status, "threshold": FREEZE_DIFF,
                   "warn_frames": FREEZE_WARN_FRAMES,
                   "fail_frames": FREEZE_FAIL_FRAMES,
                   "longest": longest_freeze, "events": freeze_events[:20],
                   "event_count": len(freeze_events)},
        "flash": {"status": flash_status, "events": flashes[:20],
                  "event_count": len(flashes),
                  "sustained_candidates": sustained_candidates},
        "flicker": flicker_metrics,
        "audio": audio_metrics,
        "audio_source": source_metrics,
    }
    print(json.dumps(result, ensure_ascii=False))
    return result


if __name__ == "__main__":
    main()
