#!/usr/bin/env python3
"""检测歌曲里哪些区间有人声（用于长片分段时决定"开口 / 不开口"）。

思路：人声段基频（F0）连续、周期性（periodicity）高且落在 70~500 Hz；
纯伴奏段周期性低，或基频跳变得离谱。用 FFT 自相关逐帧估计，再做中值平滑，
把连续的非人声帧聚成区间输出。

用法：
    python scripts/vocal_segments.py out/analysis16k.wav [--thr 0.32] [--min-run 0.8]
"""
import argparse
import sys
import wave

import numpy as np

WIN = 1024          # 64 ms @16k
HOP = 320           # 20 ms
F0_MIN, F0_MAX = 70.0, 500.0


def load(path):
    w = wave.open(path, "rb")
    sr = w.getframerate()
    n = w.getnframes()
    ch = w.getnchannels()
    raw = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
    if ch == 2:
        raw = raw.reshape(-1, 2).mean(axis=1)
    w.close()
    return raw, sr


def f0_track(x, sr):
    lo = int(sr / F0_MAX)
    hi = int(sr / F0_MIN)
    win = np.hanning(WIN).astype(np.float32)
    n_frames = max(0, (len(x) - WIN) // HOP + 1)
    per = np.zeros(n_frames, dtype=np.float32)
    f0 = np.zeros(n_frames, dtype=np.float32)
    rms = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = x[i * HOP: i * HOP + WIN]
        rms[i] = float(np.sqrt(np.mean(seg * seg)) + 1e-12)
        seg = (seg - seg.mean()) * win
        spec = np.fft.rfft(seg, 2 * WIN)
        ac = np.fft.irfft(spec.real ** 2 + spec.imag ** 2, 2 * WIN)[:WIN]
        if ac[0] <= 1e-12:
            continue
        ac = ac / ac[0]
        k = int(np.argmax(ac[lo:hi]) + lo)
        per[i] = ac[k]
        f0[i] = sr / k
    return per, f0, rms


def smooth(a, k):
    if k <= 1:
        return a
    pad = k // 2
    p = np.pad(a, (pad, pad), mode="edge")
    ker = np.ones(k, dtype=np.float32) / k
    return np.convolve(p, ker, mode="valid")[: len(a)]


def runs(mask, hop_s, min_run_s):
    out = []
    start = None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start * hop_s, i * hop_s))
            start = None
    if start is not None:
        out.append((start * hop_s, len(mask) * hop_s))
    return [(a, b) for a, b in out if b - a >= min_run_s]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--thr", type=float, default=0.32, help="periodicity 阈值")
    ap.add_argument("--min-run", type=float, default=0.8, help="最短区间（秒）")
    args = ap.parse_args()

    x, sr = load(args.wav)
    dur = len(x) / sr
    per, f0, rms = f0_track(x, sr)
    hop_s = HOP / sr

    per_s = smooth(per, 9)
    voiced = (per_s > args.thr) & (f0 > F0_MIN) & (f0 < F0_MAX) & (rms > 0.004)

    # 人声结束后常留一点拖尾，区间两端的静音帧扩一点再合并
    silent = runs(~voiced, hop_s, args.min_run)

    print(f"总时长 {dur:.2f}s  帧数 {len(per)}  hop {hop_s*1000:.0f}ms")
    print(f"periodicity 中位数 {np.median(per_s):.3f}  p10 {np.percentile(per_s,10):.3f}  p90 {np.percentile(per_s,90):.3f}")
    print(f"F0 中位数 {np.median(f0[voiced]) if voiced.any() else 0:.1f} Hz")
    print(f"\n疑似无人声区间（< {args.thr:.2f} periodicity，>= {args.min_run}s）：{len(silent)} 段")
    for a, b in silent:
        print(f"  {a:7.2f} → {b:7.2f}   ({b-a:5.2f}s)")
    print(f"\n合计无人声 {sum(b-a for a,b in silent):.2f}s / {dur:.2f}s")

    # 每 2 秒的中位数，方便肉眼核对
    print("\n每 2 秒 periodicity（行=起始秒）")
    step = int(2.0 / hop_s)
    for i in range(0, len(per_s), step):
        v = np.median(per_s[i:i + step])
        bar = "#" * int(max(0.0, min(1.0, v)) * 40)
        print(f"  {i*hop_s:6.1f}s  {v:5.3f} |{bar}")


if __name__ == "__main__":
    sys.exit(main())
