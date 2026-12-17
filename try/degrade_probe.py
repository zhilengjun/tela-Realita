#!/usr/bin/env python3
"""检测链式续接的质量衰减：逐段取首帧，量锐度、高频能量、色偏、亮度。

用法：
    python scripts/degrade_probe.py out/stage136_work/part*.mp4
    python scripts/degrade_probe.py --ref refs/stage_c_768x1344.png out/stage136_work/part*.mp4
"""
import argparse
import glob
import os
import subprocess
import sys

import numpy as np


def frame(path, idx):
    """取出单帧为 float32 RGB（0~255）。"""
    w, h = probe_size(path)
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path,
         "-vf", f"select='eq(n\\,{idx})'", "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        check=True, stdout=subprocess.PIPE).stdout
    return np.frombuffer(raw, np.uint8).reshape(h, w, 3).astype(np.float32)


def probe_size(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", path],
        check=True, stdout=subprocess.PIPE).stdout.decode().strip()
    w, h = out.split(",")[:2]
    return int(w), int(h)


def count_frames(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", path],
        check=True, stdout=subprocess.PIPE).stdout.decode().strip()
    return int(out)


def metrics(img):
    g = img @ np.array([0.299, 0.587, 0.114], np.float32)
    # 拉普拉斯方差（锐度）
    lap = (4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1]
           - g[1:-1, :-2] - g[1:-1, 2:])
    # 高频能量占比：FFT 径向高频环 / 全频
    F = np.abs(np.fft.rfft2(g - g.mean()))
    h, w = F.shape
    fy = np.fft.fftfreq(g.shape[0])[:, None]
    fx = np.fft.rfftfreq(g.shape[1])[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2)
    hi = F[r > 0.25].sum()
    tot = F.sum() + 1e-9
    # 局部对比度（8x8 块标准差的均值）
    bh, bw = g.shape[0] // 8 * 8, g.shape[1] // 8 * 8
    blocks = g[:bh, :bw].reshape(bh // 8, 8, bw // 8, 8).transpose(0, 2, 1, 3)
    lc = blocks.reshape(-1, 64).std(axis=1).mean()
    return {
        "luma": float(g.mean()),
        "sharp": float(lap.var()),
        "hf": float(hi / tot * 100),
        "localc": float(lc),
        "sat": float((img.max(2) - img.min(2)).mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="")
    ap.add_argument("parts", nargs="+")
    a = ap.parse_args()

    parts = []
    for p in a.parts:
        parts.extend(sorted(glob.glob(p)))
    if not parts:
        sys.exit("没有匹配到分段")

    rows = []
    if a.ref:
        rows.append(("参考图", metrics(frame(a.ref, 0))))
    ref_img = None
    for p in parts:
        n = count_frames(p)
        f0 = frame(p, 0)
        if ref_img is None:
            ref_img = f0
        m = metrics(f0)
        rows.append((os.path.basename(p), m, f0))

    print(f"{'段':<16}{'亮度':>8}{'锐度':>9}{'高频%':>8}{'局部对比':>9}{'饱和':>8}{'首帧PSNR':>10}")
    base = None
    for r in rows:
        name, m = r[0], r[1]
        psnr = ""
        if r[2:] and ref_img is not None and name != "参考图":
            d = np.mean((r[2] - ref_img) ** 2)
            psnr = f"{10 * np.log10(255 ** 2 / max(d, 1e-6)):.2f}"
        print(f"{name:<16}{m['luma']:>8.2f}{m['sharp']:>9.1f}"
              f"{m['hf']:>8.2f}{m['localc']:>9.2f}{m['sat']:>8.2f}{psnr:>10}")

    # 首帧对首帧的相对变化
    if len(rows) >= 3:
        b = rows[1][1]
        e = rows[-1][1]
        print("\n首段 -> 末段首帧 相对变化")
        for k, lab in (("sharp", "锐度"), ("hf", "高频%"), ("localc", "局部对比"),
                       ("luma", "亮度"), ("sat", "饱和")):
            dv = (e[k] - b[k]) / (abs(b[k]) + 1e-9) * 100
            print(f"  {lab:<6}{b[k]:>8.2f} -> {e[k]:>8.2f}  {dv:+6.1f}%")


if __name__ == "__main__":
    main()
