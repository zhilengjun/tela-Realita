#!/usr/bin/env python3
"""质检自动修复的视频后处理：亮度接缝/闪动平滑 + 自适应锐度。

只处理 Y 平面，色度不变：
  - 亮度平滑：以逐帧中位亮度为基础做高斯平滑，只给每帧一个很小的亮度偏移，
    把接缝处 1 帧内的亮度台阶摊薄，同时压低亮度高频起伏。
  - 自适应锐度：按原分辨率逐帧拉普拉斯方差找出低于目标的软帧，只对这些帧做
    unsharp mask；目标取 max(0.85*首帧, 0.95*全片中位)，上限 45%。
    这样提升软帧/末尾的锐度，不会把本来很锐的帧一起继续加强。

输出保持 544x960 同尺寸同帧率；默认无损 yuv444p H.264 crf0，避免二次压缩改变锐度指标。
"""
import argparse
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageFilter

from qc_video import extract_gray, probe_media


def gaussian_smooth(x, sigma):
    r = max(1, int(sigma * 3))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    return np.convolve(np.pad(x, r, mode="edge"), k, mode="same")[r:-r]


def full_sharpness(path, w, h):
    """原分辨率逐帧拉普拉斯方差（与 qc_video 的锐度定义一致）。"""
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0",
         "-fps_mode", "passthrough", "-an", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        stdout=subprocess.PIPE)
    nbytes = w * h
    vals = []
    try:
        while True:
            raw = proc.stdout.read(nbytes)
            if len(raw) < nbytes:
                break
            y = np.frombuffer(raw, np.uint8).reshape(h, w).astype(np.float32)
            lap = (4 * y[1:-1, 1:-1] - y[:-2, 1:-1] - y[2:, 1:-1]
                   - y[1:-1, :-2] - y[1:-1, 2:])
            vals.append(float(lap.var()))
    finally:
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"原分辨率锐度解码失败（ffmpeg 返回 {rc}）")
    return np.asarray(vals, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser(description="质检自动修复视频")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--luma-smooth", action="store_true", help="平滑亮度接缝/高频闪动")
    ap.add_argument("--luma-sigma", type=float, default=2.0, help="中位亮度高斯平滑 σ（帧）")
    ap.add_argument("--sharpen", action="store_true", help="自适应提升偏软帧的锐度")
    ap.add_argument("--sharpen-ratio", type=float, default=0.90,
                    help="锐度目标：首帧锐度的这个比例")
    ap.add_argument("--sharpen-median-ratio", type=float, default=0.95,
                    help="锐度目标：全片中位锐度的这个比例")
    ap.add_argument("--sharpen-max-percent", type=float, default=45.0,
                    help="PIL UnsharpMask percent 上限")
    ap.add_argument("--crf", default="0")
    ap.add_argument("--pix-fmt", default="yuv444p")
    args = ap.parse_args()
    if not args.luma_smooth and not args.sharpen:
        ap.error("至少指定 --luma-smooth 或 --sharpen")
    if os.path.abspath(args.input) == os.path.abspath(args.output):
        ap.error("输入输出不能是同一文件")

    info = probe_media(args.input)
    w, h, fps = int(info["width"]), int(info["height"]), float(info["fps"])
    g = extract_gray(args.input)
    n = len(g)
    med = np.median(g.reshape(n, -1), axis=1).astype(np.float64)

    delta = np.zeros(n, dtype=np.int16)
    if args.luma_smooth:
        target_luma = gaussian_smooth(med, args.luma_sigma)
        delta = np.rint(target_luma - med).astype(np.int16)
        print(f"[autofix] 亮度平滑 σ={args.luma_sigma:g} 帧；"
              f"偏移 {int(delta.min())}~{int(delta.max())} 级，"
              f"平均绝对偏移 {np.abs(delta).mean():.2f}", flush=True)

    pct = np.zeros(n, dtype=np.int16)
    s = None
    if args.sharpen:
        s = full_sharpness(args.input, w, h)
        if len(s) != n:
            ap.error(f"锐度序列帧数不符：灰度 {n} / 原分辨率 {len(s)}")
        target_sharp = max(args.sharpen_ratio * float(s[0]),
                           args.sharpen_median_ratio * float(np.median(s)))
        need = target_sharp / np.maximum(s, 1.0)
        pct = np.clip(np.ceil((need - 1.0) / 0.015), 0,
                      args.sharpen_max_percent).astype(np.int16)
        print(f"[autofix] 自适应锐度目标={target_sharp:.1f}（首帧 {s[0]:.1f}，"
              f"全片中位 {np.median(s):.1f}）；"
              f"增强 {int((pct > 0).sum())}/{n} 帧，percent 最高 {int(pct.max())}", flush=True)

    ysz = w * h
    fsz = ysz * 3
    dec = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", args.input, "-map", "0:v:0",
         "-fps_mode", "passthrough", "-an", "-f", "rawvideo", "-pix_fmt", "yuv444p", "-"],
        stdout=subprocess.PIPE)
    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv444p",
         "-s", f"{w}x{h}", "-framerate", str(fps), "-i", "-", "-i", args.input,
         "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264", "-crf", args.crf,
         "-preset", "fast", "-pix_fmt", args.pix_fmt, "-c:a", "copy",
         "-movflags", "+faststart", args.output],
        stdin=subprocess.PIPE)

    i = 0
    while True:
        raw = dec.stdout.read(fsz)
        if len(raw) < fsz:
            break
        if i >= n:
            raise RuntimeError(f"输入视频帧数超过灰度序列：{i + 1} > {n}")
        if delta[i] != 0 or pct[i] > 0:
            y = np.frombuffer(raw[:ysz], np.uint8).astype(np.int16)
            if delta[i] != 0:
                y = np.clip(y + int(delta[i]), 0, 255)
            y = y.astype(np.uint8)
            if pct[i] > 0:
                y = np.asarray(Image.fromarray(y, "L").filter(
                    ImageFilter.UnsharpMask(radius=1.2, percent=int(pct[i]), threshold=2)))
            raw = y.tobytes() + raw[ysz:]
        enc.stdin.write(raw)
        i += 1
    enc.stdin.close()
    r1 = dec.wait()
    r2 = enc.wait()
    if i != n:
        raise RuntimeError(f"处理帧数 {i} 与灰度序列 {n} 不符")
    if r1 != 0 or r2 != 0:
        raise RuntimeError(f"ffmpeg 失败：decode {r1} / encode {r2}")
    print(f"[autofix] 完成 {i} 帧 → {args.output}", flush=True)


if __name__ == "__main__":
    main()
