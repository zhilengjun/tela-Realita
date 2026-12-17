#!/usr/bin/env python3
"""成片亮度归正：抵消模型长片生成中的 gamma 漂移。

实测依据（6 段链式，31 秒）：
    分位   首帧   末帧   比值
     1%    21      3    0.14   <- 阴影被压死
    50%    91     40    0.44   <- 中间调腰斩
    95%   180    156    0.87   <- 高光基本保留
用 v' = 255*(v/255)^g 拟合，g≈1.8 同时对上三档，说明漂移是 gamma 上升，
不是整体加减亮度。因此用逐帧 gamma 反演，只动 Y，不动色度。

用法：
    python scripts/norm_light.py -i master.mp4 -o fixed.mp4
    python scripts/norm_light.py -i master.mp4 --analyze-only
"""
import argparse
import subprocess
import sys

import numpy as np

FPS = 24


def probe(path, entries):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", f"stream={entries}", "-of", "csv=p=0", path],
        check=True, stdout=subprocess.PIPE).stdout.decode().strip()
    return [int(x) for x in out.split(",")[:2]] if "," in out else int(out)


def frame_luma(path, w=96, h=168):
    """逐帧中位亮度（缩略到 96x168，median 对高光更稳）。"""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={w}:{h}",
         "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        check=True, stdout=subprocess.PIPE).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, h * w).astype(np.float32)
    return np.median(a, axis=1), a.mean(axis=1)


def gauss_smooth(x, sigma):
    r = max(1, int(sigma * 3))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(x, r, mode="edge")
    return np.convolve(pad, k, mode="same")[r:-r]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("-o", "--output", default="")
    ap.add_argument("--lp-sec", type=float, default=4.0,
                    help="慢变趋势的低通窗宽（秒）")
    ap.add_argument("--fit-deg", type=int, default=3,
                    help="趋势拟合多项式阶数；阶数越高越贴局部起伏")
    ap.add_argument("--gamma-deg", type=int, default=4,
                    help="gamma 曲线的多项式阶数，同时决定 ffmpeg 表达式长度")
    ap.add_argument("--gmin", type=float, default=0.72)
    ap.add_argument("--gmax", type=float, default=1.40)
    ap.add_argument("--strength", type=float, default=1.0,
                    help="0~1，归正强度；1 = 完全拉平慢变趋势")
    ap.add_argument("--analyze-only", action="store_true")
    a = ap.parse_args()

    med, mean = frame_luma(a.input)
    n = len(med)
    t = np.arange(n) / FPS
    T = t[-1] if n > 1 else 1.0

    lp = gauss_smooth(med, max(2.0, a.lp_sec * FPS / 2.0))
    # 趋势：对低通曲线做低阶多项式拟合，只去掉这个慢变成分
    coef = np.polyfit(t / T, lp, a.fit_deg)
    trend = np.polyval(coef, t / T)
    target = lp - (trend - trend[0])

    # 使 LP 映射到 target 所需的 gamma。
    # ffmpeg eq 的 gamma > 1 是提亮（内部 pow(val, 1/gamma)），所以取倒数。
    lp_s = np.clip(lp, 6.0, 254.0)
    tg_s = np.clip(target, 6.0, 254.0)
    g = np.log(lp_s / 255.0) / np.log(tg_s / 255.0)
    g = 1.0 + (g - 1.0) * a.strength
    g = np.clip(g, a.gmin, a.gmax)

    gc = np.polyfit(t / T, g, a.gamma_deg)
    gfit = np.clip(np.polyval(gc, t / T), a.gmin, a.gmax)

    print(f"帧数 {n}  时长 {T:.2f}s")
    print(f"中位亮度 {med[0]:.1f} -> {med[-1]:.1f}（最低 {med.min():.1f} @ {med.argmin()/FPS:.1f}s）")
    print(f"gamma 修正范围 {gfit.min():.3f} ~ {gfit.max():.3f}")
    print(f"拟合系数（从高阶到常数）: {', '.join(f'{c:.6f}' for c in gc)}")
    for f in range(0, n, max(1, n // 10)):
        print(f"  {f/FPS:6.1f}s  实测中位 {med[f]:5.1f}  趋势 {trend[f]:5.1f}"
              f"  修正 gamma {gfit[f]:.3f}")

    if a.analyze_only:
        return

    # 多项式转 ffmpeg 表达式，x = t/T 归一化
    terms = []
    for k, c in enumerate(gc[::-1]):
        if k == 0:
            terms.append(f"{c:.5f}")
        elif k == 1:
            terms.append(f"{c:.5f}*x")
        else:
            terms.append(f"{c:.5f}*{('x*' * (k-1))}x")
    expr = "+".join(terms).replace("+-", "-")
    expr = f"clip(({expr}),{a.gmin},{a.gmax})"
    # 归一化时间：x = t/T，用 ffmpeg 的 t 变量
    expr = expr.replace("x", f"(t/{T:.4f})")
    print(f"\n表达式长度 {len(expr)} 字符")

    cmd = ["ffmpeg", "-y", "-v", "warning", "-i", a.input,
           "-vf", f"eq=eval=frame:gamma='{expr}'",
           "-c:v", "libx264", "-crf", "14", "-preset", "medium",
           "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart",
           a.output]
    r = subprocess.run(cmd)
    if r.returncode != 0:
        sys.exit("ffmpeg 失败")

    m2, _ = frame_luma(a.output)
    print(f"\n归正后中位亮度 {m2[0]:.1f} -> {m2[-1]:.1f}（最低 {m2.min():.1f}）")
    print(f"残余漂移 {m2[-1]-m2[0]:+.1f}（原 {med[-1]-med[0]:+.1f}）")


if __name__ == "__main__":
    main()
