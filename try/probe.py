#!/usr/bin/env python3
"""接缝质检：量出每个接缝的"跳变"到底比段内正常运动大多少。

判定标准（实测得出，见 docs/seam.md）：
    接缝步 <= 段内均值  -> 不可感知（0.45 vs 0.48 就属于这种）
    接缝步 >  段内均值  -> 隐约可见（0.58 就是这样被看出来的）
    接缝步 >  段内 p95   -> 明显一顿

流式实现：只保留"上一帧的滤波结果"和一维步长数组，20 分钟（28800 帧）也只占几十 MB
（旧版把整片解成 float32 灰度矩阵，28800 帧要 47.8 GB）。

用法:
    python probe.py merged.mp4                        # 自动找最大的几处跳变
    python probe.py merged.mp4 --seams 124,248        # 已知接缝位置（帧号，0 起）
    python probe.py merged.mp4 --every 124            # 等间距（分段等长时用）
    python probe.py merged.mp4 --seams 124 --json     # 机器可读输出
"""
import argparse
import json
import subprocess
import sys

import numpy as np

BATCH = 32


def box(fr, r):
    """可分离盒滤波，边界复制。用来压掉噪点，只留结构。fr: (n,h,w) float32。"""
    k = 2 * r + 1
    p = np.pad(fr, ((0, 0), (r, r), (0, 0)), mode="edge")
    c = np.cumsum(p, axis=1)
    c = np.concatenate([np.zeros_like(c[:, :1, :]), c], axis=1)
    f1 = (c[:, k:, :] - c[:, :-k, :]) / k
    p = np.pad(f1, ((0, 0), (0, 0), (r, r)), mode="edge")
    c = np.cumsum(p, axis=2)
    c = np.concatenate([np.zeros_like(c[:, :, :1]), c], axis=2)
    return (c[:, :, k:] - c[:, :, :-k]) / k


def scan(path, w, h, radius, quiet=False):
    """返回 (step, ymean)：step[i] 是帧 i 与 i+1 的结构差，长度 n-1。"""
    fsz = w * h
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo",
                          "-pix_fmt", "gray", "-"],
                         stdout=subprocess.PIPE, bufsize=fsz * BATCH)
    steps, ymeans, prev, seen = [], [], None, 0
    try:
        while True:
            buf = p.stdout.read(fsz * BATCH)
            if not buf:
                break
            n = len(buf) // fsz
            if n == 0:
                break
            blk = (np.frombuffer(buf[:n * fsz], dtype=np.uint8)
                   .reshape(n, h, w).astype(np.float32))
            ymeans.extend(blk.mean(axis=(1, 2)).tolist())
            b = box(blk, radius)
            joined = b if prev is None else np.concatenate([prev[None], b])
            steps.extend(np.abs(np.diff(joined, axis=0)).mean(axis=(1, 2)).tolist())
            prev = b[-1]
            seen += n
            if not quiet:
                print(f"\r  已扫描 {seen} 帧", end="", file=sys.stderr)
    finally:
        p.stdout.close()
        p.wait()
    if not quiet:
        print("", file=sys.stderr)
    if not steps:
        sys.exit(f"解码失败或没有帧: {path}")
    return np.array(steps, dtype=np.float64), np.array(ymeans, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--seams", default="", help="逗号分隔的帧号，0 起")
    ap.add_argument("--every", type=int, default=0, help="等间距接缝（分段等长时用）")
    ap.add_argument("--radius", type=int, default=8, help="盒滤波半径，越大越只看结构")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    w, h = args.width, args.height
    if not (w and h):
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                              "-show_entries", "stream=width,height", "-of", "json",
                              args.video], capture_output=True, text=True).stdout
        s = json.loads(out)["streams"][0]
        w, h = int(s["width"]), int(s["height"])

    step, ymean = scan(args.video, w, h, args.radius)
    n = len(step) + 1

    seams = [int(x) for x in args.seams.split(",") if x.strip()]
    if not seams and args.every > 0:
        seams = list(range(args.every, n - 1, args.every))
    if not seams:
        cand = [i for i in np.argsort(step)[::-1] if 2 < i < n - 2][:6]
        seams = sorted({int(i) for i in cand if step[i] > np.median(step) * 1.6})

    if args.json:
        res = {"frames": n, "size": [w, h],
               "step_mean": float(step.mean()), "step_p95": float(np.percentile(step, 95)),
               "seams": []}
        for s in seams:
            lo = step[:max(s - 1, 1)]
            res["seams"].append({"frame": s, "step": float(step[s - 1]),
                                 "seg_mean": float(lo.mean() if len(lo) else 0),
                                 "seg_p95": float(np.percentile(lo, 95) if len(lo) else 0)})
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    print(f"{args.video}  {w}x{h}  {n} 帧  段内步长 均值 {step.mean():.3f} "
          f"p95 {np.percentile(step, 95):.3f} 最大 {step.max():.3f}")
    if not seams:
        print("未发现明显接缝（没有超过中位数 1.6 倍的孤立尖峰）")
        return

    print(f"\n{'接缝帧':>6} {'跳变':>6} {'段内均值':>8} {'段内p95':>8} {'倍数':>6} "
          f"{'亮度台阶':>8}  判定")
    worst = 0.0
    for s in seams:
        seg_before = step[:max(s - 1, 1)]
        seg_after = step[s:]
        ref = seg_before if len(seg_before) >= 10 else seg_after
        smean = ref.mean() if len(ref) else 0.0
        sp95 = np.percentile(ref, 95) if len(ref) else 0.0
        lo = ymean[max(s - 6, 0):s].mean()
        hi = ymean[s:min(s + 6, n)].mean()
        ratio = step[s - 1] / smean if smean > 1e-6 else 0.0
        worst = max(worst, ratio)
        if step[s - 1] <= smean:
            verdict = "不可感知"
        elif step[s - 1] <= sp95:
            verdict = "隐约可见"
        else:
            verdict = "明显一顿"
        print(f"{s:>6} {step[s - 1]:6.2f} {smean:8.2f} {sp95:8.2f} {ratio:6.2f} "
              f"{hi - lo:+8.2f}  {verdict}")
    print(f"\n共 {len(seams)} 道缝，最差倍数 {worst:.2f}（≤1.0 收工，>p95 说明亮度或锚点有问题）")
    print("亮度台阶 = 接缝后 6 帧与前 6 帧的 Y 均值差；理想值接近 0")


if __name__ == "__main__":
    main()
