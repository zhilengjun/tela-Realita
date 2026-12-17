#!/usr/bin/env python3
"""多段拼接：亮度逐缝校正 + 每道缝交叉混合 + 流式单次编码。

和旧版的区别（长片必须的改动）：
  * 流式：一次只在内存里放一段（124 帧约 77 MB），不再把整片解成 uint8 矩阵
    （20 分钟 = 28800 帧 = 17.9 GB，旧版会直接 OOM）。整条仍然只编码一次。
  * 逐缝混合：旧版只混 segs[0]/segs[1] 那一缝，3 段以上第 2 道缝完全没处理。
  * 亮度：--lift 2 是"第 i 段抬 +2i"的线性阶梯，只在 2~3 段上成立；
    段数多了会累计到 +2N 灰阶（232 段 = +462，直接过曝）。段数 > 4 请用 --auto-lift。

用法:
    python stitch.py part1.mp4 part2.mp4 ... --audio full.wav -o merged.mp4

    --lift 2        每段累加的亮度补偿（第 i 段 +i*lift），0 = 不补
    --auto-lift     每个缝按"上一段尾帧 Y 均值 − 本段首帧 Y 均值"逐段对齐（长片用这个）
    --blend 4       混合帧数，4 = 接缝两侧各 2 帧；0 = 关闭混合
    --sf 0.25       混合强度，接缝处权重 w=1-sf；相邻帧差变成 (2w-1)=0.5 倍
    --denoise 3     时间轴降噪强度（0 关闭）。0:0:n:n = 只压帧间抖动，不动空间细节
    --crf 12        编码质量
    --fps 24        仅在 ffprobe 读不到帧率时使用

关于 --denoise：这不是"额外降噪"，而是 b4 那个效果的一半来源。同一个滤镜、同一强度，
放在拼接后整条跑（本脚本的做法）才会跨缝生效；放在拼接前逐段跑看不到接缝、对台阶无效。
"""
import argparse
import json
import subprocess
import sys
import time

import numpy as np

BATCH = 16  # 读帧批大小


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate", "-of", "json", path],
        capture_output=True, text=True).stdout
    s = json.loads(out)["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    return int(s["width"]), int(s["height"]), float(num) / float(den)


def iter_frames(path, w, h):
    """逐批产出 (n, w*h*3/2) 的 uint8 帧矩阵，解码进程随即回收。"""
    fsz = w * h * 3 // 2
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo",
                          "-pix_fmt", "yuv420p", "-"],
                         stdout=subprocess.PIPE, bufsize=fsz * BATCH)
    try:
        while True:
            buf = p.stdout.read(fsz * BATCH)
            if not buf:
                break
            n = len(buf) // fsz
            if n == 0:
                break
            yield (np.frombuffer(buf[:n * fsz], dtype=np.uint8)
                   .reshape(n, fsz).copy())
    finally:
        p.stdout.close()
        p.wait()


def lift_y(seg, yf, delta):
    """只抬 Y 平面，U/V 不动。

    输出是 uint8，所以 delta 实际只能按整灰阶生效：+2.47 与 +2 编码后字节相同
    （x+2.47 截断 = x+2）。台阶因此最小可控粒度是 1 灰阶，别指望小数微调。
    """
    delta = int(round(delta))
    if delta == 0:
        return seg
    s = seg.astype(np.int16)
    s[:, :yf] += delta
    np.clip(s, 0, 255, out=s)
    return s.astype(np.uint8)


def blend_seam(tail, head, k, sf):
    """对称交叉混合：i=0 离接缝最近，权重最偏本段。

    tail/head 长度都是 k，返回时间正序的两块新帧。
    """
    nt, nh = [], []
    for i in range(k):
        w = 1.0 - sf / (i + 1)          # sf=0.25 -> 0.75, 0.875
        a = tail[i].astype(np.float32)
        b = head[i].astype(np.float32)
        nt.append(np.clip(w * a + (1 - w) * b, 0, 255).astype(np.uint8))
        nh.append(np.clip((1 - w) * a + w * b, 0, 255).astype(np.uint8))
    return np.stack(nt), np.stack(nh)


def load_seg(path, w, h):
    return np.concatenate(list(iter_frames(path, w, h)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", help="按时间顺序的分段 mp4")
    ap.add_argument("--audio", required=True, help="完整原始音轨（不切片，直接整条合入）")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--lift", type=int, default=2)
    ap.add_argument("--auto-lift", action="store_true")
    ap.add_argument("--blend", type=int, default=4)
    ap.add_argument("--sf", type=float, default=0.25)
    ap.add_argument("--denoise", type=float, default=3.0,
                    help="时间轴降噪强度（0 关闭）；必须整条应用，不能分段跑")
    ap.add_argument("--crf", type=int, default=12)
    ap.add_argument("--preset", default="slow")
    ap.add_argument("--tune", default="film")
    ap.add_argument("--fps", type=float, default=0.0)
    args = ap.parse_args()

    w, h, fps = probe(args.parts[0])
    fps = args.fps or fps
    yf = w * h
    n_parts = len(args.parts)
    print(f"输出 {w}x{h} @ {fps:g} fps，{n_parts} 段", file=sys.stderr)

    if args.lift and not args.auto_lift and n_parts > 4:
        print(f"注意: --lift {args.lift} 是线性阶梯，第 {n_parts} 段会被抬到 "
              f"+{args.lift * (n_parts - 1)} 灰阶（几乎肯定过曝）。长片请用 --auto-lift。",
              file=sys.stderr)
    for p in args.parts:
        ww, hh, _ = probe(p)
        if (ww, hh) != (w, h):
            sys.exit(f"分段尺寸不一致: {p} 是 {ww}x{hh}，首段 {w}x{h}")

    cmd = ["ffmpeg", "-y", "-v", "error",
           "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}",
           "-r", f"{fps:g}", "-i", "-",
           "-i", args.audio]
    if args.denoise > 0:
        d = f"{args.denoise:g}"
        cmd += ["-vf", f"hqdn3d=0:0:{d}:{d}"]
    cmd += ["-map", "0:v", "-map", "1:a", "-shortest",
            "-c:v", "libx264", "-crf", str(args.crf), "-preset", args.preset,
            "-tune", args.tune, "-x264-params", "aq-mode=3",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", args.out]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    k = args.blend // 2
    pending = None          # 上一段末尾 k 帧，等下一段首帧到了才能定权重
    prev_last = None        # 上一段最后一帧（auto-lift 用）
    written = 0
    t0 = time.time()

    def put(a):
        nonlocal written
        if a is None or not len(a):
            return
        enc.stdin.write(np.ascontiguousarray(a).tobytes())
        written += len(a)

    try:
        for i, part in enumerate(args.parts):
            seg = load_seg(part, w, h)
            if len(seg) <= k:
                sys.exit(f"--blend {args.blend} 太大，{part} 只有 {len(seg)} 帧")

            if i > 0:
                if args.auto_lift:
                    delta = (prev_last[:yf].astype(np.float32).mean()
                             - seg[0][:yf].astype(np.float32).mean())
                else:
                    delta = args.lift * i
                if delta:
                    seg = lift_y(seg, yf, delta)
                print(f"  段[{i}] 亮度 {delta:+.2f}", file=sys.stderr)

            body = seg
            if pending is not None:
                nt, nh = blend_seam(pending, seg[:k], k, args.sf)
                put(nt)
                put(nh)
                body = seg[k:]
                for j in range(k):
                    ww = 1.0 - args.sf / (j + 1)
                    print(f"  缝边 {j}: 尾={ww:.2f}A+{1 - ww:.2f}B ; "
                          f"首={1 - ww:.2f}A+{ww:.2f}B", file=sys.stderr)

            prev_last = seg[-1]
            if i == n_parts - 1:
                put(body)
                pending = None
            else:
                put(body[:-k])
                pending = body[-k:]

            el = time.time() - t0
            print(f"  段 {i + 1}/{n_parts} {len(seg)} 帧，累计 {written} 帧 "
                  f"({written / fps:.1f}s)，{el:.0f}s", file=sys.stderr)
    finally:
        enc.stdin.close()
        rc = enc.wait()
    if rc != 0:
        sys.exit(f"编码失败，退出码 {rc}")

    print(f"完成 -> {args.out}  总帧数 {written}，时长 {written / fps:.3f}s，"
          f"用时 {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
