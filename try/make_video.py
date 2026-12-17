#!/usr/bin/env python3
"""一条命令跑完整条数字人流水线：切音频 -> 逐段渲染 -> 亮度校正 + 接缝混合 -> 拼接 -> 质检。

用法:
    python make_video.py --image ref.png --audio speech.wav -o out/final.mp4
    python make_video.py ... --dry-run        # 只打印将要执行的命令，不跑
    python make_video.py ... --resume         # 断点续跑：已有的段直接跳过（长片必用）

**什么时候才该用它**：需要把参考图的构图锁死，或者长度超过单趟能稳的范围。
15 秒以内 tela 默认就是单趟（不用拼接、不开窗），直接：

    python render.py --image ref.png --audio speech.wav --seconds 15.1 -o out.mp4

单趟的问题只在构图与长片位置编码：短片贴参考图，长片会按提示词的镜头描述铺开，
且单趟不开窗时滚动 RoPE 没启用，末段会漂。

成本（RTX 4070 12 GB / 544×960 / 4 步 / int8）：约 9 秒机时换 1 秒成片，
20 分钟成片 ≈ 3.1 小时。见 docs/longvideo.md。
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from render import grid_frames, grid_frames_nearest  # noqa: E402

FPS = 24


def dur_of(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", path], capture_output=True, text=True).stdout
    return float(out.strip())


def run(cmd, dry):
    joined = " ".join(cmd)
    print("  $ " + (joined if (dry or len(joined) < 160) else " ".join(cmd[:3]) + " ..."),
          file=sys.stderr)
    if dry:
        return
    r = subprocess.run(cmd)
    if r.returncode != 0:
        sys.exit(f"失败: {cmd[0]}")


def px_of(size):
    w, h = size.lower().split("x")
    return int(w) * int(h)


def hms(s):
    s = int(round(s))
    return f"{s // 3600}h{s % 3600 // 60:02d}m{s % 60:02d}s" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--ref2", default="",
                    help="第二张参考图（<Picture 2>），通常给一张清晰无遮挡的人脸")
    ap.add_argument("--audio", required=True, help="完整音轨；脚本自己切，不要手工切")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--seconds", type=float, default=5.17, help="每段目标时长")
    ap.add_argument("--segments", type=int, default=0, help="段数，默认按音频时长自动")
    ap.add_argument("--size", default="544x960")
    ap.add_argument("--prompt", default="",
                    help="默认用 prompts/prompt_refa2v_tight.txt（按当前参考图写的）")
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--lift", type=int, default=2)
    ap.add_argument("--auto-lift", action="store_true", help="逐缝对齐亮度（段数 >4 时自动开启）")
    ap.add_argument("--blend", type=int, default=4)
    ap.add_argument("--extra", default="", help="透传给 tela 的额外参数，如 \"--spark on\"")
    ap.add_argument("--work", default="", help="中间文件目录，默认 <out>_work/")
    ap.add_argument("--resume", action="store_true", help="跳过已存在的分段（断点续跑）")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    prompt = args.prompt or os.path.normpath(
        os.path.join(HERE, "..", "prompts", "prompt_refa2v_tight.txt"))
    total = dur_of(args.audio)

    # 段长先吸附到 17k+5 网格（取最近值）。均分后再 floor 会让每段都短一截
    # （5.0 s -> 107 帧 = 4.46 s），几十段下来音频被截掉好几秒。
    frames = grid_frames_nearest(args.seconds)
    segdur = frames / FPS
    n = args.segments or max(1, math.ceil(total / segdur - 1e-9))
    # 尾段不足 22 帧（0.9 s）时少切一段，把那点音频并进末段：
    # 22 帧的单位成本是 124 帧的 4 倍，而且 5 帧的片子没法看。
    while n > 1 and (total - (n - 1) * segdur) * FPS < 22:
        n -= 1
    tail = max(total - (n - 1) * segdur, 0.0)
    tail_frames = grid_frames(tail) if n > 1 else grid_frames(total)
    if tail_frames < 22:
        print(f"注意: 尾段只有 {tail_frames} 帧（{tail_frames / FPS:.2f}s），单位成本最高。"
              f"调 --seconds 让音频整除能避免，见 docs/longvideo.md §2", file=sys.stderr)
    out_dur = (n - 1) * segdur + tail_frames / FPS

    work = args.work or os.path.splitext(args.out)[0] + "_work"
    os.makedirs(work, exist_ok=True)
    # 实测标定（RTX 4070 12G / 4 步 / int8）：480x864 124 帧 34.8s（0.248 s/帧），
    # 544x960 124 帧 47.6s（0.348），576x1024 124 帧 54.0s（0.403）——每帧成本随像素
    # 涨得比线性略快。固定开销首段约 4s，续接段多 6s（--first-frame 多一次视频 VAE 编码）。
    px = px_of(args.size)
    slope = 0.248 + 0.100 * (px - 480 * 864) / 107520
    est = (4 + slope * frames) + (n - 1) * (10 + slope * frames)
    print(f"音轨 {total:.3f}s -> {n} 段（前 {n - 1} 段 {frames} 帧 / {segdur:.3f}s，"
          f"末段 {tail_frames} 帧 / {tail_frames / FPS:.3f}s）；成片 {out_dur:.2f}s，"
          f"机器时间约 {hms(est)}", file=sys.stderr)
    if n > 4 and not args.auto_lift:
        print("段数 > 4，自动改用 --auto-lift（线性 +2i 在长片上会累计过曝）", file=sys.stderr)
        args.auto_lift = True

    parts, prev_last, t0, done, skipped = [], "", time.time(), 0, 0
    for i in range(n):
        part = os.path.join(work, f"part{i + 1}.mp4")
        parts.append(part)
        last_png = os.path.splitext(part)[0] + ".last.png"
        if args.resume and os.path.exists(part) and os.path.exists(last_png):
            prev_last = last_png
            skipped += 1
            print(f"  跳过已存在的 part{i + 1}", file=sys.stderr)
            continue

        start = i * segdur
        is_last = i == n - 1
        f_i = tail_frames if is_last else frames
        d = f_i / FPS          # 音轨切片跟着帧数走，别让音频比视频长（--audio forced 按音轨长度算 ref_t）
        wav = os.path.join(work, f"seg{i + 1}.wav")
        run(["ffmpeg", "-y", "-v", "error", "-i", args.audio,
             "-ss", f"{start:.3f}", "-t", f"{d:.3f}",
             "-c:a", "pcm_s16le", wav], args.dry_run)

        cmd = [sys.executable, os.path.join(HERE, "render.py"),
               "--image", args.image, "--audio", wav,
               "--frames", str(f_i), "--size", args.size,
               "--prompt", prompt, "--seed", str(args.seed),
               "--save-last", "-o", part]
        if args.ref2:
            cmd += ["--ref2", args.ref2]
        if prev_last:
            cmd += ["--first-frame", prev_last]
        if args.extra:
            cmd += ["--extra", args.extra]
        if args.dry_run:
            cmd.append("--dry-run")
        run(cmd, args.dry_run)
        prev_last = last_png
        done += 1
        if not args.dry_run and done:
            el = time.time() - t0
            eta = el / done * (n - done - skipped)
            print(f"  [{done + skipped}/{n}] 已用 {hms(el)}，剩余约 {hms(eta)}",
                  file=sys.stderr)

    stitch = [sys.executable, os.path.join(HERE, "stitch.py")] + parts + [
        "--audio", args.audio, "--lift", str(args.lift),
        "--blend", str(args.blend), "-o", args.out]
    if args.auto_lift:
        stitch.insert(-1, "--auto-lift")
    run(stitch, args.dry_run)

    if not args.dry_run:
        print("\n完成。质检:", file=sys.stderr)
        run([sys.executable, os.path.join(HERE, "probe.py"), args.out,
             "--every", str(frames)], False)


if __name__ == "__main__":
    main()
