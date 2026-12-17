#!/usr/bin/env python3
"""Film 控制台：本机网页服务，填参数出片，实时看状态。

  python scripts/film_server.py            # http://127.0.0.1:8787
  python scripts/film_server.py --port 9000

接口：
  GET  /              控制台页面
  GET  /api/defaults  预设与默认值
  POST /api/validate  分辨率/路径校验（填表实时调用）
  POST /api/upload    上传文件 -> uploads/
  POST /api/imagegen/start   Ideogram 生图/改图（后台单任务）
  GET  /api/imagegen/status  图片生成状态/结果
  POST /api/imagegen/stop    停止图片生成
  POST /api/imagegen/use     缩放裁切所选图片到 refs/ 并返回路径
  GET  /api/configs   config/ 下的配置列表
  POST /api/config/save  保存生成配置 -> config/<name>.json
  GET  /api/config/load  读取 config/<name>.json
  GET  /api/generate/existing  查询该 tag 已有的生成窗口/过程文件
  POST /api/generate/clean     清理该 tag 的生成过程文件（保留母版）
  POST /api/start     启动任务（make_film.py 子进程，单任务槽）
  GET  /api/status    阶段/进度/日志/GPU
  POST /api/stop      结束当前任务进程树
  GET  /api/media     预览产物（限工作台目录与上传目录）
"""
import json
import math
import os
import re
import secrets
import subprocess
import sys
import threading
import time

from flask import Flask, request, jsonify, send_file, Response
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
UPLOADS = os.path.join(ROOT, "uploads")
JOBS = os.path.join(ROOT, "jobs")
CONFIG = os.path.join(ROOT, "config")
os.makedirs(UPLOADS, exist_ok=True)
os.makedirs(JOBS, exist_ok=True)
os.makedirs(CONFIG, exist_ok=True)

if HERE not in sys.path:
    sys.path.insert(0, HERE)
from film_common import (clean_generate_process, effective_segments,  # noqa: E402
                         first_end_index, first_start_index,
                         load_meta, normalize_selflift_scale, normalize_tag,
                         plan_timeline, resolve_meta_video, tag_from_video, work_dir)
from mod_generate import RESUME_FORMAT as GEN_RESUME_FORMAT  # noqa: E402
import render as render_mod  # noqa: E402
import model_settings  # noqa: E402
import mod_scale_crop  # noqa: E402

ALLOWED_MEDIA_ROOTS = [ROOT, UPLOADS, os.path.expanduser("~/Downloads")]
FPS = 24
BASE_PX = 768 * 1344          # 实测基准 1.13 s/帧
SEC_PER_FRAME = 1.13
MAX_PX = 2_000_000            # 超过拒绝（本机未验证区，且 12 GB 卡有风险）
# 疑似空转卡死判定：功耗 <60W 且温度 <50°C 连续保持 5s 才提示
GPU_STUCK_POWER = 60.0
GPU_STUCK_TEMP = 50.0
GPU_STUCK_HOLD = 5.0
# 分辨率预设：横竖版直接体现在尺寸（宽x高）里，下拉直选；另有自由输入框。
# size 保持 "宽x高" 小写 x，与 make_film.py 的 split("x") 解析一致。
DEFAULT_SIZE = "544x960"
IMAGE_TELA = render_mod.TELA
IMAGE_MAX_PX = 4096 * 4096
IMAGE_MIN_SIDE = 256
IMAGE_MAX_SIDE = 8192
IMAGE_MAX_ASPECT = 6.0
SIZE_PRESETS = [
    {"size": "1344x768", "orient": "landscape", "label": "横版 16:9", "note": "官方 4:7 横 · 脸部最好"},
    {"size": "960x544",  "orient": "landscape", "label": "横版 16:9", "note": "快档 ×0.55 耗时 · 细节降档"},
    {"size": "864x480",  "orient": "landscape", "label": "横版 16:9", "note": "480p · 最接近 16:9 · 更省显存"},
    {"size": "768x1344", "orient": "portrait",  "label": "竖版 9:16", "note": "官方 4:7 · 脸部最好（耗时约 ×2）"},
    {"size": "544x960",  "orient": "portrait",  "label": "竖版 9:16", "note": "默认 · 快档 ×0.55 耗时 · 细节降档"},
    {"size": "480x864",  "orient": "portrait",  "label": "竖版 9:16", "note": "480p · 最接近 16:9 · 更省显存"},
]

# 提示词模式模板：两种场景（说话/唱歌），原音频 1:1 复用、无复杂动作控制。
# 固定段直接默认填好；随参考图变化的部分以【】给出填写说明，由用户替换。
PROMPT_MODES = {
    "speak": {
        "label": "说话",
        "s1": """<Picture 1> serves as the visual and shot-planning reference for [Shot 1]: 【按参考图填写：景别（如 vertical tight close-up）、人物位置、构图边界（哪部分出画）、背景、光线】; it is not a literal video frame.
<Subject 1> is the person in <Picture 1>: 【按参考图填写：发型发色、服饰（逐件写剪裁颜色材质）、配饰、手持物与姿态】.
<Audio 1> is the complete source audio reused 1:1 as the target video's complete final audio track; it is real human speech.""",
        "s2": "[reference generation + audio reuse] 【一句话概括：谁在什么构图里说话；Picture 1 定画面，Audio 1 定音轨】.",
        "s3": """<Picture 1> (shot-planning reference for [Shot 1]): fully_preserved - the framing, subject placement, background and lighting remain consistent; it is not a literal frame.
<Subject 1> (appears in [Shot 1]): fully_preserved - facial identity, hair, outfit, accessories and pose describe the reference.
<Audio 1>: fully_copy - the target video's final audio track is the reference audio reused 1:1.""",
        "s4": """[Shot 1] Static Shot. 【按参考图填写：景别、人物位置、手部姿态】，全程保持与 <Picture 1> 相同的 scale / head height / placement，出画边界一致. <Subject 1> speaks with lip motion and facial timing fully synchronized to <Audio 1>, reproducing the exact speech from that track. Only face and lips move naturally; 【按参考图填写：保持的姿态】. No camera move, no zoom out, no cut, no new subject or object enters the frame. face, hair, outfit and background stay completely unchanged.""",
        "s5": "Quiet room tone sits beneath clear close-miked speech, with no music.",
        "music": "N/A",
    },
    "sing": {
        "label": "唱歌",
        "s1": """<Picture 1> serves as the visual and shot-planning reference for [Shot 1]: 【按参考图填写：景别（如 vertical three-quarter-body stage shot）、人物位置、构图边界（哪部分出画）、背景、光线】; it is not a literal video frame.
<Subject 1> is the person in <Picture 1>: 【按参考图填写：发型发色、服饰（逐件写剪裁颜色材质）、配饰、手持物与姿态；如双手握麦克风架】.
<Audio 1> is the complete source audio reused 1:1 as the target video's complete final audio track; it is a real human singing a melodic lead vocal over a music backing.""",
        "s2": "[reference generation + audio reuse] 【一句话概括：谁在什么构图里唱歌；Picture 1 定画面，Audio 1 定音轨】.",
        "s3": """<Picture 1> (shot-planning reference for [Shot 1]): fully_preserved - the framing, subject placement, background and lighting remain consistent; it is not a literal frame.
<Subject 1> (appears in [Shot 1]): fully_preserved - facial identity, hair, outfit, accessories and pose describe the reference.
<Audio 1>: fully_copy - the target video's final audio track is the reference audio reused 1:1.""",
        "s4": """[Shot 1] Static Shot. 【按参考图填写：景别、人物位置、手部姿态】，全程保持与 <Picture 1> 相同的 scale / head height / placement，出画边界一致. Wherever a lead vocal is audible in <Audio 1>, <Subject 1> sings it, lips and jaw moving in full synchronization with the vocal line; instrumental only → lips stay closed, performing with breathing, nodding and gentle shoulder sway. 【按参考图填写：保持的姿态】. No camera move, no zoom out, no cut, no new subject enters the frame. face, hair, outfit and background stay completely unchanged.""",
        "s5": "A close-miked lead vocal sits on top of the music backing from <Audio 1>, with quiet room tone beneath.",
        "music": "The music backing audible in <Audio 1> is part of the reused track; no additional music is added.",
    },
}
DEFAULT_PROMPT_MODE = "speak"

# 三个可独立运行的生产模块：
#   generate 生成（音频预处理 + 参考图 + 窗口化渲染 -> 母版）
#   qc       画面质检修复（质检 + 自动修复）
#   deliver  缩放裁剪（可选 RelayVSR + Lanczos 缩放/裁切 + 交付编码）
# 产物按 tag 通过 out/film_<tag>_work/meta.json 衔接。
MODULES = {
    "generate": {"label": "生成", "script": "mod_generate.py",
                 "steps": ["音频预处理", "参考图", "窗口化渲染"]},
    "qc": {"label": "画面质检修复", "script": "mod_qc_repair.py",
           "steps": ["画面质检", "自动修复"]},
    "deliver": {"label": "缩放裁剪", "script": "mod_scale_crop.py",
                "steps": ["缩放裁剪编码"]},
}

# 示例配置：一键填入 refs 资源与针对 example.png 写好的提示词。
# 只定义随场景变化的 s1/s2/s4；s3/s5/music 沿用 PROMPT_MODES 的固定段。
REFS = os.path.join(ROOT, "refs")
EXAMPLE_CONFIG = {
    "image": os.path.join(REFS, "example.png"),
    "audio": {"speak": os.path.join(REFS, "talk.wav"),
              "sing": os.path.join(REFS, "sing.wav")},
    "scenes": {
        "speak": {
            "s1": """<Picture 1> serves as the visual and shot-planning reference for [Shot 1]: vertical medium close-up, a young woman centered and facing the camera, both hands raised holding the brim of her cowboy hat, cropped just above the knees, against a sunlit gray concrete wall with warm light and soft shadow; it is not a literal video frame.
<Subject 1> is the person in <Picture 1>: a young East Asian woman with shoulder-length straight black hair and bangs, warm amber eyes, smiling gently; a worn brown suede cowboy hat with a wide brim and a feather tucked at the side, held by both hands; a brown leather strapless tube top, blue denim shorts, a studded brown leather belt, a leather thigh garter, and feather drop earrings.
<Audio 1> is the complete source audio reused 1:1 as the target video's complete final audio track; it is real human speech.""",
            "s2": "[reference generation + audio reuse] A smiling young woman in a worn brown cowboy hat and leather top, held in a vertical medium close-up against a sunlit gray wall, speaks to camera with the original audio reused 1:1.",
            "s4": """[Shot 1] Static Shot. Vertical medium close-up, the woman centered facing camera, both hands holding the brim of her cowboy hat, cropped just above the knees, with the same scale / head height / placement as <Picture 1> and identical out-of-frame boundaries. <Subject 1> speaks with lip motion and facial timing fully synchronized to <Audio 1>, reproducing the exact speech from that track. Only face and lips move naturally; both hands stay holding the hat brim, torso and legs remain still. No camera move, no zoom out, no cut, no new subject or object enters the frame. face, hair, outfit and background stay completely unchanged.""",
        },
        "sing": {
            "s1": """<Picture 1> serves as the visual and shot-planning reference for [Shot 1]: vertical medium close-up, a young woman centered and facing the camera, both hands raised holding the brim of her cowboy hat, cropped just above the knees, against a sunlit gray concrete wall with warm light and soft shadow; it is not a literal video frame.
<Subject 1> is the person in <Picture 1>: a young East Asian woman with shoulder-length straight black hair and bangs, warm amber eyes, smiling gently; a worn brown suede cowboy hat with a wide brim and a feather tucked at the side, held by both hands; a brown leather strapless tube top, blue denim shorts, a studded brown leather belt, a leather thigh garter, and feather drop earrings.
<Audio 1> is the complete source audio reused 1:1 as the target video's complete final audio track; it is a real human singing a melodic lead vocal over a music backing.""",
            "s2": "[reference generation + audio reuse] A smiling young woman in a worn brown cowboy hat and leather top, held in a vertical medium close-up against a sunlit gray wall, sings to camera with the original audio reused 1:1.",
            "s4": """[Shot 1] Static Shot. Vertical medium close-up, the woman centered facing camera, both hands holding the brim of her cowboy hat, cropped just above the knees, with the same scale / head height / placement as <Picture 1> and identical out-of-frame boundaries. Wherever a lead vocal is audible in <Audio 1>, <Subject 1> sings it, lips and jaw moving in full synchronization with the vocal line; instrumental only -> lips stay closed, performing with breathing, nodding and gentle shoulder sway. Both hands stay holding the hat brim, torso and legs remain still. No camera move, no zoom out, no cut, no new subject enters the frame. face, hair, outfit and background stay completely unchanged.""",
        },
    },
}

app = Flask(__name__)
JOB = {"proc": None, "log": [], "started": 0, "tag": "", "mode": "", "module": "",
       "stage": 0, "stage_total": 0, "frames": 0, "est_sec": 0, "final": "",
       "returncode": None, "win_total": 0, "gpu_bad_since": None,
       "relayvsr": False, "log_file": "", "model_quant": "",
       "language_quant": "", "spark": None}
IMAGE_JOB = {"id": 0, "proc": None, "log": [], "started": 0.0, "returncode": None,
             "image": "", "error": "", "mode": "", "seed": None, "size": "",
             "prompt": ""}
IMAGE_LOCK = threading.Lock()
FLOW_LOCK = threading.Lock()


def grid_frames(duration):
    return math.ceil(duration * FPS / 17) * 17 + 5


def ffprobe_duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "csv=p=0", path], capture_output=True, text=True)
    return float(r.stdout.strip())


def validate_size(size):
    """返回 {ok, errors[], warnings[], infos[], px, ratio, orient}"""
    size = (size or "").strip().lower()
    m = re.fullmatch(r"(\d+)x(\d+)", size)
    if not m:
        return {"ok": False, "errors": ["格式应为 宽x高，如 544x960"], "warnings": []}
    w, h = int(m.group(1)), int(m.group(2))
    errors, warnings, infos = [], [], []
    if w % 32 or h % 32:
        errors.append(f"边长必须是 32 的倍数（{w} 和/或 {h} 不是）")
    px = w * h
    ratio = w / h
    # 与两档画幅比偏差
    dev_p = abs(ratio - 9 / 16) / (9 / 16) * 100
    dev_l = abs(ratio - 16 / 9) / (16 / 9) * 100
    orient = "portrait" if h > w else "landscape"
    if min(dev_p, dev_l) > 5:
        infos.append(f"宽高比 {ratio:.3f}，与 9:16（差 {dev_p:.1f}%）和 16:9（差 {dev_l:.1f}%）都偏离较远，"
                     f"交付时将按{'竖' if h > w else '横'}版裁切")
    else:
        infos.append(f"宽高比 {ratio:.3f} · {'竖版 9:16' if h > w else '横版 16:9'} 交付")
    ratio_px = px / BASE_PX
    if px > MAX_PX:
        errors.append(f"面积 {px/1e6:.2f} MP 超出本机已验证范围（上限 2.0 MP），"
                      f"12 GB 卡有大帧风险，请降档或先降采样")
    elif px > BASE_PX:
        warnings.append(f"面积 {px/1e6:.2f} MP 超出实测基准（1.03 MP），"
                        f"耗时约 ×{ratio_px:.1f}，未在本机长片验证过")
    return {"ok": not errors, "errors": errors, "warnings": warnings, "infos": infos,
            "px": px, "ratio": round(ratio_px, 2), "orient": orient}


def _unique_path(directory, stem, ext=".png"):
    """选一个不存在的目标名；同名时自动追加 _2、_3……"""
    stem = re.sub(r"[^\w.\-\u4e00-\u9fff]", "_", str(stem or "image"))[:80] or "image"
    candidate = os.path.join(directory, stem + ext)
    n = 2
    while os.path.exists(candidate):
        candidate = os.path.join(directory, f"{stem}_{n}{ext}")
        n += 1
    return candidate


def _validate_imagegen_size(size):
    m = re.fullmatch(r"(\d+)x(\d+)", (size or "").strip().lower())
    if not m:
        return None, "图片尺寸格式应为 宽x高"
    w, h = int(m.group(1)), int(m.group(2))
    if w % 16 or h % 16:
        return None, "图片边长必须是 16 的倍数"
    if min(w, h) < IMAGE_MIN_SIDE or max(w, h) > IMAGE_MAX_SIDE:
        return None, f"图片边长必须在 {IMAGE_MIN_SIDE}~{IMAGE_MAX_SIDE} 像素之间"
    if w * h > IMAGE_MAX_PX:
        return None, "图片面积超过 16.7 MP 上限"
    if max(w / h, h / w) > IMAGE_MAX_ASPECT:
        return None, "图片宽高比不能超过 6:1"
    return (w, h), ""


def _imagegen_append_log(job_id, line):
    with IMAGE_LOCK:
        if IMAGE_JOB.get("id") != job_id:
            return
        log = IMAGE_JOB.setdefault("log", [])
        log.append(line)
        if len(log) > 120:
            del log[:-120]


def _imagegen_reader(proc, job_id, out_path):
    try:
        for raw in proc.stdout:
            _imagegen_append_log(job_id, raw.rstrip("\r\n"))
    except Exception as e:  # 读日志线程不能把进程结果弄丢
        _imagegen_append_log(job_id, f"[reader] {e}")
    try:
        rc = proc.wait()
    except Exception:
        rc = -1
    with IMAGE_LOCK:
        if IMAGE_JOB.get("id") != job_id:
            return
        IMAGE_JOB["returncode"] = rc
        IMAGE_JOB["proc"] = None
        good = rc == 0 and os.path.isfile(out_path) and os.path.getsize(out_path) > 0
        if good:
            IMAGE_JOB["image"] = out_path.replace("\\", "/")
            IMAGE_JOB["error"] = ""
        else:
            IMAGE_JOB["image"] = ""
            lines = [x.strip() for x in IMAGE_JOB.get("log") or [] if x.strip()]
            tail = re.sub(r"\x1b\[[0-9;?]*[ -/]*[@-~]", "", lines[-1])[-300:] if lines else ""
            IMAGE_JOB["error"] = tail or ("未找到生成图片" if rc == 0 else f"Tela 退出码 {rc}")


def _stop_imagegen_for_video():
    """视频流程启动前强制结束生图/改图进程并等它退出（释放图片模型显存）。"""
    with IMAGE_LOCK:
        proc = IMAGE_JOB.get("proc")
    if proc is None:
        return True
    if proc.poll() is None:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       capture_output=True)
    try:
        proc.wait(timeout=8)
    except Exception:
        return False
    # 等 reader 线程看到进程结束、清掉 proc，确保不会与主任务交错写状态。
    for _ in range(50):
        with IMAGE_LOCK:
            if IMAGE_JOB.get("proc") is None:
                return True
        time.sleep(0.1)
    return proc.poll() is not None


def _relay_cli_args(relay):
    """把生成界面的 RelayVSR 设置转换成 mod_scale_crop 的参数并校验。"""
    if relay in (None, "", {}):
        return []
    if not isinstance(relay, dict):
        raise ValueError("RelayVSR 参数格式错误")
    if not relay.get("enabled"):
        return []
    scale = str(relay.get("scale") or "x2").strip().lower()
    if scale not in ("x2", "x4"):
        raise ValueError("RelayVSR 模型倍率只能是 x2 或 x4")
    raw_detail = relay.get("detail", "")
    if raw_detail in (None, ""):
        detail = 1.0
    else:
        try:
            detail = float(raw_detail)
        except (TypeError, ValueError):
            raise ValueError("RelayVSR detail 必须是 0~1 的数字")
        if not math.isfinite(detail) or not 0.0 <= detail <= 1.0:
            raise ValueError("RelayVSR detail 必须在 0~1 之间")
    raw_interval = relay.get("interval", "")
    if raw_interval in (None, ""):
        interval = 15
    else:
        try:
            fi = float(raw_interval)
            if not math.isfinite(fi) or not fi.is_integer():
                raise ValueError
            interval = int(fi)
        except (TypeError, ValueError):
            raise ValueError("RelayVSR interval 必须是 ≥1 的整数")
        if interval < 1:
            raise ValueError("RelayVSR interval 必须是 ≥1 的整数")
    quant = str(relay.get("quant") or "auto").strip().lower()
    if quant not in ("auto", "int8"):
        raise ValueError("RelayVSR 权重精度只支持 auto 或 int8（当前 x2/x4 权重为 INT8 预量化）")
    args = ["--relayvsr", scale,
            "--relayvsr-detail", f"{detail:g}",
            "--relayvsr-interval", str(interval)]
    if quant == "int8":
        args += ["--relayvsr-quant", "int8"]
    return args


def stage_from_line(line):
    m = re.match(r"\[(\d+)/(\d+)\]", line)
    if not m:
        return 0, 0
    return int(m.group(1)), int(m.group(2))


def new_job_log_path(tag, mode, started=None):
    """每次运行一个独立日志：jobs/<tag>/<YYYYMMDD_HHMMSS>_<mode>.log，不覆盖旧日志。"""
    d = os.path.join(JOBS, tag)
    os.makedirs(d, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(started or time.time()))
    base = f"{stamp}_{mode or 'job'}"
    path = os.path.join(d, base + ".log")
    seq = 2
    while os.path.exists(path):
        path = os.path.join(d, f"{base}_{seq}.log")
        seq += 1
    return path


def job_log_header(tag, module, mode, started, cmd):
    return ("=== tela workbench job ===\n"
            f"started: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(started))}\n"
            f"tag: {tag}\nmodule: {module}\nmode: {mode}\n"
            f"command: {subprocess.list2cmdline(cmd)}\n"
            "=== output ===\n")


def reader(proc, tag, log_path=None, header=""):
    log_path = log_path or os.path.join(JOBS, f"{tag}.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    f = open(log_path, "w", encoding="utf-8", errors="replace")
    if header:
        f.write(header); f.flush()
    for raw in proc.stdout:
        line = raw.rstrip("\n")
        JOB["log"].append(line)
        if len(JOB["log"]) > 4000:
            del JOB["log"][:1000]
        f.write(line + "\n"); f.flush()
        st, total = stage_from_line(line)
        if st:
            JOB["stage"] = max(JOB["stage"], st)
            JOB["stage_total"] = total
        if "phase=seq" in line:
            JOB.setdefault("seq", 0); JOB["seq"] += 1
        if "phase=joint" in line:
            JOB.setdefault("joint", 0); JOB["joint"] += 1
        if "decode video_vae" in line:
            JOB["decoding"] = True
        m = (re.search(r"=== (?:完成|产物): (.+?) ===", line)
             or re.search(r"试渲完成 -> (.+)$", line))
        if m:
            JOB["final"] = m.group(1).strip()
    rc = proc.wait()
    JOB["returncode"] = rc
    f.write(f"\n=== finished {time.strftime('%Y-%m-%d %H:%M:%S')} returncode={rc} ===\n")
    f.close()


def gpu_snapshot():
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,temperature.gpu,memory.used",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        u, p, t, m = [x.strip() for x in r.stdout.strip().split(",")]
        return {"util": int(float(u)), "power": float(p), "temp": float(t), "mem": int(float(m))}
    except Exception:
        return None


def render_progress():
    """渲染子阶段粗估：seq 预热 45%，joint 40%，解码 10%。"""
    if not JOB.get("frames"):
        return None
    n_win = max(1, math.ceil((JOB["frames"] - 5) / 102))
    total = n_win * 2
    seq = min(JOB.get("seq", 0) / total, 1.0)
    joint = min(JOB.get("joint", 0) / total, 1.0)
    if JOB.get("decoding"):
        return 0.95
    return min(0.45 * seq + 0.40 * joint + 0.05, 0.94)


@app.get("/")
def index():
    return Response(PAGE, mimetype="text/html")


@app.get("/api/defaults")
def defaults():
    return jsonify({"presets": SIZE_PRESETS, "seed": 20261214, "size": DEFAULT_SIZE,
                    "base_px": BASE_PX, "max_px": MAX_PX,
                    "uploads": UPLOADS, "prompt_modes": PROMPT_MODES,
                    "prompt_mode": DEFAULT_PROMPT_MODE, "example": EXAMPLE_CONFIG,
                    "modules": [{"id": k, "label": v["label"], "steps": v["steps"]}
                                for k, v in MODULES.items()]})


def _model_settings_payload():
    values = model_settings.load_model_paths()
    groups = []
    warnings = []
    for group in model_settings.MODEL_GROUPS:
        fields = []
        for field in group["fields"]:
            path = values.get(field["key"], "")
            exists = bool(path) and os.path.isfile(path)
            size = 0
            if exists:
                try:
                    size = os.path.getsize(path)
                except OSError:
                    exists = False
            fields.append({
                "key": field["key"], "label": field["label"],
                "hint": field.get("hint", ""), "value": path,
                "exists": exists, "size": size,
            })
            if not exists:
                warnings.append(f"{field['label']}（{path or '未选择'}）")
        groups.append({"id": group["id"], "title": group["title"],
                       "hint": group.get("hint", ""), "fields": fields})
    return {"ok": True, "groups": groups, "warnings": warnings}


@app.get("/api/model-settings")
def do_model_settings():
    return jsonify(_model_settings_payload())


@app.post("/api/model-settings")
def do_model_settings_save():
    d = request.get_json(silent=True) or {}
    values = d.get("values") if isinstance(d.get("values"), dict) else d
    if not isinstance(values, dict):
        return jsonify({"error": "模型设置格式错误"}), 400
    try:
        model_settings.save_model_paths(values)
    except (OSError, ValueError) as e:
        return jsonify({"error": f"保存模型路径失败: {e}"}), 500
    payload = _model_settings_payload()
    payload["saved"] = True
    return jsonify(payload)


MODEL_FILE_EXTS = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf")


@app.get("/api/browse")
def do_browse():
    """本地目录/模型文件列表，供设置弹窗手动选择模型路径。"""
    raw = (request.args.get("dir") or "").strip().strip('"')
    if raw:
        d = os.path.normpath(model_settings.normalize_path(raw))
        if os.path.isfile(d):
            d = os.path.dirname(d)
    else:
        d = ""
        for value in model_settings.load_model_paths().values():
            parent = os.path.dirname(value) if value else ""
            if parent and os.path.isdir(parent):
                d = parent
                break
        if not d:
            d = os.path.expanduser("~")
        if not d or not os.path.isdir(d):
            d = ROOT
    if not os.path.isdir(d):
        parent = os.path.dirname(d)
        if parent and os.path.isdir(parent):
            d = parent
        else:
            return jsonify({"error": f"目录不存在: {raw or d}"}), 400
    try:
        entries = list(os.scandir(d))
    except OSError as e:
        return jsonify({"error": f"无法读取目录: {e}"}), 400
    dirs = []
    files = []
    for entry in entries:
        try:
            if entry.is_dir():
                dirs.append({"name": entry.name,
                             "path": entry.path.replace("\\", "/")})
            elif entry.is_file() and entry.name.lower().endswith(MODEL_FILE_EXTS):
                files.append({"name": entry.name,
                              "path": entry.path.replace("\\", "/"),
                              "size": entry.stat().st_size})
        except OSError:
            continue
    dirs.sort(key=lambda x: x["name"].lower())
    files.sort(key=lambda x: x["name"].lower())
    norm = os.path.normpath(d)
    parent = os.path.dirname(norm)
    if os.path.normcase(parent) == os.path.normcase(norm):
        parent = ""
    roots = []
    if os.name == "nt":
        for code in range(ord("A"), ord("Z") + 1):
            root = f"{chr(code)}:/"
            if os.path.isdir(root):
                roots.append(root)
    else:
        roots = ["/"]
    return jsonify({"ok": True, "dir": norm.replace("\\", "/"),
                    "parent": parent.replace("\\", "/") if parent else "",
                    "dirs": dirs, "files": files, "roots": roots})


@app.post("/api/validate")
def do_validate():
    d = request.get_json(force=True)
    v = validate_size(d.get("size", ""))
    # 顺带校验路径
    missing_paths = []
    for key in ("audio", "image"):
        p = (d.get(key) or "").strip()
        if p and not os.path.exists(p):
            v.setdefault("errors", []).append(f"{key} 路径不存在: {p}")
            if p not in missing_paths:
                missing_paths.append(p)
    extra_paths = d.get("paths") if isinstance(d.get("paths"), list) else []
    for raw in extra_paths:
        if not isinstance(raw, str):
            continue
        p = raw.strip()
        if p and not os.path.exists(p) and p not in missing_paths:
            missing_paths.append(p)
    v["missing_paths"] = missing_paths
    return jsonify(v)


@app.post("/api/timeline/plan")
def do_timeline_plan():
    """音频长度 + 期望打点时间 -> 吸附到模型合规切点后的时间线规划。"""
    d = request.get_json(force=True)
    audio = (d.get("audio") or "").strip()
    if not audio or not os.path.exists(audio):
        return jsonify({"ok": False, "error": "音频文件不存在"})
    try:
        duration = ffprobe_duration(audio)
        times = [float(t) for t in (d.get("times") or [])]
    except (ValueError, TypeError):
        return jsonify({"ok": False, "error": "音频时长或打点时间格式错误"})
    plan = plan_timeline(duration, times)
    if not plan:
        return jsonify({"ok": False,
                        "error": "打点位置无法满足模型最小间隔/分段网格，请减少打点或调整位置"})
    return jsonify({"ok": True, **plan})


@app.post("/api/upload")
def do_upload():
    f = request.files.get("file")
    if not f:
        return jsonify({"error": "no file"}), 400
    name = re.sub(r"[^\w.\-\u4e00-\u9fff]", "_", f.filename)[:80]
    path = os.path.join(UPLOADS, f"{int(time.time())}_{name}")
    f.save(path)
    return jsonify({"path": path.replace("\\", "/")})


def _config_filename(raw):
    name = (raw or "").strip()
    if name.lower().endswith(".json"):
        name = name[:-5]
    name = name.strip()
    return re.sub(r"[^\w.\-\u4e00-\u9fff]", "_", name)[:80]


@app.get("/api/configs")
def do_configs():
    try:
        os.makedirs(CONFIG, exist_ok=True)
        items = []
        for name in os.listdir(CONFIG):
            if not name.lower().endswith(".json"):
                continue
            path = os.path.join(CONFIG, name)
            if not os.path.isfile(path):
                continue
            try:
                mt = os.path.getmtime(path)
            except OSError:
                continue
            items.append({
                "name": name,
                "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mt)),
                "_mt": mt,
            })
        items.sort(key=lambda x: x["_mt"], reverse=True)
        for item in items:
            item.pop("_mt", None)
    except OSError as e:
        return jsonify({"error": f"读取配置目录失败: {e}"}), 500
    return jsonify({"configs": items})


@app.post("/api/config/save")
def do_config_save():
    d = request.get_json(silent=True)
    if not isinstance(d, dict):
        return jsonify({"error": "请求格式错误"}), 400
    base = _config_filename(d.get("name"))
    if not base:
        return jsonify({"error": "请填写配置文件名"}), 400
    config = d.get("config")
    if not isinstance(config, dict):
        return jsonify({"error": "配置内容格式错误"}), 400
    fname = base + ".json"
    path = os.path.join(CONFIG, fname)
    if os.path.exists(path) and not bool(d.get("overwrite")):
        return jsonify({"error": "配置已存在", "exists": True, "name": fname}), 409
    doc = dict(config)
    doc["version"] = 1
    doc["module"] = "generate"
    doc["saved_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    try:
        text = json.dumps(doc, ensure_ascii=False, indent=2)
    except (TypeError, ValueError):
        return jsonify({"error": "配置无法保存为 JSON"}), 400
    if len(text) > 2_000_000:
        return jsonify({"error": "配置过大（超过 2 MB）"}), 400
    try:
        os.makedirs(CONFIG, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except OSError as e:
        return jsonify({"error": f"保存失败: {e}"}), 500
    return jsonify({"ok": True, "name": fname, "path": "config/" + fname})


@app.get("/api/config/load")
def do_config_load():
    name = (request.args.get("name") or "").strip()
    if not name or os.path.basename(name) != name or not name.lower().endswith(".json"):
        return jsonify({"error": "配置文件名无效"}), 400
    path = os.path.join(CONFIG, name)
    if not os.path.isfile(path):
        return jsonify({"error": "配置不存在"}), 404
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as e:
        return jsonify({"error": f"读取配置失败: {e}"}), 400
    if not isinstance(data, dict):
        return jsonify({"error": "配置文件格式错误"}), 400
    return jsonify({"ok": True, "name": name, "config": data})


def _generate_existing_info(tag):
    """汇总某 tag 的生成过程文件，供加载配置/开始前询问续跑或重新开始。"""
    work = work_dir(tag)
    info = {"tag": tag, "existing": False, "resumable": False,
            "done": 0, "total": None, "manifest": False,
            "window_files": 0, "legacy_parts": 0}
    if not os.path.isdir(work):
        return info
    windir = os.path.join(work, "windows")
    segdir = os.path.join(work, "segments")
    manifest = None
    try:
        with open(os.path.join(windir, "resume.json"), encoding="utf-8") as fh:
            manifest = json.load(fh)
    except (OSError, ValueError):
        manifest = None
    if (isinstance(manifest, dict)
            and manifest.get("format") == GEN_RESUME_FORMAT
            and isinstance(manifest.get("windows"), list)):
        info["manifest"] = True
        info["total"] = len(manifest["windows"])
        for w in manifest["windows"]:
            if not isinstance(w, dict):
                continue
            out = w.get("output") or ""
            try:
                ok = (w.get("done") is True and bool(out)
                      and os.path.isfile(out) and os.path.getsize(out) > 0)
            except OSError:
                ok = False
            if ok:
                info["done"] += 1
    try:
        for name in os.listdir(windir):
            if re.fullmatch(r"window\d+\.mp4", name):
                p = os.path.join(windir, name)
                if os.path.isfile(p) and os.path.getsize(p) > 0:
                    info["window_files"] += 1
    except OSError:
        pass
    try:
        for name in os.listdir(segdir):
            if re.fullmatch(r"part\d+\.mp4", name):
                p = os.path.join(segdir, name)
                if os.path.isfile(p) and os.path.getsize(p) > 0:
                    info["legacy_parts"] += 1
    except OSError:
        pass
    info["existing"] = bool(info["done"] or info["window_files"]
                            or info["legacy_parts"])
    if info["manifest"]:
        info["resumable"] = info["done"] > 0
    else:
        # 旧版 part*.mp4 是 INT8/dense 产物，不能与当前 INT4-w4a4/Spark 配置混用；
        # 只提示存在，不再声称可以接着渲染。
        info["resumable"] = False
    return info


@app.get("/api/generate/existing")
def do_generate_existing():
    raw = (request.args.get("tag") or "").strip()
    if not raw:
        return jsonify({"existing": False, "resumable": False, "done": 0,
                        "total": None, "window_files": 0, "legacy_parts": 0})
    return jsonify(_generate_existing_info(normalize_tag(raw)))


@app.post("/api/generate/clean")
def do_generate_clean():
    if JOB["proc"] and JOB["returncode"] is None:
        return jsonify({"error": "有任务在跑，先停止或等待完成再清理"}), 409
    d = request.get_json(silent=True) or {}
    raw = (d.get("tag") or "").strip()
    if not raw:
        return jsonify({"error": "缺少 tag"}), 400
    tag = normalize_tag(raw)
    work = work_dir(tag)
    removed = clean_generate_process(work) if os.path.isdir(work) else []
    return jsonify({"ok": True, "tag": tag, "removed": len(removed)})


@app.post("/api/start")
def do_start():
    with FLOW_LOCK:
        return _do_start_locked()


def _do_start_locked():
    if JOB["proc"] and JOB["returncode"] is None:
        return jsonify({"error": "已有任务在跑，先停止或等待完成"}), 409
    d = request.get_json(force=True)
    module = (d.get("module") or "generate").strip()
    if module not in MODULES:
        return jsonify({"error": f"未知模块: {module}"}), 400
    tag_raw = (d.get("tag") or "").strip()
    video = (d.get("video") or "").strip()
    out = (d.get("out") or "").strip()
    target = (d.get("target") or "auto").strip().lower()
    relay_on = False
    relay_scale = ""
    model_quant = ""
    language_quant = ""
    spark_on = None
    model_values = model_settings.load_model_paths()

    if module == "generate":
        audio, image, prompt = d.get("audio", "").strip(), d.get("image", "").strip(), d.get("prompt", "").strip()
        size = d.get("size", DEFAULT_SIZE).strip()
        v = validate_size(size)
        if not v["ok"]:
            return jsonify({"error": "参数无效", "detail": v["errors"]}), 400
        spark_raw = d.get("spark", True)
        if isinstance(spark_raw, str):
            spark_on = spark_raw.strip().lower() not in ("0", "false", "off", "no", "")
        else:
            spark_on = bool(spark_raw)
        slf = d.get("selflift") or {}
        slf_on = bool(slf.get("enabled")) if isinstance(slf, dict) else False
        slf_args = []
        if slf_on:
            try:
                s1 = int(slf.get("s1", 3))
                s2 = int(slf.get("s2", 2))
                slf_scale = normalize_selflift_scale(slf.get("scale", 1.5))
            except (TypeError, ValueError):
                return jsonify({"error": "SelfLift 参数格式错误"}), 400
            if s1 < 1 or s2 < 1:
                return jsonify({"error": "SelfLift 两端步数都必须 ≥ 1"}), 400
            slf_args = ["--selflift", "--selflift-s1", str(s1),
                        "--selflift-s2", str(s2),
                        "--selflift-scale", str(slf_scale)]
        need_models = ["h3_checkpoint", "h3_text_encoder", "h3_video_vae", "h3_audio_vae"]
        if slf_on:
            need_models.append("h3_latent_upscaler")
        missing_models = model_settings.missing_files(model_values, need_models)
        if missing_models:
            return jsonify({"error": "模型路径未设置或文件不存在，请点右上角「设置」选择："
                                     + "；".join(missing_models)}), 400
        model_quant = model_settings.main_quant_for_path(model_values["h3_checkpoint"])
        language_quant = model_settings.language_quant_for_path(
            model_values["h3_text_encoder"])
        model_args = ["--h3-model", model_values["h3_checkpoint"],
                      "--h3-text-encoder", model_values["h3_text_encoder"],
                      "--h3-video-vae", model_values["h3_video_vae"],
                      "--h3-audio-vae", model_values["h3_audio_vae"]]
        if slf_on:
            slf_args += ["--selflift-weight", model_values["h3_latent_upscaler"]]
        missing = [n for n, p in (("audio", audio), ("image", image), ("prompt", prompt)) if not p]
        if missing:
            return jsonify({"error": f"缺少必填: {', '.join(missing)}"}), 400
        if prompt.startswith("@") is False and not os.path.exists(prompt):
            # 提示词允许直接贴文本：存成文件
            pf = os.path.join(UPLOADS, f"prompt_{int(time.time())}.txt")
            with open(pf, "w", encoding="utf-8") as fh:
                fh.write(prompt)
            prompt_arg = pf
        else:
            prompt_arg = prompt
        for n, p in (("audio", audio), ("image", image)):
            if p and not os.path.exists(p):
                return jsonify({"error": f"{n} 路径不存在: {p}"}), 400
        tag = normalize_tag(tag_raw or os.path.splitext(os.path.basename(audio))[0])
        duration = ffprobe_duration(audio)
        timeline = d.get("timeline")
        timeline_arg = ""
        total_frames = grid_frames(duration)
        probe_frames = min(124, total_frames)
        if timeline is not None:
            if not isinstance(timeline, dict):
                return jsonify({"error": "timeline 格式错误"}), 400
            markers = timeline.get("markers") or []
            if not isinstance(markers, list):
                return jsonify({"error": "timeline.markers 必须是数组"}), 400
            try:
                markers = sorted(markers, key=lambda m: float((m or {}).get("time", 0)))
                times = [float(m.get("time", 0)) for m in markers]
            except (AttributeError, TypeError, ValueError):
                return jsonify({"error": "打点时间格式错误"}), 400
            for idx, m in enumerate(markers, 1):
                if not isinstance(m, dict):
                    return jsonify({"error": f"第 {idx} 个打点格式错误"}), 400
            start_idx = first_start_index(markers)
            end_idx = first_end_index(markers)
            if start_idx is not None and end_idx is not None and start_idx >= end_idx:
                return jsonify({"error": "开始点必须早于结束点"}), 400
            active_from = start_idx if start_idx is not None else 0
            active_to = end_idx + 1 if end_idx is not None else len(markers)
            for idx in range(active_from, active_to):
                m = markers[idx]
                img = (m.get("image") or "").strip()
                if img and not os.path.exists(img):
                    return jsonify({"error":
                                    f"第 {idx + 1} 个打点的参考图不存在: {img}"}), 400
            end_image = (timeline.get("end_image") or "").strip()
            end_last = bool(timeline.get("end_last"))
            if end_idx is None:
                if end_image and not os.path.exists(end_image):
                    return jsonify({"error": f"结束位置的参考图不存在: {end_image}"}), 400
            plan = plan_timeline(duration, times)
            if not plan:
                return jsonify({"error": "打点位置无法满足模型最小间隔/分段网格，请减少打点或调整位置"}), 400
            clean = {
                "start_first": bool(timeline.get("start_first")),
                "end_image": end_image,
                "end_last": end_last,
                "markers": [{
                    "time": float(m.get("time", 0)),
                    "image": (m.get("image") or "").strip(),
                    "first": bool(m.get("first")),
                    "last": bool(m.get("last")),
                    "start": bool(m.get("start")),
                    "end": bool(m.get("end")),
                    "prompt": (m.get("prompt") or "").strip(),
                } for m in markers],
            }
            tf = os.path.join(UPLOADS, f"timeline_{int(time.time())}.json")
            with open(tf, "w", encoding="utf-8") as fh:
                json.dump(clean, fh, ensure_ascii=False)
            timeline_arg = tf
            eff_segments, total_frames = effective_segments(plan, end_idx, start_idx)
            if not eff_segments:
                return jsonify({"error": "开始/结束范围为空"}), 400
            probe_frames = min(124, eff_segments[0]["frames"])
        probe = bool(d.get("probe"))
        frames = probe_frames if probe else total_frames
        est = SEC_PER_FRAME * v.get("ratio", 1.0) * frames
        cmd = [sys.executable, os.path.join(HERE, MODULES[module]["script"]),
               "--image", image, "--audio", audio, "--prompt", prompt_arg,
               "--size", size, "--seed", str(d.get("seed") or 20261214), "--tag", tag]
        cmd += ["--model-quant", model_quant, "--language-quant", language_quant,
                "--spark", "on" if spark_on else "off"]
        cmd += model_args
        if timeline_arg:
            cmd += ["--timeline", timeline_arg]
        cmd += slf_args
        if probe:
            cmd += ["--probe"]
        else:
            want_resume = bool(d.get("resume"))
            want_fresh = bool(d.get("fresh"))
            if want_resume and want_fresh:
                return jsonify({"error": "续跑与重新开始不能同时选择"}), 400
            if want_resume:
                cmd += ["--resume"]
            elif want_fresh:
                cmd += ["--fresh"]
    else:
        if not tag_raw:
            tag_raw = tag_from_video(video) if video else (JOB.get("tag") or "")
        if not tag_raw:
            return jsonify({"error": "请填写输出前缀 tag，或指定输入视频"}), 400
        tag = normalize_tag(tag_raw)
        if video and not os.path.exists(video):
            return jsonify({"error": f"输入视频不存在: {video}"}), 400
        cmd = [sys.executable, os.path.join(HERE, MODULES[module]["script"]),
               "--tag", tag]
        if video:
            cmd += ["--video", video]
        if module == "deliver":
            if target != "auto":
                mt = re.fullmatch(r"(\d+)x(\d+)", target)
                if not mt:
                    return jsonify({"error": "目标尺寸应为 宽x高 或 auto"}), 400
                if int(mt.group(1)) <= 0 or int(mt.group(2)) <= 0 or \
                        int(mt.group(1)) % 2 or int(mt.group(2)) % 2:
                    return jsonify({"error": "目标尺寸宽高需为正偶数（yuv420p 编码要求）"}), 400
            cmd += ["--target", target or "auto"]
            if out:
                cmd += ["--out", out]
            try:
                relay_args = _relay_cli_args(d.get("relayvsr"))
            except ValueError as e:
                return jsonify({"error": str(e)}), 400
            relay_on = bool(relay_args)
            relay_scale = relay_args[1] if len(relay_args) > 1 else ""
            cmd += relay_args
            if relay_on:
                relay_keys = [f"relay_{relay_scale}_model", f"relay_{relay_scale}_vae"]
                missing_models = model_settings.missing_files(model_values, relay_keys)
                if missing_models:
                    return jsonify({"error": "RelayVSR 模型路径未设置或文件不存在，请点右上角「设置」选择："
                                             + "；".join(missing_models)}), 400
                cmd += ["--relayvsr-model", model_values[relay_keys[0]],
                        "--relayvsr-vae", model_values[relay_keys[1]]]
        probe = False
        frames = 0
        est = 0

    # RelayVSR 长片保护：启动前按实际帧数/分辨率估算整段原生输出帧缓冲，不适合就不执行。
    if relay_on and module == "deliver":
        guard_video = video
        if not guard_video:
            guard_video, _key = resolve_meta_video(load_meta(tag), ["qc_video", "master"])
        if guard_video:
            guard_video = os.path.abspath(guard_video)
            if os.path.isfile(guard_video):
                try:
                    preflight = mod_scale_crop.relay_memory_preflight(guard_video, relay_scale)
                except Exception:
                    preflight = None
                if preflight and not preflight.get("ok"):
                    return jsonify({
                        "error": preflight["message"] + " " + preflight.get("advice", ""),
                        "preflight": preflight,
                    }), 400

    # 视频流程一旦开始，先把任何生图/改图进程终止并等它完全退出，卸载图片相关模型。
    if not _stop_imagegen_for_video():
        return jsonify({"error": "生图/改图进程未能停止，暂不能启动视频流程"}), 409

    started = time.time()
    mode_label = "probe" if probe else module
    log_path = new_job_log_path(tag, mode_label, started)
    log_header = job_log_header(tag, module, mode_label, started, cmd)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", cwd=ROOT,
                            env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8",
                                 "PYTHONUNBUFFERED": "1"},
                            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    JOB.update({"proc": proc, "log": [], "started": started, "tag": tag,
                "mode": mode_label, "module": module,
                "stage": 0, "stage_total": 0, "frames": frames,
                "est_sec": est, "final": "", "returncode": None,
                "seq": 0, "joint": 0, "decoding": False,
                "gpu_bad_since": None,
                "relayvsr": relay_on,
                "log_file": log_path,
                "model_quant": model_quant, "language_quant": language_quant,
                "spark": spark_on,
                "size": size if module == "generate" else "",
                "px": v.get("px") if module == "generate" else 0})
    threading.Thread(target=reader, args=(proc, tag, log_path, log_header), daemon=True).start()
    return jsonify({"ok": True, "tag": tag, "module": module, "mode": JOB["mode"],
                    "frames": frames, "est_min": round(est / 60, 1)})


@app.get("/api/status")
def do_status():
    running = JOB["proc"] is not None and JOB["returncode"] is None
    elapsed = time.time() - JOB["started"] if JOB["started"] else 0
    prog = 0.0
    if running:
        st = JOB.get("stage") or 0
        total = JOB.get("stage_total") or 1
        if JOB.get("module") == "generate" and st >= 3:
            rp = render_progress()
            if rp is None:
                rp = min(elapsed / max(JOB["est_sec"], 1), 0.95)
            prog = 2 / 3 + 0.33 * rp
        elif st:
            prog = min((st - 1) / total + 0.01, 0.99)
        else:
            prog = 0.02
    elif JOB["tag"] and JOB["returncode"] == 0:
        prog = 1.0
    prog = min(prog, 1.0)
    gpu = gpu_snapshot()
    if gpu:
        now = time.time()
        gpu_active = (running and JOB.get("module") == "generate"
                      and (JOB.get("stage") or 0) >= 3)
        abnormal = (gpu_active and gpu.get("power", 0) > 0
                    and gpu["power"] < GPU_STUCK_POWER
                    and gpu.get("temp") is not None
                    and gpu["temp"] < GPU_STUCK_TEMP)
        if abnormal:
            if not JOB.get("gpu_bad_since"):
                JOB["gpu_bad_since"] = now
            bad_sec = now - JOB["gpu_bad_since"]
        else:
            JOB["gpu_bad_since"] = None
            bad_sec = 0.0
        gpu["bad_sec"] = round(bad_sec, 1)
        gpu["stuck"] = bool(abnormal and bad_sec >= GPU_STUCK_HOLD)
    return jsonify({
        "running": running, "tag": JOB["tag"], "mode": JOB["mode"],
        "module": JOB.get("module", ""), "stage": JOB["stage"],
        "relayvsr": bool(JOB.get("relayvsr")),
        "stage_total": JOB.get("stage_total", 0), "progress": round(prog, 3),
        "elapsed_min": round(elapsed / 60, 1), "est_min": round(JOB["est_sec"] / 60, 1),
        "frames": JOB["frames"], "size": JOB.get("size", ""),
        "returncode": JOB["returncode"], "final": JOB["final"],
        "log_file": JOB.get("log_file", ""),
        "model_quant": JOB.get("model_quant", ""),
        "language_quant": JOB.get("language_quant", ""),
        "spark": JOB.get("spark"),
        "log_tail": JOB["log"][-200:],
        "gpu": gpu,
    })


@app.post("/api/imagegen/start")
def do_imagegen_start():
    with FLOW_LOCK:
        return _do_imagegen_start_locked()


def _do_imagegen_start_locked():
    if JOB["proc"] and JOB["returncode"] is None:
        return jsonify({"error": "当前有生成/质检任务在跑，等它完成再生图"}), 409
    d = request.get_json(force=True) or {}
    action = str(d.get("action") or "generate").strip().lower()
    prompt = str(d.get("prompt") or "").strip()
    if not prompt:
        return jsonify({"error": "请输入生图/改图提示词"}), 400
    if len(prompt) > 12000:
        return jsonify({"error": "提示词太长（最多 12000 字符）"}), 400
    values = model_settings.load_model_paths()
    missing_models = model_settings.missing_files(
        values, ["image_checkpoint", "image_text_encoder", "image_vae"])
    if missing_models:
        return jsonify({"error": "图像编辑模型路径未设置或文件不存在，请点右上角「设置」选择："
                                 + "；".join(missing_models)}), 400
    image_ckpt = values["image_checkpoint"]
    image_text_encoder = values["image_text_encoder"]
    image_vae = values["image_vae"]

    with IMAGE_LOCK:
        if IMAGE_JOB.get("proc") and IMAGE_JOB.get("returncode") is None:
            return jsonify({"error": "已有生图/改图任务在跑"}), 409
        stamp = time.strftime("%Y%m%d_%H%M%S")
        seed = secrets.randbelow(2 ** 31 - 1) + 1
        base_cmd = [IMAGE_TELA, "render", "--checkpoint", image_ckpt,
                    "--text-encoder", image_text_encoder, "--vae", image_vae,
                    "--quant", "dit=" + model_settings.image_quant_for_path(image_ckpt),
                    "--quant", "text=" + model_settings.image_text_quant_for_path(
                        image_text_encoder),
                    "--sampler", "euler", "--steps", "12", "--seed", str(seed),
                    "--prompt", prompt, "--preview", "off",
                    "--vram-budget", "12gb"]
        if action == "generate":
            size = str(d.get("size") or "").strip().lower()
            wh, size_err = _validate_imagegen_size(size)
            if not wh:
                return jsonify({"error": size_err}), 400
            out_path = _unique_path(UPLOADS, f"imagegen_{stamp}", ".png")
            cmd = base_cmd + ["--size", size, "-o", out_path]
            job_size = size
        elif action == "edit":
            source = str(d.get("source") or "").strip()
            if not source or not os.path.isfile(source):
                return jsonify({"error": "当前没有可改的图片"}), 400
            snapback = bool(d.get("snapback", True))
            out_path = _unique_path(UPLOADS, f"imagegen_edit_{stamp}", ".png")
            cmd = base_cmd + ["--ref", source, "--snapback",
                              "on" if snapback else "off", "-o", out_path]
            job_size = ""
        else:
            return jsonify({"error": "未知图片操作"}), 400
        env = dict(os.environ)
        env.setdefault("PYTHONUTF8", "1")
        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                env=env, creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        except (OSError, ValueError) as e:
            return jsonify({"error": f"Tela 启动失败: {e}"}), 500
        job_id = IMAGE_JOB.get("id", 0) + 1
        IMAGE_JOB.update({
            "id": job_id, "proc": proc, "log": [], "started": time.time(),
            "returncode": None, "image": "", "error": "", "mode": action,
            "seed": seed, "size": job_size, "prompt": prompt,
        })
        threading.Thread(target=_imagegen_reader,
                         args=(proc, job_id, out_path), daemon=True).start()
    return jsonify({"ok": True, "id": job_id, "mode": action, "seed": seed,
                    "size": job_size})


@app.get("/api/imagegen/status")
def do_imagegen_status():
    with IMAGE_LOCK:
        proc = IMAGE_JOB.get("proc")
        running = bool(proc is not None and IMAGE_JOB.get("returncode") is None)
        rc = IMAGE_JOB.get("returncode")
        log_tail = []
        for line in (IMAGE_JOB.get("log") or [])[-20:]:
            log_tail.append(re.sub(r"\x1b\[[0-9;?]*[ -/]*[@-~]", "", line)[-500:])
        payload = {
            "id": IMAGE_JOB.get("id", 0), "running": running, "done": rc is not None,
            "returncode": rc, "image": IMAGE_JOB.get("image", ""),
            "error": IMAGE_JOB.get("error", ""), "mode": IMAGE_JOB.get("mode", ""),
            "seed": IMAGE_JOB.get("seed"), "size": IMAGE_JOB.get("size", ""),
            "log_tail": log_tail,
        }
    return jsonify(payload)


@app.post("/api/imagegen/stop")
def do_imagegen_stop():
    with IMAGE_LOCK:
        proc = IMAGE_JOB.get("proc")
    if proc and proc.poll() is None:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       capture_output=True)
    return jsonify({"ok": True})


@app.post("/api/imagegen/use")
def do_imagegen_use():
    d = request.get_json(force=True) or {}
    src = str(d.get("image") or "").strip()
    size = str(d.get("size") or DEFAULT_SIZE).strip().lower()
    real = os.path.realpath(src) if src else ""
    root_real = os.path.realpath(ROOT)
    if not src or not os.path.isfile(real) or not real.startswith(root_real + os.sep):
        return jsonify({"error": "所选图片不在工作台目录，请重新上传或生图"}), 400
    v = validate_size(size)
    if not v.get("ok"):
        return jsonify({"error": "视频分辨率无效：" + "；".join(v.get("errors") or [])}), 400
    w, h = (int(x) for x in size.split("x"))
    try:
        with Image.open(real) as im:
            im = ImageOps.exif_transpose(im)
            fitted = ImageOps.fit(im.convert("RGB"), (w, h),
                                   method=Image.Resampling.LANCZOS)
        os.makedirs(REFS, exist_ok=True)
        dest = _unique_path(REFS, os.path.splitext(os.path.basename(real))[0], ".png")
        fitted.save(dest, "PNG")
    except Exception as e:
        return jsonify({"error": f"参考图处理失败: {e}"}), 400
    return jsonify({"ok": True, "path": dest.replace("\\", "/")})


@app.post("/api/stop")
def do_stop():
    if not (JOB["proc"] and JOB["returncode"] is None):
        return jsonify({"error": "没有在跑的任务"})
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(JOB["proc"].pid)],
                   capture_output=True)
    JOB["returncode"] = -9
    return jsonify({"ok": True})


@app.get("/api/media")
def do_media():
    p = request.args.get("p", "")
    real = os.path.realpath(p)
    if not any(real.startswith(os.path.realpath(r)) for r in ALLOWED_MEDIA_ROOTS):
        return jsonify({"error": "路径不在允许目录"}), 403
    if not os.path.isfile(real):
        return jsonify({"error": "文件不存在"}), 404
    return send_file(real, conditional=True)


# ---------------------------------------------------------------- 前端页面
PAGE = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>Film 控制台 · tela-Realita</title><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#111418;--card:#1a1f26;--line:#2a313b;--txt:#e8eaed;--dim:#9aa3ad;--acc:#4f9cf9;--ok:#3fb96f;--warn:#e0a93e;--err:#e06060}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--txt);font:14px/1.6 "Segoe UI",system-ui,sans-serif}
.wrap{max-width:1560px;margin:0 auto;padding:20px}
.layout{display:grid;grid-template-columns:minmax(0,1fr) 330px;gap:14px;align-items:start}
@media(max-width:1080px){.layout{grid-template-columns:1fr}}
h1{font-size:19px;margin:4px 0 16px}h1 small{color:var(--dim);font-weight:normal;font-size:12px}
.topbar{display:flex;justify-content:space-between;align-items:center;gap:12px;margin:4px 0 16px;flex-wrap:wrap}
.topbar h1{margin:0}
.setgroup{margin-top:14px;border-top:1px solid var(--line);padding-top:10px}
.setgroup:first-child{border-top:0;padding-top:0}
.setrow{margin-top:8px}
.msstate{font-size:11px;margin-left:6px;font-weight:normal}.msstate.g{color:var(--ok)}.msstate.e{color:var(--err)}.msstate.w{color:var(--warn)}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin-bottom:14px}
label{display:block;font-size:12px;color:var(--dim);margin:8px 0 3px}
input[type=text],input[type=number],textarea,select{width:100%;background:#0d1014;border:1px solid var(--line);border-radius:6px;color:var(--txt);padding:7px 9px;font:inherit}
input:disabled,select:disabled,textarea:disabled{opacity:.5;cursor:not-allowed}
textarea{min-height:110px;resize:vertical}
input:focus,textarea:focus{outline:none;border-color:var(--acc)}
input.missing{border-color:var(--err);color:#f1b8b8}
input.missing:focus{border-color:var(--err)}
.row{display:flex;gap:10px}.row>*{flex:1}
button{background:var(--acc);border:0;border-radius:6px;color:#fff;padding:8px 16px;font:inherit;cursor:pointer;transition:transform .08s ease,background .15s ease,opacity .15s ease}
button:active:not(:disabled){transform:scale(.95)}
button.sec{background:#2a313b}button.stop{background:var(--err)}button:disabled{opacity:.45;cursor:not-allowed}
button.runon{background:var(--ok)}
.up{font-size:12px;color:var(--acc);cursor:pointer;margin-left:8px;white-space:nowrap}
.chk{font-size:12px;margin-top:6px}.chk .e{color:var(--err)}.chk .w{color:var(--warn)}.chk .g{color:var(--ok)}
.pseg{margin-top:6px}.pseg label{margin:0 0 2px}.pseg textarea{min-height:0;font-size:12px;line-height:1.5}
.bar{height:10px;background:#0d1014;border-radius:5px;overflow:hidden;margin:8px 0}
.bar>i{display:block;height:100%;background:var(--acc);width:0;transition:width .8s}
.gpu{display:flex;gap:14px;font-size:12px;color:var(--dim);flex-wrap:wrap}
.gpu b{color:var(--txt);font-weight:600}
video{width:100%;max-height:430px;border-radius:8px;background:#000;margin-top:8px}
.flex{display:flex;justify-content:space-between;align-items:center}
.pill{font-size:11px;padding:2px 9px;border-radius:10px;border:1px solid var(--line);color:var(--dim)}
.pill.run{color:var(--ok);border-color:var(--ok)}.pill.err{color:var(--err);border-color:var(--err)}
.msg{padding:8px 12px;border-radius:6px;font-size:13px;margin-bottom:10px;display:none}
.msg.err{display:block;background:#3a2020;color:#f1b8b8}
.msg.ok{display:block;background:#1d3328;color:#a8e0c0}
.modes{display:flex;gap:6px;flex-wrap:wrap}
.modes .mode{flex:1;padding:7px 6px;font-size:12px;white-space:nowrap}
.mode.on{background:var(--acc);color:#fff}
.hint{font-size:11px;color:var(--dim);margin-top:6px;line-height:1.5}
.log{display:none;white-space:pre-wrap;background:#0d1014;border:1px solid var(--line);border-radius:6px;padding:8px;font:12px/1.55 Consolas,monospace;color:var(--dim);max-height:300px;overflow:auto;margin:8px 0 0}
.tlctl{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-top:8px;font-size:12px;color:var(--dim)}
.tlctl button{padding:5px 12px}
.tlctl input[type=range]{width:130px;vertical-align:middle}
.tlwrap{width:100%;margin-top:8px}
.seekbar{position:relative;height:12px;background:#0d1014;border:1px solid var(--line);border-radius:6px;cursor:pointer;width:100%;box-sizing:border-box;touch-action:none}
.seekfill{position:absolute;left:0;top:0;bottom:0;background:var(--acc);border-radius:5px;width:0;pointer-events:none}
.seekthumb{position:absolute;top:-4px;width:4px;height:18px;background:#fff;border-radius:2px;transform:translateX(-2px);pointer-events:none}
.timeline{position:relative;height:34px;background:#0d1014;border:1px solid var(--line);border-radius:6px;width:100%;box-sizing:border-box;cursor:crosshair;margin-top:8px;touch-action:none}
.mk{position:absolute;top:5px;width:12px;height:22px;margin-left:-6px;border-radius:3px;background:var(--warn);cursor:pointer;border:2px solid #111;box-sizing:border-box;padding:0;z-index:2}
.mk.start{background:var(--acc)}.mk.begin{background:var(--ok)}.mk.end{background:#8a95a3}
.mk.sel{outline:2px solid #fff;box-shadow:0 0 6px #fff}
.mk.stop{background:var(--err)}
.mk.ignored{opacity:.3}
.mkpreview{position:fixed;z-index:999;display:none;background:#0d1014;border:1px solid var(--line);border-radius:8px;padding:6px;box-shadow:0 6px 24px rgba(0,0,0,.55);pointer-events:none;max-width:230px}
.mkpreview img{display:block;max-width:216px;max-height:260px;border-radius:4px;background:#000}
.mkpreview .cap{font-size:10px;color:var(--dim);margin-top:4px;max-width:216px;word-break:break-all}
.modal{position:fixed;inset:0;background:rgba(0,0,0,.55);z-index:1200;display:flex;align-items:center;justify-content:center;padding:20px;box-sizing:border-box}
.cfgbox{width:min(560px,94vw);max-height:80vh;overflow:auto;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;box-shadow:0 12px 40px rgba(0,0,0,.5)}
.cfglist{margin-top:10px;display:flex;flex-direction:column;gap:6px}
.cfgitem{display:flex;justify-content:space-between;align-items:center;gap:10px;width:100%;text-align:left;background:#0d1014;color:var(--txt);border:1px solid var(--line);border-radius:6px;padding:8px 10px;font:inherit;font-size:13px;cursor:pointer}
.cfgitem:hover{border-color:var(--acc)}
.cfgitem span{color:var(--dim);font-size:11px;white-space:nowrap}
.playhead{position:absolute;top:0;bottom:0;width:2px;background:#fff;opacity:.8;transform:translateX(-1px);pointer-events:none;z-index:1}
.mkrow{display:flex;align-items:center;gap:8px;margin-top:6px;flex-wrap:wrap}
.mkrow.sel{background:#513708;border:2px solid #ffc247;border-radius:6px;padding:4px 7px;box-shadow:0 0 0 2px rgba(255,194,71,.24),0 0 18px rgba(255,160,20,.30)}
.mkrow.sel .mktime{color:#ffd166;font-weight:700}
.mkrow.ignored{opacity:.45}
.mkrow .mktime{font-size:12px;color:var(--dim);min-width:86px}
.mkrow .mktime.sel{cursor:pointer}
.mkrow input[type=text]{flex:1;min-width:180px;padding:5px 8px}
.mkrow label{display:flex;align-items:center;gap:3px;margin:0;font-size:12px;color:var(--txt);white-space:nowrap}
.mkrow input[type=checkbox]{width:auto}
.mkrow button{padding:5px 10px;font-size:12px}
.mktag{font-size:11px;color:var(--dim);word-break:break-all}
.phead{display:flex;justify-content:space-between;align-items:flex-start;gap:8px}
.phead label,.phead span{margin:0;flex:1}
.copyai{flex:none;padding:2px 8px;font-size:11px;white-space:nowrap;align-self:flex-start}
.mkprompt{flex-basis:100%;width:100%;margin-top:4px}
.mkprompt .pbox{margin-top:6px}
.mkprompt .phead{font-size:12px;color:var(--dim)}
.mkprompt textarea{min-height:56px;font-size:12px}
.mkrow .copyai{padding:2px 8px;font-size:11px}
.genbtn{padding:2px 8px;font-size:11px;margin-left:5px}
.mkrow .genbtn{padding:4px 8px;font-size:11px;margin-left:0}
.igprev{display:flex;align-items:center;justify-content:center;min-height:180px;max-height:42vh;margin-top:10px;padding:4px;background:#0d1014;border:1px dashed var(--line);border-radius:8px;overflow:hidden;cursor:pointer}
.igprev img{display:block;max-width:100%;max-height:42vh;object-fit:contain}
.igprev .empty{color:var(--dim);font-size:12px;padding:24px;text-align:center}
.iglightbox{position:fixed;inset:0;z-index:1600;display:none;align-items:center;justify-content:center;padding:24px;background:rgba(0,0,0,.88);cursor:zoom-out}
.iglightbox img{display:block;max-width:96vw;max-height:92vh;object-fit:contain;border-radius:8px;box-shadow:0 18px 60px rgba(0,0,0,.6);background:#0d1014}
</style></head><body><div class="wrap">
<div class="topbar">
  <h1>Film 控制台 <small>tela-Realita · 分模块出片 · 127.0.0.1 本机服务</small></h1>
  <button type="button" class="sec" id="btnSettings" onclick="openSettings()" title="模型路径设置">⚙ 设置</button>
</div>
<div id="msg" class="msg"></div>

<div class="card" id="moduleCard">
  <label style="margin-top:0">生产模块（可单独运行；三个模块按输出前缀 tag 自动衔接产物）</label>
  <div class="modes">
    <button class="sec mode" id="modGenerate" onclick="setModule('generate')">① 生成</button>
    <button class="sec mode" id="modQc" onclick="setModule('qc')">② 画面质检修复</button>
    <button class="sec mode" id="modDeliver" onclick="setModule('deliver')">③ 缩放裁剪</button>
  </div>
</div>

<div class="card">
  <div class="flex"><b id="jobTitle">当前任务</b><span id="elapsed" class="pill"></span></div>
  <div id="logFile" style="display:none;font-size:11px;color:var(--dim);margin-top:4px;word-break:break-all"></div>
  <div class="bar"><i id="bar"></i></div>
  <div class="gpu" id="gpu">GPU 待任务启动</div>
  <pre id="log" class="log"></pre>
  <div id="result" style="display:none">
    <video id="player" controls></video>
    <div style="font-size:12px;color:var(--dim);margin-top:6px" id="finalPath"></div>
  </div>
</div>

<div class="layout">
<div class="card" id="inputCard">
  <label>场景模式（原音频 1:1 复用 · 不做复杂动作控制）</label>
  <div style="display:flex;gap:8px;align-items:center">
    <select id="promptMode" onchange="setPromptMode(this.value)" style="flex:1">
      <option value="speak">说话 · 对口型</option>
      <option value="sing">唱歌 · 对口型</option>
    </select>
    <button class="sec" style="padding:7px 12px;white-space:nowrap" onclick="loadExample()" title="填入 refs 示例资源并写好提示词">示例配置</button>
  </div>
  <label>音频（必填）<span class="up" onclick="pick('audio')">上传</span></label>
  <input type="text" id="audio" placeholder="如本地音频路径，或点右侧上传">
  <label for="image">参考图（必填，竖版，人物占比大更稳）<span class="up" onclick="pick('image')">上传</span><button type="button" class="sec genbtn" onclick="event.preventDefault();openIgModal('image')">生图</button></label>
  <input type="text" id="image" placeholder="构图 / 服装 / 舞台光来源，非 32 倍数会自动缩放">
  <div class="pseg"><div class="phead"><label>1 · subject_definitions（主体定义；&lt;Picture 1&gt; 画面 / &lt;Subject 1&gt; 人物随参考图改，&lt;Audio 1&gt; 已固定为原音轨复用）</label><button type="button" class="sec copyai" onclick="copyAiPrompt('subject_definitions',this)">复制给AI</button></div><textarea id="p1" rows="5"></textarea></div>
  <div class="pseg"><div class="phead"><label>2 · summary（一句话概括）</label><button type="button" class="sec copyai" onclick="copyAiPrompt('summary',this)">复制给AI</button></div><textarea id="p2" rows="2"></textarea></div>
  <div class="pseg"><label>3 · retention_analysis（保留分析；默认全保留）</label><textarea id="p3" rows="4"></textarea></div>
  <div class="pseg"><div class="phead"><label>4 · detailed_description（镜头 / 口型动作；固定无运镜无切换）</label><button type="button" class="sec copyai" onclick="copyAiPrompt('detailed_description',this)">复制给AI</button></div><textarea id="p4" rows="6"></textarea></div>
  <div class="pseg"><label>5 · overall_soundscape（环境声；第 6 段 non_diegetic_music 自动附在末尾）</label><textarea id="p5" rows="2"></textarea></div>
  <textarea id="prompt" style="display:none"></textarea>
  <div id="promptChk" class="chk"></div>
</div>

<div class="card" id="controlCard">
  <label>输出前缀 tag（三个模块共用，用于衔接产物）</label>
  <input type="text" id="tag" placeholder="默认取音频文件名 / 输入视频名">
  <div id="genOnly">
    <label>分辨率（下拉选预设；横竖版已体现在尺寸里。也可手填宽高，自动吸附到最接近的支持值）</label>
    <select id="sizeSel"></select>
    <div style="display:flex;gap:6px;align-items:center;margin-top:6px">
      <input type="text" id="sizeW" inputmode="numeric" placeholder="宽" style="flex:1;min-width:0" oninput="onSizeInput()" onchange="snapSize()">
      <span style="color:var(--dim)">×</span>
      <input type="text" id="sizeH" inputmode="numeric" placeholder="高" style="flex:1;min-width:0" oninput="onSizeInput()" onchange="snapSize()">
      <span id="snapHint" style="font-size:11px;color:var(--dim);white-space:nowrap"></span>
    </div>
    <input type="hidden" id="size">
    <div id="sizeChk" class="chk"></div>
    <div id="selfliftBox" style="margin-top:10px">
      <label style="display:flex;align-items:center;gap:6px;margin:0"><input type="checkbox" id="selfliftOn" style="width:auto" onchange="onSelfliftToggle()"> SelfLift 生成期放大</label>
      <div id="selfliftCfg" style="display:none;margin-top:6px">
        <div class="row">
          <div><label>底段步数</label><input type="number" id="slfS1" min="1" step="1" value="3" oninput="onSelfliftChange()" onchange="normalizeSelfliftInputs()"></div>
          <div><label>抬升段步数</label><input type="number" id="slfS2" min="1" step="1" value="2" oninput="onSelfliftChange()" onchange="normalizeSelfliftInputs()"></div>
        </div>
        <label>分辨率放大倍率（1~2，步进 0.1）</label>
        <input type="number" id="slfScale" min="1" max="2" step="0.1" value="1.5" oninput="onSelfliftChange()" onchange="normalizeSelfliftInputs()">
        <div class="hint" id="slfTarget"></div>
      </div>
    </div>
    <div id="quantBox" style="margin-top:10px">
      <label style="display:flex;align-items:center;gap:6px;margin:0">
        <input type="checkbox" id="sparkOn" checked style="width:auto"> Spark 稀疏注意力
      </label>
      <div class="hint">模型文件在页面右上角「设置」里手动选择。主模型选 INT4 权重时默认按 W4A4 运行；语言模型 INT4 权重实际为 W4A8。Spark 默认开启。</div>
    </div>
    <label>种子</label>
    <div style="display:flex;gap:6px"><input type="text" id="seed" value="20261214"><button class="sec" style="padding:6px 12px;white-space:nowrap" onclick="randSeed()" title="生成随机种子">随机</button></div>
  </div>
  <div id="qcOnly" style="display:none">
    <label>输入视频（留空 = 该 tag 的生成母版）<span class="up" onclick="pick('qcVideo')">上传</span></label>
    <input type="text" id="qcVideo" placeholder="留空自动用 out/film_&lt;tag&gt;_work/master.mp4">
    <div class="hint">画面质检：亮度与颜色/对比度漂移、接缝亮度与内容连续性、锐度曲线、冻结/重复帧、单帧异常/闪帧、闪烁，以及音频响度/削波/静音/时长。自动修复：亮度漂移、接缝亮度/闪烁、偏软帧锐度、音频削波/真峰值，修后复检（修复后用 out/film_&lt;tag&gt;_work/qc_fixed.mp4）。冻结/闪帧、颜色漂移、接缝内容跳变、缺音轨/音画时长不一等仍只报告。</div>
  </div>
  <div id="deliverOnly" style="display:none">
    <label>输入视频（留空 = 该 tag 质检后的视频，否则用生成母版）<span class="up" onclick="pick('deliverVideo')">上传</span></label>
    <input type="text" id="deliverVideo" placeholder="留空自动衔接上一模块产物">
    <label style="display:flex;align-items:center;gap:6px;margin-top:10px;margin-bottom:0">
      <input type="checkbox" id="relayOn" style="width:auto" onchange="onRelayToggle()"> RelayVSR 放大（可选，默认关闭）
    </label>
    <div id="relayCfg" style="display:none;margin-top:6px">
      <div class="row">
        <div><label>模型倍率</label>
          <select id="relayScale">
            <option value="x2">RelayVSR x2（2×）</option>
            <option value="x4">RelayVSR x4（4×）</option>
          </select>
        </div>
        <div><label>权重精度</label>
          <select id="relayQuant">
            <option value="auto">自动</option>
            <option value="int8">INT8</option>
            <option value="bf16" disabled>BF16</option>
          </select>
        </div>
      </div>
      <div class="row">
        <div><label>detail 细节强度（0~1）</label><input type="number" id="relayDetail" min="0" max="1" step="0.01" value="1.0"></div>
        <div><label>interval 关键帧间隔（≥1）</label><input type="number" id="relayInterval" min="1" step="1" value="15"></div>
      </div>
      <div class="hint">先做 RelayVSR 放大，再按下方目标分辨率用 Lanczos 缩放 + 居中裁切。x2/x4 权重为 INT8 预量化；VAE 会按所选倍率自动匹配对应的 Flash VAE，显存使用默认自动策略。本机实测较大输入（如 768×1344→x2 约 4.1MP）可能空转，建议先用 544×960 左右的视频。启动前会按实际帧数、分辨率估算整段原生输出帧缓冲；超过安全线（按 544×960/24fps 折算：x2 约 24GiB/2 分 51 秒，x4 约 8GiB/14 秒）不会启动，并弹窗建议改用 x2 或剪短。</div>
    </div>
    <label>目标分辨率（RelayVSR 之后用 Lanczos 缩放 + 居中裁切）</label>
    <select id="targetSel" onchange="onTargetChange()">
      <option value="auto">自动（竖版 1080×1920 / 横版 1920×1080）</option>
      <option value="1080x1920">竖版 1080×1920</option>
      <option value="1920x1080">横版 1920×1080</option>
      <option value="2160x3840">竖版 2160×3840（4K）</option>
      <option value="3840x2160">横版 3840×2160（4K）</option>
      <option value="720x1280">竖版 720×1280</option>
      <option value="1280x720">横版 1280×720</option>
      <option value="custom">自定义宽×高…</option>
    </select>
    <div id="targetCustom" style="display:none;margin-top:6px">
      <div style="display:flex;gap:6px;align-items:center">
        <input type="text" id="targetW" inputmode="numeric" placeholder="宽" style="flex:1;min-width:0">
        <span style="color:var(--dim)">×</span>
        <input type="text" id="targetH" inputmode="numeric" placeholder="高" style="flex:1;min-width:0">
      </div>
      <div class="hint">宽高需为正偶数（yuv420p 编码要求）。</div>
    </div>
    <label>输出文件（可选；只写文件名默认放 out/，自动补 .mp4）</label>
    <input type="text" id="deliverOut" placeholder="留空 = out/&lt;tag&gt;_final.mp4；也可填完整路径或目录">
    <div class="hint">交付编码：H.264 crf16 + AAC 192k + faststart；本模块不自动做画面质检（需要检查时请到第二步单独运行）。RelayVSR 中间文件保存在 out/film_&lt;tag&gt;_work/relayvsr_x2|x4.mp4。</div>
  </div>
  <div class="flex" style="margin-top:14px;gap:8px;flex-wrap:wrap">
    <div style="display:flex;gap:8px;flex-wrap:wrap">
      <span id="genBtns" style="display:flex;gap:8px">
        <button id="btnProbe" onclick="start('generate',true)">5s测试</button>
        <button id="btnFull" onclick="start('generate',false)">开始生成</button>
      </span>
      <span id="qcBtns" style="display:none">
        <button id="btnQc" onclick="start('qc',false)">开始质检修复</button>
      </span>
      <span id="deliverBtns" style="display:none">
        <button id="btnDeliver" onclick="start('deliver',false)">开始缩放裁剪</button>
      </span>
      <button class="stop" id="btnStop" onclick="stopJob()" disabled>停止</button>
    </div>
    <span id="slotPill" class="pill">空闲</span>
  </div>
  <div id="configBtns" style="display:none;margin-top:10px;gap:8px;flex-wrap:wrap">
    <button class="sec" id="btnSaveCfg" onclick="saveGenerateConfig()">保存配置</button>
    <button class="sec" id="btnLoadCfg" onclick="openConfigPicker()">加载配置</button>
    <span class="hint" style="flex-basis:100%;margin:0">保存到 config/&lt;名称&gt;.json；加载配置会替换当前生成设置。</span>
  </div>
</div>

<div class="card" id="timelineCard" style="display:none;grid-column:1/-1">
  <div class="flex"><b>音频时间线</b><span id="tlInfo" class="pill">未载入音频</span></div>
  <div class="tlctl">
    <span id="playTime">0.00 / 0.00 s</span>
    <label style="margin:0">速度 <input type="range" id="speed" min="0.25" max="5" step="0.25" value="1"> <b id="speedVal">1x</b></label>
    <button id="playBtn" onclick="togglePlay()">▶ 播放</button>
    <button id="btnAddMarker" onclick="addMarkerAtPlayhead()">＋ 打点</button>
    <button class="sec" id="btnDelMarker" onclick="deleteSelectedMarker()" disabled>删除打点</button>
    <audio id="audioEl" preload="metadata"></audio>
  </div>
  <div class="tlwrap">
    <div class="seekbar" id="seekbar"><div class="seekfill" id="seekfill"></div><div class="seekthumb" id="seekthumb"></div></div>
    <div class="timeline" id="timeline"><div class="playhead" id="tlPlayhead" style="left:0"></div><div id="tlPins"></div></div>
  </div>
  <div class="hint">载入音频后点击轨道打点；每个打点可上传参考图并选择首帧/尾帧（起点仅可首帧、终点仅可尾帧、中间点可同时选首/尾帧）。<b>首帧作用于该点右侧时段，尾帧作用于该点左侧时段</b>，别选反。打点可勾选「开始」或「结束」：<b>开始点</b>之前的打点不参与，同一时刻只有一个开始点；<b>结束点</b>之后的打点不生成，同一时刻只有一个结束点。勾选新点时，若会造成开始不早于结束，会取消冲突的旧点。每个持续画窗口只传入<b>窗口起点的 1 张参考图</b>作为 Picture 1（顶部参考图为默认，起点打点填了图就用该图）；未勾选首/尾帧的内部打点不再传参考图；勾选的首/尾帧作为窗口边界首/尾锚点。进度条与轨道等宽对齐。合规切点按模型 5+17k 帧网格，最小间隔 5 帧（约 0.21s），不合规位置会自动吸附到最近合规位置。</div>
  <div class="hint"><b>持续画窗口：</b>起点 / 勾选首帧的打点开启窗口，勾选尾帧的打点 / 结束关闭窗口；同一个中间打点同时勾首帧+尾帧时，作为前后两个窗口的分界。未勾选首尾帧的打点留在窗口内，自动用上一段尾帧（tela --shots chain）接续生成，不用该打点的参考图。每个首帧-尾帧、起点-尾帧、首帧-结束都算一个持续画窗口。</div>
  <div class="hint" id="tlMsg"></div>
  <div class="hint">打点提示词作用于该点右侧片段；留空字段沿用顶部基础提示词。开始点的首帧/提示词只作用于该点右侧段（尾帧不生效）；它的参考图作为该点右侧窗口的起点参考图。基础提示词仍是全局基准；窗口起点打点的参考图留空时用顶部参考图。</div>
  <div class="hint">每个窗口的 Picture 1 始终是该窗口唯一的参考图（窗口起点参考图）；窗口内部的打点图不再进入 Picture 列表。开始点之前的打点及其提示词不参与。提示词只能引用 &lt;Picture 1&gt;；若仍引用其他 Picture 编号，生成日志会提示改写。</div>
  <div id="markerList"></div>
  <div class="hint" id="tlSegs"></div>
</div>
</div>
</div>
<div id="cfgModal" class="modal" style="display:none">
  <div class="cfgbox">
    <div class="flex"><b>加载生成配置</b><button class="sec" onclick="closeConfigPicker()">关闭</button></div>
    <div class="hint">选择 config 目录下的配置文件，或从本机选择 JSON 文件。</div>
    <div id="cfgList" class="cfglist"></div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:10px">
      <button class="sec" onclick="pickConfigFile()">选择本机 JSON…</button>
      <button class="sec" onclick="refreshConfigList()">刷新列表</button>
    </div>
  </div>
</div>
<div id="resumeModal" class="modal" style="display:none;z-index:1300">
  <div class="cfgbox">
    <div class="flex"><b>发现已有生成文件</b><button class="sec" onclick="closeResumeModal(null)">先不处理</button></div>
    <div class="hint" id="resumeInfo"></div>
    <div class="hint">「接着上次继续」：复用与当前配置匹配的已完成窗口，只补生成剩余窗口；全部完成后会把已有窗口和新增窗口一起合并成母版。<br>
      「重新开始」：立即清理 windows/、segments/、frames/ 等生成过程文件，保留母版文件，然后从第 1 个窗口重新生成。</div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:10px">
      <button id="resumeContinueBtn" onclick="chooseResume('resume')">接着上次继续</button>
      <button class="sec" id="resumeRestartBtn" onclick="chooseResume('restart')">重新开始（清理过程文件）</button>
    </div>
  </div>
</div>
<div id="igModal" class="modal" style="display:none;z-index:1400">
  <div class="cfgbox" style="width:min(820px,96vw);max-height:92vh;overflow:auto">
    <div class="flex"><b>生图 / 改图</b><button type="button" class="sec" onclick="closeIgModal()">关闭</button></div>
    <div class="hint" id="igTarget"></div>
    <div class="igprev" id="igPreviewBox" title="点击选择本地图片" onclick="igPreviewClick()">
      <img id="igPreview" alt="" style="display:none">
      <div id="igEmpty" class="empty">还没有图片；点击这里可手动选择图片（跳过生图）</div>
    </div>
    <div class="mktag" id="igPath"></div>
    <label>图片尺寸（用于“生成”；默认当前视频分辨率的 2 倍）</label>
    <select id="igSize"></select>
    <div class="hint" id="igSizeHint"></div>
    <label>提示词</label>
    <textarea id="igPrompt" rows="4" placeholder="描述你想生成的图片，或想在当前图上修改什么"></textarea>
    <label style="display:flex;align-items:center;gap:6px;margin:6px 0 0"><input type="checkbox" id="igSnap" checked style="width:auto"> 改图时保留未修改区域（snapback；取消可整幅重绘）</label>
    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:10px">
      <button type="button" id="igGenBtn" onclick="startImageGen('generate')">生成</button>
      <button type="button" class="sec" id="igEditBtn" onclick="startImageGen('edit')" disabled>用当前图改图</button>
      <button type="button" class="sec" id="igPickBtn" onclick="pickIgLocal()">选择本地图片…</button>
      <button type="button" class="sec" id="igStopBtn" onclick="stopImageGen()" style="display:none">停止</button>
    </div>
    <div class="hint" id="igStatus"></div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:10px">
      <button type="button" id="igUseBtn" onclick="useIgImage()" disabled>使用这张图</button>
    </div>
    <div class="hint">“生成”按提示词文生图，每次自动随机种子；改完提示词再点可重新生成。“用当前图改图”会把当前预览图作为参考继续编辑。使用后自动缩放-居中裁切到当前视频分辨率，保存到 refs/（同名自动加序号）并填入目标参考图。预览区为空时点击它可选择本地图片；有图时点击预览只放大查看，重新选图请用「选择本地图片…」。</div>
  </div>
</div>
<div id="igLightbox" class="iglightbox" onclick="closeIgLightbox()" title="点击关闭"><img id="igLightboxImg" alt=""></div>
<div id="relayWarnModal" class="modal" style="display:none;z-index:1500">
  <div class="cfgbox" style="width:min(760px,96vw)">
    <div class="flex"><b>RelayVSR 内存预检未通过</b><button type="button" class="sec" onclick="closeRelayWarn()">关闭</button></div>
    <div class="hint" id="relayWarnBody" style="white-space:pre-line"></div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:10px">
      <button type="button" id="relayWarnUseX2" onclick="useRelaySuggestion()" style="display:none">改用 x2</button>
      <button type="button" class="sec" onclick="closeRelayWarn()">知道了</button>
    </div>
  </div>
</div>
<div id="settingsModal" class="modal" style="display:none;z-index:1550">
  <div class="cfgbox" style="width:min(860px,96vw);max-height:90vh;overflow:auto">
    <div class="flex"><b>设置 · 模型路径</b><button type="button" class="sec" onclick="closeSettings()">关闭</button></div>
    <div class="hint">每个用到的模型文件都在这里手动选择；保存后立即用于之后的生成，不会扫描目录或自动回退到其它文件。主模型选 INT4 权重时默认按 W4A4 运行。</div>
    <div id="settingsGroups"><div class="hint">读取中…</div></div>
    <div class="hint" id="settingsMsg"></div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:10px">
      <button type="button" id="settingsSaveBtn" onclick="saveModelSettings()">保存设置</button>
      <button type="button" class="sec" onclick="loadModelSettings()">重新读取</button>
      <button type="button" class="sec" onclick="closeSettings()">关闭</button>
    </div>
  </div>
</div>
<div id="filePickerModal" class="modal" style="display:none;z-index:1700">
  <div class="cfgbox" style="width:min(820px,96vw);max-height:90vh;overflow:auto">
    <div class="flex"><b id="fpTitle">选择模型文件</b><button type="button" class="sec" onclick="closeFilePicker()">关闭</button></div>
    <div class="hint">点击目录进入；点击 .safetensors 等模型文件选中。也可以直接修改设置里的模型路径输入框。</div>
    <div style="display:flex;gap:6px;margin-top:8px">
      <input type="text" id="fpDir" style="flex:1;min-width:0" spellcheck="false" autocomplete="off">
      <button type="button" class="sec" onclick="fpGo()">打开</button>
      <button type="button" class="sec" onclick="fpUp()">上一级</button>
    </div>
    <div id="fpRoots" style="display:flex;gap:6px;flex-wrap:wrap;margin-top:6px"></div>
    <div class="hint" id="fpMsg"></div>
    <div id="fpList" class="cfglist"></div>
  </div>
</div>
<div id="mkPreview" class="mkpreview"><img id="mkPreviewImg" alt=""><div class="cap" id="mkPreviewCap"></div></div>
<script>
const $=id=>document.getElementById(id);let poll=null;let PRESETS=[];let MAXPX=2000000;let MODES={};let PMODE='speak';let EXAMPLE={};
let MODULE='generate';let BUSY=false;let GEN_BAD=false;
let GEN_CHOICE=null;let GEN_CHOICE_TAG='';let RESUME_INFO=null;let RESUME_WAIT=null;let RESUME_BUSY=false;
let RELAY_PREFLIGHT_SUGGEST='';
let MISSING_PATHS=new Set();
function err(m){const e=$('msg');e.textContent=m;e.className='msg err';}
function ok(){ $('msg').className='msg'; }
function notify(m){const e=$('msg');e.textContent=m;e.className='msg ok';}
let TL={audioPath:'',duration:0,markers:[],nextId:1,selectedId:null,startFirst:false,endImage:'',endLast:false,
  plan:null,planError:'',planSeq:0,seeking:false,keepMarkersOnAudioChange:false};
let IG={target:null,image:'',busy:false,jobId:null,timer:null};
function esc(s){return String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function fmtT(t){return (Number(t)||0).toFixed(3)+'s';}
function tlMsg(m){$('tlMsg').textContent=m||'';}
function effectiveEndIndex(){ return TL.markers.findIndex(m=>m.end); }
function effectiveStartIndex(){ return TL.markers.findIndex(m=>m.start); }
function effectiveSegments(){
  const plan=TL.plan||{};
  const segs=plan.segments||[];
  const si=effectiveStartIndex();
  const ei=effectiveEndIndex();
  if(si>=0&&ei>=0&&si>=ei) return [];
  const from=si>=0?si+1:0;
  const to=ei>=0?ei+1:segs.length;
  return segs.slice(from,to);
}
function showMarkerPreview(e,path){
  const box=$('mkPreview'), img=$('mkPreviewImg'), cap=$('mkPreviewCap');
  path=(path||'').trim();
  if(!path){ hideMarkerPreview(); return; }
  img.onerror=()=>{ hideMarkerPreview(); };
  img.src='/api/media?p='+encodeURIComponent(path);
  cap.textContent=path;
  box.style.display='block';
  const x=Math.min((e.clientX||0)+14, Math.max(8,window.innerWidth-244));
  const y=Math.min((e.clientY||0)+14, Math.max(8,window.innerHeight-300));
  box.style.left=Math.max(8,x)+'px';
  box.style.top=Math.max(8,y)+'px';
}
function hideMarkerPreview(){
  const box=$('mkPreview'), img=$('mkPreviewImg');
  if(!box) return;
  box.style.display='none';
  img.onerror=null;
  img.removeAttribute('src');
  $('mkPreviewCap').textContent='';
}
function showStartPreview(e){ showMarkerPreview(e, $('image').value.trim()); }
function showEndPreview(e){ showMarkerPreview(e, TL.endImage.trim()||$('image').value.trim()); }
function showMarkerById(e,id){
  const m=TL.markers.find(x=>x.id===id);
  showMarkerPreview(e, (m&&m.image.trim())||$('image').value.trim());
}
function syncAudio(){
  const p=$('audio').value.trim();
  if(p===TL.audioPath) return;
  const keepMarkers=!!TL.keepMarkersOnAudioChange;
  TL.keepMarkersOnAudioChange=false;
  TL.audioPath=p;
  const a=$('audioEl');
  try{ a.pause(); }catch(e){}
  if(!keepMarkers){
    TL.markers=[]; TL.selectedId=null; TL.startFirst=false; TL.endImage=''; TL.endLast=false;
  }
  TL.plan=null; TL.planError=''; TL.duration=0; TL.seeking=false;
  if(!p){
    a.removeAttribute('src'); try{ a.load(); }catch(e){}
    if(!keepMarkers) tlMsg('');
    renderTimeline(); return;
  }
  a.src='/api/media?p='+encodeURIComponent(p);
  a.playbackRate=parseFloat($('speed').value)||1;
  try{ a.load(); }catch(e){}
  planTimeline();
}
async function planTimeline(){
  const audio=$('audio').value.trim();
  if(!audio){ TL.duration=0; TL.plan=null; renderTimeline(); return null; }
  const seq=++TL.planSeq;
  const times=TL.markers.map(m=>m.desired);
  let r;
  try{
    r=await (await fetch('/api/timeline/plan',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({audio,times})})).json();
  }catch(e){ r={ok:false,error:'时间线规划请求失败'}; }
  if(seq!==TL.planSeq) return null;
  if(!r.ok){
    TL.plan=null; TL.planError=r.error||'时间线规划失败'; TL.duration=0;
    TL.keepMarkersOnAudioChange=true;
    tlMsg(TL.planError); renderTimeline(); return null;
  }
  TL.plan=r; TL.planError=''; TL.duration=r.duration;
  TL.keepMarkersOnAudioChange=false;
  r.markers.forEach((pm,i)=>{ if(TL.markers[i]){ TL.markers[i].time=pm.time; TL.markers[i].frame=pm.frame; } });
  tlMsg('');
  renderTimeline();
  return r;
}
function renderTimeline(){
  const D=TL.duration||0;
  hideMarkerPreview();
  if(!D){
    $('tlInfo').textContent=TL.audioPath?'音频载入/规划失败':'未载入音频';
    $('tlPins').innerHTML='';
    $('tlSegs').textContent='';
    $('playTime').textContent='0.00 / 0.00 s';
    $('seekfill').style.width='0%'; $('seekthumb').style.left='0%'; $('tlPlayhead').style.left='0%';
    renderMarkerList();
    applyButtons();
    return;
  }
  const plan=TL.plan||{segments:[]};
  const segs=effectiveSegments();
  const si=effectiveStartIndex();
  const ei=effectiveEndIndex();
  const totalFrames=segs.reduce((a,s)=>a+(s.frames||0),0);
  $('tlInfo').textContent=`${D.toFixed(2)}s · ${segs.length} 段 · 生成 ${(totalFrames/24).toFixed(2)}s`+
    (si>=0?` · 起点 #${si+1}`:'')+(ei>=0?` · 结束点 #${ei+1}`:'');
  let pins='';
  const baseTitle=si>=0
    ?`原起点 0s（当前起点为打点 #${si+1}；本窗起点用该打点的参考图，留空则用顶部参考图）`
    :'起点 0s（参考图必填）';
  pins+=`<button class="mk start${si>=0?' ignored':''}" style="left:0%" onclick="seekToTime(0);event.stopPropagation()" onmouseenter="showStartPreview(event)" onmouseleave="hideMarkerPreview()" title="${baseTitle}"></button>`;
  TL.markers.forEach((m,i)=>{
    const isStart=!!m.start;
    const isEnd=!!m.end;
    const ignored=(si>=0&&i<si)||(ei>=0&&i>ei);
    let cls='mk';
    if(m.id===TL.selectedId) cls+=' sel';
    if(isStart) cls+=' begin';
    if(isEnd) cls+=' stop';
    if(ignored) cls+=' ignored';
    const tags=(isStart?'（起点）':'')+(isEnd?'（结束点）':'');
    pins+=`<button class="${cls}" style="left:${(m.time/D*100).toFixed(4)}%" onclick="selectMarker(${m.id},true);event.stopPropagation()" onmouseenter="showMarkerById(event,${m.id})" onmouseleave="hideMarkerPreview()" title="打点 ${i+1}：${fmtT(m.time)}${tags}（点击选中）"></button>`;
  });
  pins+=`<button class="mk end${ei>=0?' ignored':''}" style="left:100%" onclick="seekToTime(${D});event.stopPropagation()" onmouseenter="showEndPreview(event)" onmouseleave="hideMarkerPreview()" title="终点 ${fmtT(D)}"></button>`;
  $('tlPins').innerHTML=pins;
  const bits=[];
  if(si>=0) bits.push(`从第 ${si+1} 个打点开始`);
  if(ei>=0) bits.push(`在第 ${ei+1} 个打点结束`);
  const before=si>0?si:0;
  if(before) bits.push(`起点前 ${before} 个打点不参与`);
  const after=ei>=0?TL.markers.length-(ei+1):0;
  if(after) bits.push(`结束后 ${after} 个不生成`);
  const note=bits.length?`（${bits.join('，')}）`:'';
  $('tlSegs').textContent='分段帧数：'+(segs.map((s,i)=>`段${i+1} ${s.frames}f/${s.duration.toFixed(2)}s`).join(' · ')||'')+note;
  updatePlayhead();
  renderMarkerList();
  applyButtons();
}
function renderMarkerList(){
  const D=TL.duration||0;
  const si=effectiveStartIndex();
  const ei=effectiveEndIndex();
  const startImg=$('image').value.trim();
  const baseLabel=si>=0?'顶部默认参考图':'起点 0.000s';
  const baseTitle=si>=0?`当前起点为打点 #${si+1}；若该打点参考图留空，则用这张顶部参考图作为窗口起点参考图（Picture 1）`:'';
  let h=`<div class="mkrow"${baseTitle?` title="${baseTitle}"`:''}><span class="mktime">${baseLabel}</span>`+
    `<span class="mktag" id="startImageTxt">参考图：${esc(startImg||'未填写（上方必填）')}</span>`+
    `<label><input type="checkbox" ${TL.startFirst?'checked':''} ${si>=0?'disabled':''} onchange="setStartFirst(this.checked)"> 首帧（右侧段）</label></div>`;
  TL.markers.forEach((m,i)=>{
    const ignored=(si>=0&&i<si)||(ei>=0&&i>ei);
    const isStart=!!m.start;
    const isEnd=!!m.end;
    const pOff=ignored||isEnd;
    const ps1=esc(m.ps1||''), ps2=esc(m.ps2||''), ps4=esc(m.ps4||'');
    h+=`<div class="mkrow${m.id===TL.selectedId?' sel':''}${ignored?' ignored':''}"><span class="mktime" onclick="selectMarker(${m.id},true)" title="点击选中该打点">#${i+1} ${fmtT(m.time)}</span>`+
      `<input type="text" value="${esc(m.image)}" placeholder="留空 = 上方参考图" oninput="setMarkerField(${m.id},'image',this.value)" onchange="check()">`+
      `<button class="sec" onclick="pickTimelineImage(${m.id})">上传</button>`+
      `<button type="button" class="sec genbtn" onclick="openIgModal(${m.id})">生图</button>`+
      `<label><input type="checkbox" ${m.first?'checked':''} ${(ignored||isEnd)?'disabled':''} onchange="setMarkerField(${m.id},'first',this.checked)"> 首帧（右侧段）</label>`+
      `<label><input type="checkbox" ${m.last?'checked':''} ${(ignored||isStart)?'disabled':''} onchange="setMarkerField(${m.id},'last',this.checked)"> 尾帧（左侧段）</label>`+
      `<label title="勾选后从该点开始生成，之前的打点不参与；只能有一个开始点"><input type="checkbox" ${isStart?'checked':''} onchange="setMarkerStart(${m.id},this.checked)"> 开始</label>`+
      `<label title="勾选后生成到此处结束，后续都不生成"><input type="checkbox" ${isEnd?'checked':''} onchange="setMarkerEnd(${m.id},this.checked)"> 结束</label>`+
      `<label title="打点提示词作用于该点右侧片段；未填字段沿用顶部基础提示词"><input type="checkbox" ${m.promptOn?'checked':''} ${pOff?'disabled':''} onchange="setMarkerPromptOn(${m.id},this.checked)"> 提示词</label>`+
      `<button class="sec" onclick="delMarker(${m.id})">删除</button>`+
      `<div class="mkprompt" style="display:${m.promptOn?'':'none'}">`+
        `<div class="pbox"><div class="phead"><span>subject_definitions</span><button type="button" class="sec copyai" onclick="copyAiPrompt('subject_definitions',this)" ${pOff?'disabled':''}>复制给AI</button></div>`+
        `<textarea id="mp_${m.id}_s1" placeholder="留空 = 使用顶部基础提示词" ${pOff?'disabled':''} oninput="setMarkerPrompt(${m.id},'ps1',this.value)">${ps1}</textarea></div>`+
        `<div class="pbox"><div class="phead"><span>summary</span><button type="button" class="sec copyai" onclick="copyAiPrompt('summary',this)" ${pOff?'disabled':''}>复制给AI</button></div>`+
        `<textarea id="mp_${m.id}_s2" placeholder="留空 = 使用顶部基础提示词" ${pOff?'disabled':''} oninput="setMarkerPrompt(${m.id},'ps2',this.value)">${ps2}</textarea></div>`+
        `<div class="pbox"><div class="phead"><span>detailed_description</span><button type="button" class="sec copyai" onclick="copyAiPrompt('detailed_description',this)" ${pOff?'disabled':''}>复制给AI</button></div>`+
        `<textarea id="mp_${m.id}_s4" placeholder="留空 = 使用顶部基础提示词" ${pOff?'disabled':''} oninput="setMarkerPrompt(${m.id},'ps4',this.value)">${ps4}</textarea></div>`+
      `</div></div>`;
  });
  const endIgnored=ei>=0;
  const endLabel=D?fmtT(D):'待音频';
  h+=`<div class="mkrow${endIgnored?' ignored':''}"><span class="mktime">终点 ${endLabel}</span>`+
    `<input type="text" id="endImage" value="${esc(TL.endImage)}" placeholder="留空 = 上方参考图" oninput="setEndImage(this.value)" onchange="check()" ${endIgnored?'disabled':''}>`+
    `<button class="sec" onclick="pickTimelineImage('end')" ${endIgnored?'disabled':''}>上传</button>`+
    `<button type="button" class="sec genbtn" onclick="openIgModal('end')" ${endIgnored?'disabled':''}>生图</button>`+
    `<label><input type="checkbox" ${TL.endLast?'checked':''} ${endIgnored?'disabled':''} onchange="setEndLast(this.checked)"> 尾帧（左侧段）</label></div>`;
  $('markerList').innerHTML=h;
  applyMissingPathMarks();
}
function applyMissingPathMarks(){
  const mark=e=>{
    const p=(e.value||'').trim();
    const bad=!!p&&MISSING_PATHS.has(p);
    e.classList.toggle('missing',bad);
    if(bad) e.title='路径不存在，请重新选择';
    else if(e.title==='路径不存在，请重新选择') e.removeAttribute('title');
  };
  ['audio','image','endImage'].forEach(id=>{const e=$(id); if(e) mark(e);});
  document.querySelectorAll('#markerList input[type=text]').forEach(mark);
}
function setMarkerField(id,field,val){
  const m=TL.markers.find(x=>x.id===id);
  if(m) m[field]=val;
}
function setMarkerPromptOn(id,checked){
  const m=TL.markers.find(x=>x.id===id);
  if(!m) return;
  m.promptOn=!!checked;
  renderMarkerList();
}
function setMarkerPrompt(id,field,val){
  const m=TL.markers.find(x=>x.id===id);
  if(m) m[field]=val;
}
function setStartFirst(v){ TL.startFirst=!!v; }
function setEndLast(v){ TL.endLast=!!v; }
function setEndImage(v){ TL.endImage=v; }
function setMarkerStart(id,checked){
  const m=TL.markers.find(x=>x.id===id);
  if(!m) return;
  if(checked){
    TL.markers.forEach(x=>{ x.start = (x.id===id); });
    const i=TL.markers.indexOf(m);
    let clearedEnd=false;
    TL.markers.forEach((x,j)=>{ if(j<=i&&x.end){ x.end=false; clearedEnd=true; } });
    TL.selectedId=id;
    tlMsg(`已设为开始点：从第 ${i+1} 个打点开始，之前的打点不参与`+
      (clearedEnd?'；结束点不在开始点之后，已取消结束点':''));
  } else {
    m.start=false;
    tlMsg('已取消开始点，恢复从 0s 开始生成');
  }
  renderTimeline();
}
function setMarkerEnd(id,checked){
  const m=TL.markers.find(x=>x.id===id);
  if(!m) return;
  if(checked){
    TL.markers.forEach(x=>{ x.end = (x.id===id); });
    const i=TL.markers.indexOf(m);
    let clearedStart=false;
    TL.markers.forEach((x,j)=>{ if(j>=i&&x.start){ x.start=false; clearedStart=true; } });
    TL.selectedId=id;
    tlMsg(`已设为结束点：生成到第 ${i+1} 个打点，后续不生成`+
      (clearedStart?'；开始点不在结束点之前，已取消开始点':''));
  } else {
    m.end=false;
    tlMsg('已取消结束点，恢复生成到音频末尾');
  }
  renderTimeline();
}
function selectMarker(id,doSeek){
  const m=TL.markers.find(x=>x.id===id);
  if(!m) return;
  TL.selectedId=id;
  if(doSeek) seekToTime(m.time);
  renderTimeline();
  applyButtons();
}
function addMarkerAtPlayhead(){
  const D=TL.duration||0;
  if(!D){ tlMsg('请先载入音频'); return; }
  const a=$('audioEl');
  addMarkerAtTime((a&&a.currentTime)?a.currentTime:0);
}
async function addMarkerAtTime(t){
  const D=TL.duration||0;
  if(!D){ tlMsg('请先载入音频'); return; }
  const prevSel=TL.selectedId;
  const backup=TL.markers.map(m=>({...m}));
  const newId=TL.nextId++;
  TL.markers.push({id:newId,desired:t,time:t,frame:0,image:'',first:false,last:false,start:false,end:false,
    promptOn:false,ps1:'',ps2:'',ps4:''});
  TL.markers.sort((a,b)=>a.desired-b.desired);
  const plan=await planTimeline();
  if(!plan){
    TL.markers=backup; TL.selectedId=prevSel;
    await planTimeline();
    tlMsg('该位置放不下合规打点（需与相邻点至少间隔 5 帧），请换一个位置或删除其他打点');
    applyButtons();
    return;
  }
  TL.selectedId=newId;
  renderTimeline();
  applyButtons();
  const added=TL.markers.find(m=>m.id===newId);
  tlMsg('已添加打点，吸附到 '+(added?fmtT(added.time):'合规位置'));
}
async function delMarker(id){
  if(TL.selectedId===id) TL.selectedId=null;
  TL.markers=TL.markers.filter(m=>m.id!==id);
  tlMsg('');
  await planTimeline();
  applyButtons();
}
async function deleteSelectedMarker(){
  if(!TL.selectedId) return;
  const id=TL.selectedId;
  await delMarker(id);
}
async function pickTimelineImage(key){
  const inp=document.createElement('input'); inp.type='file';
  inp.onchange=async()=>{
    if(!inp.files[0]) return;
    const fd=new FormData(); fd.append('file',inp.files[0]);
    const r=await (await fetch('/api/upload',{method:'POST',body:fd})).json();
    if(!r.path) return;
    if(key==='end') TL.endImage=r.path;
    else { const m=TL.markers.find(x=>x.id===key); if(m) m.image=r.path; }
    renderMarkerList();
    await check();
  };
  inp.click();
}
function igTargetLabel(t){
  if(t==='image') return '基础参考图';
  if(t==='end') return '结束位置参考图';
  const i=TL.markers.findIndex(x=>x.id===t);
  return i>=0?`打点 #${i+1} 参考图`:'参考图';
}
function igTargetValue(t){
  if(t==='image') return ($('image').value||'').trim();
  if(t==='end') return (TL.endImage||'').trim();
  const m=TL.markers.find(x=>x.id===t);
  return m?String(m.image||'').trim():'';
}
function igApplyTarget(path){
  if(IG.target==='image'){ $('image').value=path; check(); return true; }
  if(IG.target==='end'){ TL.endImage=path; renderMarkerList(); return true; }
  const m=TL.markers.find(x=>x.id===IG.target);
  if(!m) return false;
  m.image=path; renderMarkerList(); return true;
}
function igStatus(msg,isErr){
  const e=$('igStatus'); e.textContent=msg||''; e.style.color=isErr?'var(--err)':'var(--dim)';
}
function igSyncButtons(){
  const has=!!IG.image;
  $('igGenBtn').disabled=IG.busy;
  $('igGenBtn').textContent=has?'重新生成（新种子）':'生成';
  $('igEditBtn').disabled=IG.busy||!has;
  $('igPickBtn').disabled=IG.busy;
  $('igUseBtn').disabled=IG.busy||!has;
  $('igStopBtn').style.display=IG.busy?'inline-block':'none';
  $('igSnap').disabled=IG.busy;
  $('igSize').disabled=IG.busy;
}
function igUpdatePreview(){
  const img=$('igPreview'), empty=$('igEmpty');
  if(IG.image){
    img.src='/api/media?p='+encodeURIComponent(IG.image)+'&t='+Date.now();
    img.style.display='block'; empty.style.display='none';
    $('igPath').textContent=IG.image;
  } else {
    img.style.display='none'; img.removeAttribute('src'); empty.style.display='block';
    $('igPath').textContent='';
  }
  $('igPreviewBox').title=IG.image?'点击放大查看':'点击选择本地图片';
  $('igPreviewBox').style.cursor=IG.image?'zoom-in':'pointer';
  igSyncButtons();
}
function igPreviewClick(){
  if(IG.image){ igOpenLightbox(); return; }
  pickIgLocal();
}
function igOpenLightbox(){
  if(!IG.image) return;
  $('igLightboxImg').src='/api/media?p='+encodeURIComponent(IG.image)+'&t='+Date.now();
  $('igLightbox').style.display='flex';
}
function closeIgLightbox(){
  $('igLightbox').style.display='none';
  $('igLightboxImg').removeAttribute('src');
}
function igVideoWH(){
  const m=String($('size').value||'').toLowerCase().match(/^(\d+)x(\d+)$/);
  if(m) return [parseInt(m[1],10),parseInt(m[2],10)];
  return [544,960];
}
function igSnap32(n){ return Math.max(32,Math.round(n/32)*32); }
function igSizeValid(w,h){
  return w>=256&&h>=256&&w<=8192&&h<=8192&&w*h<=16777216&&Math.max(w/h,h/w)<=6;
}
function igFillSizes(){
  const [w,h]=igVideoWH(); const opts=[];
  [1,1.5,2].forEach(f=>{
    const sw=igSnap32(w*f), sh=igSnap32(h*f), v=`${sw}x${sh}`;
    if(igSizeValid(sw,sh) && !opts.some(o=>o.v===v)) opts.push({v,f});
  });
  if(!opts.length) opts.push({v:'1024x1024',f:0});
  $('igSize').innerHTML=opts.map(o=>`<option value="${o.v}">${o.v.replace('x','×')}`+
    (o.f===2?'（默认 2×）':(o.f===1.5?'（1.5×）':(o.f===1?'（1×）':'')))+`</option>`).join('');
  const def=opts.find(o=>o.f===2)||opts[opts.length-1];
  $('igSize').value=def.v;
  $('igSizeHint').textContent=`当前视频分辨率 ${w}×${h}；默认生成 2 倍尺寸。改图沿用当前图片尺寸。`;
}
function openIgModal(target){
  if(IG.busy) return;
  const existing=igTargetValue(target)||'';
  IG.target=target; IG.image=existing; IG.busy=false; IG.jobId=null;
  if(IG.timer){ clearTimeout(IG.timer); IG.timer=null; }
  $('igPrompt').value=''; $('igSnap').checked=true;
  $('igTarget').textContent='目标：'+igTargetLabel(target)+'（结果暂存在 uploads）';
  igFillSizes();
  igStatus(existing?'当前已有参考图：可直接改图；点击预览可放大，重新选图用按钮。也可输入提示词生成新图。'
                   :'输入提示词生成图片，或点击预览框手动选择本地图片。');
  $('igModal').style.display='flex';
  igUpdatePreview();
  setTimeout(()=>$('igPrompt').focus(),50);
}
function stopImageGen(){
  if(IG.busy) fetch('/api/imagegen/stop',{method:'POST'}).catch(()=>{});
  if(IG.timer){ clearTimeout(IG.timer); IG.timer=null; }
  IG.busy=false; IG.jobId=null; igSyncButtons(); igStatus('已停止。');
}
function closeIgModal(){
  if(IG.busy) stopImageGen();
  if(IG.timer){ clearTimeout(IG.timer); IG.timer=null; }
  closeIgLightbox();
  IG.target=null; $('igModal').style.display='none';
}
async function igPoll(){
  if(!IG.busy) return;
  const want=IG.jobId;
  try{
    const s=await (await fetch('/api/imagegen/status')).json();
    if(!IG.busy||IG.jobId!==want) return;
    if(s.running){
      const last=(s.log_tail||[]).filter(Boolean).slice(-1)[0]||'';
      igStatus((s.mode==='edit'?'改图中':'生成中')+` · seed ${s.seed??''}`+
               (last?' · '+last.slice(-110):''));
      IG.timer=setTimeout(igPoll,800);
    } else {
      IG.busy=false; IG.jobId=null; IG.timer=null;
      if(s.image){
        IG.image=s.image; igUpdatePreview();
        igStatus('已生成（seed '+s.seed+'）。可使用、改提示词重新生成，或用当前图继续改图。');
      } else {
        igSyncButtons(); igStatus('生成失败：'+(s.error||'未知错误'),true);
      }
    }
  }catch(e){
    if(!IG.busy) return;
    igStatus('状态查询失败：'+e,true); IG.timer=setTimeout(igPoll,1200);
  }
}
async function startImageGen(action){
  if(IG.busy) return;
  const prompt=$('igPrompt').value.trim();
  if(!prompt){ igStatus('请输入提示词。',true); return; }
  if(action==='edit'&&!IG.image){ igStatus('当前没有可改的图片。',true); return; }
  const body={action,prompt};
  if(action==='generate') body.size=$('igSize').value;
  else { body.source=IG.image; body.snapback=$('igSnap').checked; }
  IG.busy=true; IG.jobId=null;
  if(IG.timer){ clearTimeout(IG.timer); IG.timer=null; }
  igSyncButtons();
  igStatus(action==='generate'?'正在生成图片…':'正在用当前图改图…');
  try{
    const r=await fetch('/api/imagegen/start',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify(body)});
    const d=await r.json();
    if(!IG.busy){ if(d.id) fetch('/api/imagegen/stop',{method:'POST'}).catch(()=>{}); return; }
    if(!r.ok){ IG.busy=false; igSyncButtons(); igStatus(d.error||('HTTP '+r.status),true); return; }
    IG.jobId=d.id;
    igStatus((action==='generate'?'生成中':'改图中')+' · 随机种子 '+d.seed+' …');
    IG.timer=setTimeout(igPoll,500);
  }catch(e){ IG.busy=false; igSyncButtons(); igStatus('启动失败：'+e,true); }
}
function pickIgLocal(){
  if(IG.busy) return;
  const inp=document.createElement('input'); inp.type='file'; inp.accept='image/*';
  inp.onchange=async()=>{
    if(!inp.files[0]) return;
    igStatus('正在上传图片…');
    const fd=new FormData(); fd.append('file',inp.files[0]);
    try{
      const r=await (await fetch('/api/upload',{method:'POST',body:fd})).json();
      if(!r.path){ igStatus('上传失败。',true); return; }
      IG.image=r.path; igUpdatePreview();
      igStatus('已选择本地图片；可“用当前图改图”或直接“使用这张图”。');
    }catch(e){ igStatus('上传失败：'+e,true); }
  };
  inp.click();
}
async function useIgImage(){
  if(IG.busy||!IG.image) return;
  const size=($('size').value||'').trim();
  if(!size){ igStatus('请先设置视频分辨率。',true); return; }
  const target=IG.target;
  igStatus('正在裁切并保存参考图…');
  try{
    const r=await fetch('/api/imagegen/use',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({image:IG.image,size})});
    const d=await r.json();
    if(!r.ok){ igStatus(d.error||('HTTP '+r.status),true); return; }
    if(!igApplyTarget(d.path)){ igStatus('目标打点已不存在。',true); return; }
    closeIgModal(); notify('已应用生图参考图：'+d.path);
  }catch(e){ igStatus('保存失败：'+e,true); }
}
function seekToTime(t){
  const a=$('audioEl'), D=TL.duration||0;
  if(!a.src||!D) return;
  try{ a.currentTime=Math.min(Math.max(0,t),a.duration||D); }catch(e){}
  updatePlayhead();
}
function seekFromX(x){
  const r=$('seekbar').getBoundingClientRect();
  const frac=Math.min(1,Math.max(0,(x-r.left)/r.width));
  const a=$('audioEl'), D=TL.duration||0;
  if(D>0&&a.src){ try{ a.currentTime=Math.min(frac*D,a.duration||D); }catch(e){} }
  updatePlayhead();
}
function updatePlayhead(){
  const a=$('audioEl'), D=TL.duration||0;
  const t=(a&&a.currentTime)?a.currentTime:0;
  const pct=D?Math.min(100,Math.max(0,t/D*100)):0;
  $('seekfill').style.width=pct+'%';
  $('seekthumb').style.left=pct+'%';
  $('tlPlayhead').style.left=pct+'%';
  $('playTime').textContent=`${t.toFixed(2)} / ${D.toFixed(2)} s`;
}
function togglePlay(){
  const a=$('audioEl');
  if(!a.src){ tlMsg('请先载入音频'); return; }
  if(a.paused) a.play().catch(()=>{});
  else a.pause();
}
function applyButtons(){
  $('btnProbe').disabled=BUSY||GEN_BAD||MODULE!=='generate';
  $('btnFull').disabled=BUSY||GEN_BAD||MODULE!=='generate';
  $('btnQc').disabled=BUSY||MODULE!=='qc';
  $('btnDeliver').disabled=BUSY||MODULE!=='deliver';
  $('btnStop').disabled=!BUSY;
  $('modGenerate').disabled=BUSY;
  $('modQc').disabled=BUSY;
  $('modDeliver').disabled=BUSY;
  $('btnAddMarker').disabled=BUSY||MODULE!=='generate'||!TL.duration;
  $('btnDelMarker').disabled=BUSY||MODULE!=='generate'||!TL.selectedId;
  $('btnSaveCfg').disabled=BUSY;
  $('btnLoadCfg').disabled=BUSY;
}
function setModule(m){
  if(BUSY) return;
  MODULE=m;
  if(m!=='generate') closeConfigPicker();
  $('modGenerate').classList.toggle('on',m==='generate');
  $('modQc').classList.toggle('on',m==='qc');
  $('modDeliver').classList.toggle('on',m==='deliver');
  $('inputCard').style.display=m==='generate'?'':'none';
  $('timelineCard').style.display=m==='generate'?'':'none';
  if(m!=='generate'){ try{ $('audioEl').pause(); }catch(e){} }
  $('genOnly').style.display=m==='generate'?'':'none';
  $('genBtns').style.display=m==='generate'?'flex':'none';
  $('configBtns').style.display=m==='generate'?'flex':'none';
  $('qcOnly').style.display=m==='qc'?'':'none';
  $('qcBtns').style.display=m==='qc'?'':'none';
  $('deliverOnly').style.display=m==='deliver'?'':'none';
  $('deliverBtns').style.display=m==='deliver'?'':'none';
  document.querySelector('.layout').style.gridTemplateColumns=
    m==='generate'?'minmax(0,1fr) 330px':'minmax(0,760px)';
  applyButtons();
}
function randSeed(){ $('seed').value=String(Math.floor(Math.random()*90000000)+10000000); }
function roundHalfEven(x){
  const f=Math.floor(x), d=x-f;
  if(d<0.5) return f;
  if(d>0.5) return f+1;
  return (f%2===0)?f:f+1;
}
function roundTo32(v){ return Math.max(32, roundHalfEven(v/32)*32); }
function normalizeSelfliftScale(v){
  let x=Number(v); if(!isFinite(x)) x=1.5;
  x=Math.min(2,Math.max(1,x));
  return Math.floor(x*10+0.5)/10;
}
function onSelfliftToggle(){
  $('selfliftCfg').style.display=$('selfliftOn').checked?'':'none';
  onSelfliftChange();
}
function onRelayToggle(){
  $('relayCfg').style.display=$('relayOn').checked?'':'none';
}
function showRelayPreflight(pf){
  RELAY_PREFLIGHT_SUGGEST=(pf&&pf.suggested_scale)||'';
  $('relayWarnBody').textContent=[pf&&pf.message,pf&&pf.advice].filter(Boolean).join('\n\n');
  $('relayWarnUseX2').style.display=RELAY_PREFLIGHT_SUGGEST?'':'none';
  $('relayWarnUseX2').textContent='改用 '+RELAY_PREFLIGHT_SUGGEST;
  $('relayWarnModal').style.display='flex';
}
function closeRelayWarn(){ $('relayWarnModal').style.display='none'; }
function useRelaySuggestion(){
  if(!RELAY_PREFLIGHT_SUGGEST) return;
  $('relayScale').value=RELAY_PREFLIGHT_SUGGEST;
  closeRelayWarn();
  notify('已改为 RelayVSR '+RELAY_PREFLIGHT_SUGGEST+'，请再次点击开始');
}
function onTargetChange(){
  $('targetCustom').style.display=$('targetSel').value==='custom'?'':'none';
}
function onSelfliftChange(){
  const el=$('slfTarget'); if(!el) return;
  const seg=($('size').value||'544x960').toLowerCase().split('x').map(Number);
  if(seg.length!==2||!(seg[0]>0&&seg[1]>0)){ el.textContent=''; return; }
  const scale=normalizeSelfliftScale($('slfScale').value);
  const tw=roundTo32(seg[0]*scale), th=roundTo32(seg[1]*scale);
  const eff=Math.sqrt((tw*th)/(seg[0]*seg[1]));
  const mp=tw*th/1e6;
  el.textContent=`目标 ${tw}×${th} · 合法倍率 ${eff.toFixed(3)}× · ${mp.toFixed(2)} MP`+
    (mp>2?'（超过 2 MP，显存/耗时会明显增加）':'')+' · split 模式不启用窗口';
  el.style.color=mp>2?'var(--warn)':'';
}
function normalizeSelfliftInputs(){
  const s1=parseInt($('slfS1').value,10); $('slfS1').value=isFinite(s1)?Math.max(1,s1):3;
  const s2=parseInt($('slfS2').value,10); $('slfS2').value=isFinite(s2)?Math.max(1,s2):2;
  const sc=normalizeSelfliftScale($('slfScale').value); $('slfScale').value=sc.toFixed(1);
  onSelfliftChange();
}
const SEG_KEYS=['subject_definitions','summary','retention_analysis','detailed_description','overall_soundscape'];
const AI_FIELD_ASKS={
  subject_definitions:'请按当前工作台模板的 subject_definitions 段格式输出：包含 <Picture 1>、<Subject 1>、<Audio 1> 标签；<Picture 1> 描述画面景别、人物位置、构图边界、背景和光线，并注明 it is not a literal video frame；<Subject 1> 只写图片里看得见的发型、服饰、配饰和手部姿态；<Audio 1> 写明原音频 1:1 复用（除非我另说）。',
  summary:'请按当前工作台模板的 summary 段格式输出：用一句英文概括谁在什么构图里说话或唱歌，以 [reference generation + audio reuse] 开头，并写明原音频 1:1 复用。',
  detailed_description:'请按当前工作台模板的 detailed_description 段格式输出：从 [Shot 1] Static Shot. 开始，描述景别、人物位置和手部姿态，说明保持与 <Picture 1> 相同的 scale / head height / placement 和出画边界，口型与 <Audio 1> 同步，写明哪些部位保持不动、无运镜无切换，最后锁定 face, hair, outfit and background stay completely unchanged（按实际服装调整）。'
};
function aiFieldExample(field){
  const sing=PMODE==='sing';
  const ex={
    subject_definitions:
      '<Picture 1> serves as the visual and shot-planning reference for [Shot 1]: a vertical medium close-up, a young woman centered and facing the camera, both hands raised holding the brim of her hat, against a sunlit gray concrete wall; it is not a literal video frame.\n'+
      '<Subject 1> is the person in <Picture 1>: a young woman with shoulder-length straight black hair and bangs, a wide-brimmed brown hat, a brown leather top, blue denim shorts and feather earrings; both hands hold the hat brim at head height.\n'+
      '<Audio 1> is the complete source audio reused 1:1 as the target video\'s complete final audio track; it is '+(sing?'a real human singing a melodic lead vocal over a music backing':'real human speech')+'.',
    summary:
      '[reference generation + audio reuse] A young woman in a brown hat and leather top, framed in a vertical medium close-up against a sunlit gray wall, '+(sing?'sings to camera':'speaks to camera')+' with the original audio reused 1:1.',
    detailed_description:
      '[Shot 1] Static Shot. Vertical medium close-up, the woman centered and facing the camera, both hands holding the brim of her hat, with the same scale / head height / placement as <Picture 1> and identical out-of-frame boundaries. '+
      (sing
        ? '<Subject 1> sings the lead vocal in <Audio 1>, lips and jaw moving in full synchronization with the vocal line, head tilting subtly to the beat; during instrumental-only passages her lips stay closed. Her shoulders, torso and both hands stay still, with both hands holding the hat brim.'
        : '<Subject 1> speaks with lip motion and facial timing fully synchronized to <Audio 1>, reproducing the exact speech from that track. Only her face and lips move naturally; both hands stay on the hat brim, her torso remains still.')+
      ' No camera move, no zoom out, no cut, and no new subject or object enters the frame. face, hair, outfit and background stay completely unchanged.'
  };
  return ex[field]||'';
}
async function copyAiPrompt(field,btn){
  const ask=AI_FIELD_ASKS[field]||'';
  const modeLabel=(MODES[PMODE]||{}).label||'说话';
  const example=aiFieldExample(field);
  const text=
    '【我在做什么】\n'+
    '我在用图生视频模型（SenseNova-Realita / tela）制作数字人视频：模型读取我提供的一张参考图片和一段真人音频，生成一条构图、人物外观和背景尽量保持不变的视频，由参考图里的人物按照音频开口（当前场景：'+modeLabel+'）；成片直接使用我给的音频作为最终音轨（原音频 1:1 复用）。参考图只是人物外观和画面构图的分镜参考，不是视频的首帧；成片为固定机位静态镜头，不运镜、不切镜。\n'+
    '提示词是一段固定结构的英文文本，包含 subject_definitions、summary、retention_analysis、detailed_description、overall_soundscape、non_diegetic_music 六个字段；其中参考图片记为 <Picture 1>、图中人物记为 <Subject 1>、音频记为 <Audio 1>。\n\n'+
    '【你的任务】\n'+
    '结合我发给你的参考图片，为提示词中的 `'+field+'` 字段撰写一段可以直接粘贴的英文内容。'+ask+'\n\n'+
    '【输出要求】\n'+
    '1. 只输出一个 ```text 代码块，代码块内是该字段的英文正文；不要写字段名 `'+field+':`，不要加标题、解释或中文。\n'+
    '2. 只写参考图里实际可见的细节，不要编造。\n'+
    '3. 如果图片里有会影响准确性的未知信息（例如谁在说话或唱歌、具体要做什么动作、手放在哪里、景别/构图、服饰配饰等），先用中文向我提问，等我确认后再给出最终代码块，不要自行猜测。\n\n'+
    (example?
      '【示例（仅示意格式、标签和句式，人物、服饰和场景都来自另一次任务，请勿照抄，必须按我发给你的参考图重新写）】\n'+
      '```text\n'+example+'\n```':'');
  let ok=false;
  try{ if(navigator.clipboard&&navigator.clipboard.writeText){ await navigator.clipboard.writeText(text); ok=true; } }catch(e){}
  if(!ok){
    const ta=document.createElement('textarea'); ta.value=text;
    ta.style.position='fixed'; ta.style.left='-9999px';
    document.body.appendChild(ta); ta.focus(); ta.select();
    try{ ok=document.execCommand('copy'); }catch(e){}
    document.body.removeChild(ta);
  }
  if(btn){ const old=btn.textContent; btn.textContent=ok?'已复制':'复制失败'; setTimeout(()=>{btn.textContent=old||'复制给AI';},1400); }
}
function buildPromptText(over){
  const cfg=MODES[PMODE]||{};
  const ovs=over||{};
  const parts=SEG_KEYS.map((h,i)=>{
    let v='';
    if(i===0) v=(ovs.s1||'').trim();
    else if(i===1) v=(ovs.s2||'').trim();
    else if(i===3) v=(ovs.s4||'').trim();
    const base=$('p'+(i+1)).value.trim();
    return h+':\n'+(v||base||'【未填写】');
  });
  parts.push('non_diegetic_music:\n'+(cfg.music||'N/A'));
  return parts.join('\n\n');
}
function markerPromptText(m){
  if(!m.promptOn) return '';
  const o={s1:m.ps1,s2:m.ps2,s4:m.ps4};
  if(!((o.s1||'').trim()||(o.s2||'').trim()||(o.s4||'').trim())) return '';
  return buildPromptText(o);
}
function setPromptMode(m){
  PMODE=m;
  $('promptMode').value=m;
  const cfg=MODES[m]||{};
  for(let i=1;i<=5;i++){ const el=$('p'+i); el.value=cfg['s'+i]||''; el.oninput=composePrompt; }
  composePrompt();
}
function loadExample(){
  const cfg=(EXAMPLE.scenes||{})[PMODE]||{};
  const base=MODES[PMODE]||{};
  $('p1').value=cfg.s1||'';
  $('p2').value=cfg.s2||'';
  $('p3').value=base.s3||'';
  $('p4').value=cfg.s4||'';
  $('p5').value=base.s5||'';
  $('audio').value=(EXAMPLE.audio||{})[PMODE]||'';
  $('image').value=EXAMPLE.image||'';
  composePrompt(); check();
  $('msg').textContent='已填入示例：'+base.label+'场景 + refs 资源'; $('msg').className='msg ok';
}
function composePrompt(){
  const full=buildPromptText();
  $('prompt').value=full;
  const n=(full.match(/【/g)||[]).length;
  $('promptChk').innerHTML=n?`<span class="w">⚠ 还有 ${n} 处【】填写说明未替换，出片前请改成你的参考图描述</span>`:'<span class="g">✓ 提示词已就绪</span>';
}
function renderSizeSel(){
  $('sizeSel').innerHTML='<option value="">— 自由输入（下方填宽高） —</option>'+
    PRESETS.map(p=>`<option value="${p.size}">${p.label} · ${p.size.replace('x','×')}</option>`).join('');
}
function syncSel(){
  const v=$('size').value.trim().toLowerCase();
  const hit=PRESETS.find(p=>p.size===v);
  $('sizeSel').value=hit?hit.size:'';
  updateSizeInputs();
}
function updateSizeInputs(){
  const free=!$('sizeSel').value;
  $('sizeW').disabled=!free;
  $('sizeH').disabled=!free;
  if(!free) $('snapHint').textContent='';
}
function snap32(n){ return Math.max(32, Math.round(n/32)*32); }
function fitSize(w,h){
  w=snap32(w); h=snap32(h);
  if(w*h>MAXPX){
    const s=Math.sqrt(MAXPX/(w*h));
    w=Math.max(32,Math.floor(w*s/32)*32); h=Math.max(32,Math.floor(h*s/32)*32);
    while(w*h>MAXPX && (w>32||h>32)){ if(w>=h) w=Math.max(32,w-32); else h=Math.max(32,h-32); }
  }
  return [w,h];
}
function setSize(size){
  const seg=size.toLowerCase().split('x');
  $('size').value=size;
  $('sizeW').value=Number(seg[0])||''; $('sizeH').value=Number(seg[1])||'';
  $('snapHint').textContent='';
  syncSel();
}
function onSizeInput(){
  const w=parseInt($('sizeW').value,10), h=parseInt($('sizeH').value,10);
  if(w>0&&h>0){
    const [sw,sh]=fitSize(w,h);
    $('size').value=`${sw}x${sh}`;
    $('snapHint').textContent=(sw===w&&sh===h)?'✓ 已是支持值':`→ 将改为 ${sw}×${sh}`;
  } else {
    $('snapHint').textContent=''; $('size').value='';
  }
  check();
}
function snapSize(){
  const w=parseInt($('sizeW').value,10), h=parseInt($('sizeH').value,10);
  if(!(w>0&&h>0)){ $('snapHint').textContent=''; return; }
  const [sw,sh]=fitSize(w,h);
  $('sizeW').value=sw; $('sizeH').value=sh;
  $('size').value=`${sw}x${sh}`;
  $('snapHint').textContent=`已改为最接近支持值 ${sw}×${sh}`;
  check();
}
async function init(){
  const d=await (await fetch('/api/defaults')).json();
  PRESETS=d.presets||[]; MAXPX=d.max_px||2000000; $('seed').value=d.seed;
  MODES=d.prompt_modes||{}; EXAMPLE=d.example||{};
  setPromptMode(d.prompt_mode||'speak');
  renderSizeSel();
  setSize(d.size||'544x960');
  $('sizeSel').onchange=()=>{
    if($('sizeSel').value) setSize($('sizeSel').value);
    else updateSizeInputs();
    check();
  };
  $('sizeW').oninput=onSizeInput; $('sizeW').onchange=snapSize;
  $('sizeH').oninput=onSizeInput; $('sizeH').onchange=snapSize;
  ['audio','image'].forEach(k=>$(k).addEventListener('change',()=>{
    if(k==='image'){ const st=$('startImageTxt'); if(st) st.textContent='参考图：'+($('image').value.trim()||'未填写（上方必填）'); }
    check();
  }));
  const ael=$('audioEl');
  ael.addEventListener('play',()=>{ $('playBtn').textContent='⏸ 暂停'; });
  ael.addEventListener('pause',()=>{ $('playBtn').textContent='▶ 播放'; });
  ael.addEventListener('ended',()=>{ $('playBtn').textContent='▶ 播放'; });
  ael.addEventListener('timeupdate',updatePlayhead);
  $('speed').addEventListener('input',e=>{
    const v=parseFloat(e.target.value)||1;
    $('speedVal').textContent=v+'x';
    ael.playbackRate=v;
  });
  const sb=$('seekbar');
  sb.addEventListener('pointerdown',e=>{
    if(!TL.duration) return;
    TL.seeking=true; try{ sb.setPointerCapture(e.pointerId); }catch(_){}
    seekFromX(e.clientX);
  });
  sb.addEventListener('pointermove',e=>{ if(TL.seeking) seekFromX(e.clientX); });
  sb.addEventListener('pointerup',()=>{ TL.seeking=false; });
  sb.addEventListener('pointercancel',()=>{ TL.seeking=false; });
  $('timeline').addEventListener('click',e=>{
    if(e.target.closest('.mk')) return;
    const D=TL.duration||0;
    if(!D){ tlMsg('请先载入音频'); return; }
    const r=$('timeline').getBoundingClientRect();
    const frac=Math.min(1,Math.max(0,(e.clientX-r.left)/r.width));
    addMarkerAtTime(frac*D);
  });
  $('cfgModal').addEventListener('click',e=>{ if(e.target===$('cfgModal')) closeConfigPicker(); });
  $('resumeModal').addEventListener('click',e=>{ if(e.target===$('resumeModal')) closeResumeModal(null); });
  $('igModal').addEventListener('click',e=>{ if(e.target===$('igModal')&&!IG.busy) closeIgModal(); });
  $('relayWarnModal').addEventListener('click',e=>{ if(e.target===$('relayWarnModal')) closeRelayWarn(); });
  $('settingsModal').addEventListener('click',e=>{ if(e.target===$('settingsModal')) closeSettings(); });
  $('filePickerModal').addEventListener('click',e=>{ if(e.target===$('filePickerModal')) closeFilePicker(); });
  $('fpDir').addEventListener('keydown',e=>{
    if(e.key==='Enter'){ e.preventDefault(); fpGo(); }
  });
  onRelayToggle();
  onTargetChange();
  setModule(MODULE);
  check(); tick();
}
async function pick(key){
  const inp=document.createElement('input');inp.type='file';
  inp.onchange=async()=>{ if(!inp.files[0])return;
    const fd=new FormData();fd.append('file',inp.files[0]);
    const r=await (await fetch('/api/upload',{method:'POST',body:fd})).json();
    if(r.path){ $(key).value=r.path; check(); } };
  inp.click();
}
function cfgStr(v,fb){ return (v===undefined||v===null)?(fb===undefined?'':fb):String(v); }
let MODEL_SETTINGS=null;let MODEL_FIELD_LABELS={};let SETTINGS_BUSY=false;
let PICK_TARGET='';let FP_DIR='';let FP_PARENT='';
function msFmtSize(n){
  n=Number(n)||0; if(!n) return '';
  if(n>=1073741824) return (n/1073741824).toFixed(2)+' GB';
  if(n>=1048576) return (n/1048576).toFixed(1)+' MB';
  return Math.max(1,Math.round(n/1024))+' KB';
}
function renderModelSettings(d){
  MODEL_SETTINGS=d; MODEL_FIELD_LABELS={};
  let h='';
  (d.groups||[]).forEach(g=>{
    h+='<div class="setgroup"><div><b>'+esc(g.title)+'</b></div>';
    if(g.hint) h+='<div class="hint" style="margin-top:0">'+esc(g.hint)+'</div>';
    (g.fields||[]).forEach(f=>{
      MODEL_FIELD_LABELS[f.key]=f.label;
      const st=f.exists?('✓ 已找到'+(f.size?' · '+msFmtSize(f.size):'')):(f.value?'✗ 文件不存在':'未选择');
      h+='<div class="setrow"><label>'+esc(f.label)+
         '<span class="msstate '+(f.exists?'g':'e')+'" id="msState_'+esc(f.key)+'">'+esc(st)+'</span></label>'+
         '<div style="display:flex;gap:6px;align-items:center">'+
         '<input type="text" id="msInput_'+esc(f.key)+'" data-mkey="'+esc(f.key)+'" value="'+esc(f.value||'')+'" spellcheck="false" autocomplete="off">'+
         '<button type="button" class="sec" style="white-space:nowrap" data-mkey="'+esc(f.key)+'" onclick="openModelPicker(this.dataset.mkey)">选择…</button>'+
         '</div>'+((f.hint)?'<div class="hint">'+esc(f.hint)+'</div>':'')+'</div>';
    });
    h+='</div>';
  });
  $('settingsGroups').innerHTML=h;
  document.querySelectorAll('#settingsGroups input[data-mkey]').forEach(inp=>{
    inp.addEventListener('input',()=>markSettingDirty(inp.dataset.mkey));
  });
}
function markSettingDirty(key){
  const s=$('msState_'+key);
  if(s){ s.textContent='已修改 · 未保存'; s.className='msstate w'; }
  $('settingsMsg').textContent='';
}
function openSettings(){
  $('settingsModal').style.display='flex';
  $('settingsMsg').textContent='';
  loadModelSettings();
}
function closeSettings(){ $('settingsModal').style.display='none'; closeFilePicker(); }
async function loadModelSettings(){
  $('settingsGroups').innerHTML='<div class="hint">读取中…</div>';
  try{
    const r=await fetch('/api/model-settings');
    const d=await r.json().catch(()=>({error:'读取失败'}));
    if(!r.ok||d.error){
      $('settingsGroups').innerHTML='<div class="chk"><span class="e">读取失败：'+esc(d.error||r.status)+'</span></div>';
      return;
    }
    renderModelSettings(d);
    const n=(d.warnings||[]).length;
    $('settingsMsg').textContent=n?('尚有 '+n+' 个模型路径未选择或不存在，请逐个点「选择…」设置。'):'';
  }catch(e){
    $('settingsGroups').innerHTML='<div class="chk"><span class="e">读取失败：请求错误</span></div>';
  }
}
async function saveModelSettings(){
  if(SETTINGS_BUSY) return;
  SETTINGS_BUSY=true; const btn=$('settingsSaveBtn'); if(btn) btn.disabled=true;
  try{
    const values={};
    document.querySelectorAll('#settingsGroups input[data-mkey]').forEach(inp=>{
      values[inp.dataset.mkey]=inp.value.trim();
    });
    const r=await fetch('/api/model-settings',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({values:values})});
    const d=await r.json().catch(()=>({error:'请求错误'}));
    if(!r.ok||d.error){ $('settingsMsg').textContent='保存失败：'+(d.error||r.status); return; }
    renderModelSettings(d);
    const warnings=d.warnings||[];
    $('settingsMsg').textContent=warnings.length?('已保存；尚有 '+warnings.length+' 个模型路径未选择或不存在。'):'已保存。';
    notify('模型路径设置已保存');
  }catch(e){
    $('settingsMsg').textContent='保存失败：请求错误';
  }finally{
    SETTINGS_BUSY=false; if(btn) btn.disabled=false;
  }
}
function openModelPicker(key){
  PICK_TARGET=key;
  $('fpTitle').textContent='选择模型文件 · '+(MODEL_FIELD_LABELS[key]||key);
  const inp=$('msInput_'+key);
  $('filePickerModal').style.display='flex';
  loadBrowse(inp?inp.value.trim():'');
}
function closeFilePicker(){ $('filePickerModal').style.display='none'; }
async function loadBrowse(dir){
  $('fpMsg').textContent='读取中…';
  try{
    const r=await fetch('/api/browse?dir='+encodeURIComponent(dir||''));
    const d=await r.json().catch(()=>({error:'读取失败'}));
    if(!r.ok||d.error){
      $('fpMsg').textContent='读取失败：'+(d.error||r.status);
      $('fpList').innerHTML='';
      return;
    }
    FP_DIR=d.dir||''; FP_PARENT=d.parent||'';
    $('fpDir').value=FP_DIR;
    $('fpMsg').textContent='当前目录：'+FP_DIR;
    $('fpRoots').innerHTML=(d.roots||[]).map(p=>
      '<button type="button" class="sec" style="padding:2px 8px;font-size:11px" data-path="'+
      esc(p)+'" onclick="loadBrowse(this.dataset.path)">'+esc(p)+'</button>').join('');
    let h='';
    (d.dirs||[]).forEach(x=>{
      h+='<button type="button" class="cfgitem" data-path="'+esc(x.path)+
         '" onclick="loadBrowse(this.dataset.path)"><b>📁 '+esc(x.name)+'</b><span>目录</span></button>';
    });
    (d.files||[]).forEach(x=>{
      h+='<button type="button" class="cfgitem" data-path="'+esc(x.path)+
         '" onclick="fpPick(this.dataset.path)"><b>'+esc(x.name)+'</b><span>'+esc(msFmtSize(x.size))+'</span></button>';
    });
    $('fpList').innerHTML=h||'<div class="hint">当前目录没有可选的模型文件（只显示 .safetensors / .pt / .bin 等）。</div>';
  }catch(e){
    $('fpMsg').textContent='读取失败：请求错误';
  }
}
function fpGo(){ loadBrowse($('fpDir').value.trim()); }
function fpUp(){ if(FP_PARENT) loadBrowse(FP_PARENT); }
function fpPick(path){
  if(!PICK_TARGET) return;
  const inp=$('msInput_'+PICK_TARGET);
  if(inp){ inp.value=path; markSettingDirty(PICK_TARGET); }
  closeFilePicker();
}
function collectGenerateConfig(){
  return {
    version:2, module:'generate',
    prompt_mode:$('promptMode').value||'speak',
    inputs:{audio:$('audio').value.trim(),image:$('image').value.trim()},
    prompts:{
      subject_definitions:$('p1').value, summary:$('p2').value,
      retention_analysis:$('p3').value, detailed_description:$('p4').value,
      overall_soundscape:$('p5').value
    },
    size:{value:$('size').value.trim(),select:$('sizeSel').value,
      width:$('sizeW').value.trim(),height:$('sizeH').value.trim()},
    spark:!!$('sparkOn').checked,
    selflift:{
      enabled:!!$('selfliftOn').checked,
      s1:parseInt($('slfS1').value,10)||3, s2:parseInt($('slfS2').value,10)||2,
      scale:normalizeSelfliftScale($('slfScale').value)
    },
    seed:$('seed').value.trim(), tag:$('tag').value.trim(),
    timeline:{
      start_first:!!TL.startFirst, end_image:TL.endImage||'', end_last:!!TL.endLast,
      markers:TL.markers.map(m=>({
        desired:Number(m.desired)||0, image:cfgStr(m.image).trim(),
        first:!!m.first, last:!!m.last, start:!!m.start, end:!!m.end,
        prompt_on:!!m.promptOn,
        prompts:{subject_definitions:cfgStr(m.ps1),summary:cfgStr(m.ps2),
          detailed_description:cfgStr(m.ps4)}
      }))
    }
  };
}
function normalizeConfigMarkers(raw){
  const arr=Array.isArray(raw)?raw:[];
  const out=arr.map(sm=>{
    const s=(sm&&typeof sm==='object')?sm:{};
    let d=Number((s.desired!==undefined&&s.desired!==null)?s.desired:s.time);
    if(!Number.isFinite(d)) d=0;
    const pr=(s.prompts&&typeof s.prompts==='object')?s.prompts:{};
    return {
      desired:d, time:d, frame:0, image:cfgStr(s.image),
      first:!!s.first, last:!!s.last, start:!!s.start, end:!!s.end,
      promptOn:!!(s.prompt_on!==undefined?s.prompt_on:s.promptOn),
      ps1:cfgStr(pr.subject_definitions!==undefined?pr.subject_definitions:s.ps1),
      ps2:cfgStr(pr.summary!==undefined?pr.summary:s.ps2),
      ps4:cfgStr(pr.detailed_description!==undefined?pr.detailed_description:s.ps4)
    };
  }).sort((a,b)=>a.desired-b.desired);
  out.forEach((m,i)=>{ m.id=i+1; });
  return out;
}
function checkConfigMarkers(ms){
  if(ms.filter(m=>m.start).length>1||ms.filter(m=>m.end).length>1)
    throw new Error('配置中开始点/结束点各只能有一个');
  const si=ms.findIndex(m=>m.start), ei=ms.findIndex(m=>m.end);
  if(si>=0&&ei>=0&&si>=ei)
    throw new Error('配置中的开始点必须早于结束点');
}
async function applyGenerateConfig(cfg){
  if(!cfg||typeof cfg!=='object'||Array.isArray(cfg)) throw new Error('配置文件格式错误');
  GEN_CHOICE=null;GEN_CHOICE_TAG='';
  if(cfg.module&&cfg.module!=='generate') throw new Error('这不是生成模块的配置');
  const inputs=(cfg.inputs&&typeof cfg.inputs==='object')?cfg.inputs:{};
  const prompts=(cfg.prompts&&typeof cfg.prompts==='object')?cfg.prompts:null;
  const tlCfg=(cfg.timeline&&typeof cfg.timeline==='object')?cfg.timeline:{};
  const ms=normalizeConfigMarkers(tlCfg.markers);
  checkConfigMarkers(ms);
  const mode=(cfg.prompt_mode==='sing'||cfg.prompt_mode==='speak')?cfg.prompt_mode:'speak';
  setPromptMode(mode);
  if(prompts){
    $('p1').value=cfgStr(prompts.subject_definitions);
    $('p2').value=cfgStr(prompts.summary);
    $('p3').value=cfgStr(prompts.retention_analysis);
    $('p4').value=cfgStr(prompts.detailed_description);
    $('p5').value=cfgStr(prompts.overall_soundscape);
    composePrompt();
  }
  $('audio').value=cfgStr(inputs.audio);
  $('image').value=cfgStr(inputs.image);
  const sc=cfg.size;
  if(sc&&typeof sc==='object'&&!Array.isArray(sc)){
    $('sizeSel').value=cfgStr(sc.select);
    $('sizeW').value=cfgStr(sc.width);
    $('sizeH').value=cfgStr(sc.height);
    let sv=cfgStr(sc.value);
    if(!sv&&sc.width&&sc.height) sv=cfgStr(sc.width)+'x'+cfgStr(sc.height);
    $('size').value=sv;
    updateSizeInputs();
  } else if(typeof sc==='string'&&sc.trim()){
    setSize(sc.trim());
  } else {
    setSize('544x960');
  }
  const sp=cfg.spark;
  $('sparkOn').checked=!(sp===false||sp==='false'||sp===0||sp==='0'||sp==='off');
  const slf=(cfg.selflift&&typeof cfg.selflift==='object')?cfg.selflift:{};
  $('selfliftOn').checked=!!slf.enabled;
  $('slfS1').value=(slf.s1!==undefined&&slf.s1!==null&&slf.s1!=='')?slf.s1:3;
  $('slfS2').value=(slf.s2!==undefined&&slf.s2!==null&&slf.s2!=='')?slf.s2:2;
  $('slfScale').value=(slf.scale!==undefined&&slf.scale!==null&&slf.scale!=='')?slf.scale:1.5;
  onSelfliftToggle();
  normalizeSelfliftInputs();
  $('seed').value=cfgStr(cfg.seed);
  $('tag').value=cfgStr(cfg.tag);
  TL.audioPath=null;
  TL.keepMarkersOnAudioChange=false;
  syncAudio();
  TL.startFirst=!!tlCfg.start_first;
  TL.endImage=cfgStr(tlCfg.end_image);
  TL.endLast=!!tlCfg.end_last;
  TL.markers=ms;
  TL.nextId=ms.length+1;
  TL.selectedId=null;
  const p=$('audio').value.trim();
  let planErr='';
  if(p){
    tlMsg('');
    const plan=await planTimeline();
    if(!plan) planErr=TL.planError||'时间线规划失败';
  } else {
    renderTimeline();
  }
  await check();
  if(planErr) tlMsg(planErr+'（配置已全部加载，请重新选择缺失资源）');
}
async function saveGenerateConfig(){
  if(BUSY) return;
  const def=($('tag').value.trim()||'generate')+'_config';
  const raw=prompt('保存配置文件名（不需要写 .json）：',def);
  if(raw===null) return;
  const name=raw.trim();
  if(!name){ err('请填写配置文件名'); return; }
  await doSaveConfig(name,false);
}
async function doSaveConfig(name,overwrite){
  let r,d;
  try{
    r=await fetch('/api/config/save',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({name:name,config:collectGenerateConfig(),overwrite:!!overwrite})});
    d=await r.json();
  }catch(e){ err('保存配置失败：请求错误'); return; }
  if(r.status===409&&d&&d.exists){
    if(overwrite){ err('保存配置失败：配置已存在'); return; }
    if(!confirm('配置 '+(d.name||name)+' 已存在，是否覆盖？')) return;
    return doSaveConfig(name,true);
  }
  if(!r.ok||d.error){ err('保存配置失败：'+(d.error||r.status)); return; }
  notify('已保存配置：'+(d.path||d.name||name));
}
function openConfigPicker(){
  if(BUSY) return;
  $('cfgModal').style.display='flex';
  refreshConfigList();
}
function closeConfigPicker(){ const m=$('cfgModal'); if(m) m.style.display='none'; }
async function refreshConfigList(){
  const box=$('cfgList');
  if(!box) return;
  box.textContent='读取中…';
  try{
    const r=await fetch('/api/configs');
    const d=await r.json().catch(()=>({error:'读取失败'}));
    if(!r.ok||d.error){ box.textContent='读取失败：'+(d.error||r.status); return; }
    const list=d.configs||[];
    if(!list.length){ box.textContent='config 目录下还没有配置文件'; return; }
    box.innerHTML=list.map(c=>
      `<button class="cfgitem" onclick="loadConfigByName(this.getAttribute('data-name'))" data-name="${esc(c.name)}">`+
      `<b>${esc(c.name)}</b><span>${esc(c.mtime||'')}</span></button>`).join('');
  }catch(e){ box.textContent='读取失败'; }
}
async function loadConfigByName(name){
  try{
    const r=await fetch('/api/config/load?name='+encodeURIComponent(name));
    const d=await r.json().catch(()=>({error:'读取配置失败'}));
    if(!r.ok||d.error){ closeConfigPicker(); err('加载配置失败：'+(d.error||r.status)); return; }
    await applyGenerateConfig(d.config);
    closeConfigPicker();
    const missing=MISSING_PATHS.size;
    notify('已加载配置：'+name+(missing?`（${missing} 个路径不存在，已标红，请逐个重新选择）`:''));
    await afterConfigLoaded();
  }catch(e){
    closeConfigPicker();
    err('加载配置失败：'+(e&&e.message?e.message:'格式错误'));
  }
}
function pickConfigFile(){
  const inp=document.createElement('input'); inp.type='file'; inp.accept='.json,application/json';
  inp.onchange=async()=>{
    if(!inp.files||!inp.files[0]) return;
    try{
      const text=await inp.files[0].text();
      await applyGenerateConfig(JSON.parse(text));
      closeConfigPicker();
      const missing=MISSING_PATHS.size;
      notify('已加载配置：'+inp.files[0].name+(missing?`（${missing} 个路径不存在，已标红，请逐个重新选择）`:''));
      await afterConfigLoaded();
    }catch(e){
      closeConfigPicker();
      err('加载配置失败：'+(e&&e.message?e.message:'文件格式错误'));
    }
  };
  inp.click();
}
async function afterConfigLoaded(){
  GEN_CHOICE=null;GEN_CHOICE_TAG='';
  if(BUSY) return;
  if(MISSING_PATHS.size) return;
  const tag=$('tag').value.trim();
  if(!tag) return;
  const info=await fetchGenerateExisting(tag);
  if(!info.existing) return;
  const choice=await askResumeModal(info);
  if(!choice) return;
  GEN_CHOICE=choice==='resume'?'resume':'fresh';
  GEN_CHOICE_TAG=tag;
}
async function fetchGenerateExisting(tag){
  try{
    const r=await fetch('/api/generate/existing?tag='+encodeURIComponent(tag));
    const d=await r.json();
    if(!r.ok||d.error) return {existing:false,resumable:false};
    return d;
  }catch(e){ return {existing:false,resumable:false}; }
}
function resumeMessage(info){
  let bits=[];
  if(info.manifest&&info.total) bits.push(`已完成窗口 ${info.done||0}/${info.total} 个`);
  else if(info.done) bits.push(`已完成窗口 ${info.done} 个`);
  if(info.legacy_parts) bits.push(`旧版分段文件 ${info.legacy_parts} 个`);
  if(info.window_files&&!info.manifest) bits.push(`窗口视频 ${info.window_files} 个`);
  let m=`标签 <b>${esc(info.tag||'')}</b> 下发现已有生成文件`+(bits.length?'：'+bits.join('、'):'')+'。';
  if(info.resumable) m+='<br>可以接着上次继续，只补生成剩余窗口，完成后统一合并全部窗口。';
  else if(info.legacy_parts&&!info.manifest) m+='<br>这些旧版分段是 INT8/dense 产物，与当前 INT4-w4a4/Spark 配置不同；请重新开始，清理后从第 1 个窗口生成。';
  else m+='<br>无法确认这些文件可复用；建议重新开始，清理过程文件后从第 1 个窗口生成。';
  return m;
}
function askResumeModal(info){
  return new Promise(resolve=>{
    if(RESUME_WAIT){ const old=RESUME_WAIT; RESUME_WAIT=null; old(null); }
    RESUME_INFO=info; RESUME_WAIT=resolve; RESUME_BUSY=false;
    $('resumeInfo').innerHTML=resumeMessage(info);
    $('resumeContinueBtn').disabled=!info.resumable;
    $('resumeContinueBtn').textContent=info.resumable?`接着上次继续${info.done?`（复用 ${info.done} 个）`:''}`:'没有可续跑的窗口';
    $('resumeRestartBtn').disabled=false;
    $('resumeModal').style.display='flex';
  });
}
function closeResumeModal(choice){
  if(RESUME_BUSY) return;
  $('resumeModal').style.display='none';
  const wait=RESUME_WAIT; RESUME_WAIT=null; RESUME_INFO=null;
  if(wait) wait(choice||null);
}
async function chooseResume(choice){
  if(RESUME_BUSY||!RESUME_INFO) return;
  RESUME_BUSY=true;
  const info=RESUME_INFO;
  if(choice==='restart'){
    $('resumeContinueBtn').disabled=true; $('resumeRestartBtn').disabled=true;
    try{
      const r=await fetch('/api/generate/clean',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({tag:info.tag})});
      const d=await r.json().catch(()=>({error:'清理失败'}));
      if(!r.ok||d.error){ err('清理失败：'+(d.error||r.status)); RESUME_BUSY=false; $('resumeRestartBtn').disabled=false; $('resumeContinueBtn').disabled=!info.resumable; return; }
      notify('已清理已有生成过程文件，将重新开始');
    }catch(e){ err('清理失败：请求错误'); RESUME_BUSY=false; $('resumeRestartBtn').disabled=false; $('resumeContinueBtn').disabled=!info.resumable; return; }
  } else {
    notify('将接着上次继续，只补生成剩余窗口');
  }
  RESUME_BUSY=false;
  $('resumeModal').style.display='none';
  const wait=RESUME_WAIT; RESUME_WAIT=null; RESUME_INFO=null;
  if(wait) wait(choice);
}
async function check(){
  syncAudio();
  const paths=[$('audio').value.trim(),$('image').value.trim(),TL.endImage.trim(),
    ...TL.markers.map(m=>String(m.image||'').trim())].filter(Boolean);
  const body={size:$('size').value,audio:$('audio').value.trim(),image:$('image').value.trim(),paths};
  const v=await (await fetch('/api/validate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})).json();
  MISSING_PATHS=new Set(v.missing_paths||[]);
  applyMissingPathMarks();
  let h='';
  if(v.px) h+=`<span class="${v.ok?'g':'e'}">${v.orient==='landscape'?'横版':'竖版'} ${(v.px/1e6).toFixed(2)} MP · 耗时 ×${v.ratio}</span> `;
  (v.infos||[]).forEach(i=>h+=`<span class="g">${i}</span> `);
  (v.errors||[]).forEach(e=>h+=`<span class="e">✗ ${e}</span> `);
  (v.warnings||[]).forEach(w=>h+=`<span class="w">⚠ ${w}</span> `);
  const missingN=(v.missing_paths||[]).length;
  if(missingN) h+=`<span class="e">✗ ${missingN} 个路径不存在（已标红，请重新选择）</span> `;
  $('sizeChk').innerHTML=h||'';
  const bad=(v.errors||[]).length>0||missingN>0;
  GEN_BAD=bad; applyButtons();
  const st=$('startImageTxt');
  if(st) st.textContent='参考图：'+($('image').value.trim()||'未填写（上方必填）');
  onSelfliftChange();
  return v;
}
async function start(module,probe){
  if(IG.busy){ err('生图/改图任务在跑，请先等待或用“停止”结束它'); return; }
  ok();
  const body={module:module,tag:$('tag').value.trim()};
  if(module==='generate'){
    const v=await check(); if(!v.ok){ err('参数无效：'+(v.errors||[]).join('；')); return; }
    if((v.missing_paths||[]).length){ err('还有缺失路径（已标红），请先重新选择对应文件'); return; }
    Object.assign(body,{audio:$('audio').value.trim(),image:$('image').value.trim(),
      prompt:$('prompt').value.trim(),size:$('size').value.trim(),seed:parseInt($('seed').value)||20261214,
      probe:probe});
    body.spark=!!$('sparkOn').checked;
    if(!body.audio||!body.image||!body.prompt){ err('音频、参考图、提示词三项必填'); return; }
    const plan=await planTimeline();
    if(!plan){ err('时间线规划失败：'+(TL.planError||'请确认音频有效')); return; }
    const si=effectiveStartIndex();
    const ei=effectiveEndIndex();
    if(si>=0&&ei>=0&&si>=ei){ err('开始点必须早于结束点'); return; }
    if(!effectiveSegments().length){ err('当前时间线没有可生成的片段'); return; }
    body.timeline={
      start_first:si<0?TL.startFirst:false,
      end_image:ei<0?TL.endImage.trim():'',
      end_last:ei<0?TL.endLast:false,
      markers:TL.markers.map(m=>({time:m.time,image:m.image.trim(),first:!!m.first,last:!!m.last,
        start:!!m.start,end:!!m.end,prompt:markerPromptText(m)})),
    };
    const slf={enabled:!!$('selfliftOn').checked};
    if(slf.enabled){
      normalizeSelfliftInputs();
      slf.s1=parseInt($('slfS1').value,10)||3;
      slf.s2=parseInt($('slfS2').value,10)||2;
      slf.scale=normalizeSelfliftScale($('slfScale').value);
    }
    body.selflift=slf;
  } else if(module==='qc'){
    body.video=$('qcVideo').value.trim();
  } else {
    body.video=$('deliverVideo').value.trim();
    let target=$('targetSel').value;
    if(target==='custom'){
      const tw=$('targetW').value.trim(), th=$('targetH').value.trim();
      if(!tw||!th){ err('请填写自定义目标分辨率的宽和高'); return; }
      target=tw+'x'+th;
    }
    body.target=target;
    body.out=$('deliverOut').value.trim();
    const relay={enabled:!!$('relayOn').checked};
    if(relay.enabled){
      relay.scale=$('relayScale').value;
      relay.detail=$('relayDetail').value.trim();
      relay.interval=$('relayInterval').value.trim();
      relay.quant=$('relayQuant').value;
    }
    body.relayvsr=relay;
  }
  if(module==='generate' && !probe){
    if(GEN_CHOICE && GEN_CHOICE_TAG!==body.tag){ GEN_CHOICE=null; GEN_CHOICE_TAG=''; }
    if(!GEN_CHOICE){
      const info=await fetchGenerateExisting(body.tag);
      if(info.existing){
        const choice=await askResumeModal(info);
        if(!choice) return;
        GEN_CHOICE=choice==='resume'?'resume':'fresh';
        GEN_CHOICE_TAG=body.tag;
      }
    }
    if(GEN_CHOICE==='resume') body.resume=true;
    else if(GEN_CHOICE==='fresh') body.fresh=true;
  }
  const r=await (await fetch('/api/start',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})).json();
  if(r.error){
    if(r.preflight){ showRelayPreflight(r.preflight); return; }
    err(r.error+(r.detail?'：'+r.detail.join('；'):'')); return;
  }
  if(!body.tag&&r.tag){ $('tag').value=r.tag; }
  if(module==='generate' && !probe){ GEN_CHOICE=null; GEN_CHOICE_TAG=''; }
  $('result').style.display='none'; poll=setInterval(tick,1200); tick();
}
async function stopJob(){ await fetch('/api/stop',{method:'POST'}); }
const MOD_LABEL={generate:'生成',qc:'画面质检修复',deliver:'缩放裁剪'};
function gpuBad(g){ return !!(g && g.stuck); }
async function tick(){
  const s=await (await fetch('/api/status')).json();
  const pill=$('slotPill');
  if(s.running){ pill.className='pill run'; pill.textContent='运行中 · '+(MOD_LABEL[s.module]||s.mode); }
  else if(s.tag&&(s.returncode===0)){ pill.className='pill run'; pill.textContent='已完成'; }
  else if(s.tag){ pill.className='pill err'; pill.textContent='已结束 (exit '+s.returncode+')'; }
  else { pill.className='pill'; pill.textContent='空闲'; }
  const busy=!!s.running;
  BUSY=busy; applyButtons();
  $('btnProbe').classList.toggle('runon',busy&&s.module==='generate'&&s.mode==='probe');
  $('btnFull').classList.toggle('runon',busy&&s.module==='generate'&&s.mode!=='probe');
  $('btnQc').classList.toggle('runon',busy&&s.module==='qc');
  $('btnDeliver').classList.toggle('runon',busy&&s.module==='deliver');
  const modeLabel=s.mode==='probe'?'试渲':(MOD_LABEL[s.module]||'');
  let title='当前任务';
  if(s.tag) title+=` · ${s.tag}（${modeLabel}${s.module==='generate'&&s.size?' '+s.size:''}${s.module==='generate'&&s.frames?' · '+s.frames+' 帧':''}）`;
  $('jobTitle').textContent=title;
  const lf=$('logFile');
  if(s.log_file){ lf.style.display='block'; lf.textContent='本次日志：'+s.log_file; }
  else { lf.style.display='none'; lf.textContent=''; }
  $('elapsed').textContent=s.tag?(s.est_min>0?`已用 ${s.elapsed_min} min / 预估 ${s.est_min} min`:`已用 ${s.elapsed_min} min`):'';
  $('bar').style.width=(s.progress*100).toFixed(1)+'%';
  const lg=$('log');
  if(s.tag){
    lg.style.display='block';
    const txt=(s.log_tail||[]).join('\n');
    if(lg.textContent!==txt){
      const stick=lg.scrollHeight-lg.scrollTop-lg.clientHeight<32;
      lg.textContent=txt;
      if(stick) lg.scrollTop=lg.scrollHeight;
    }
  } else { lg.style.display='none'; }
  const g=$('gpu');
  if(s.gpu){ g.innerHTML=`GPU 利用率 <b>${s.gpu.util}%</b> · 功耗 <b>${s.gpu.power} W</b>`+
    (gpuBad(s.gpu)?' <b style="color:var(--err)">（功耗<60 W 且温度<50°C 持续 5s：疑似空转卡死，考虑停止）</b>':'')+
    ` · 温度 <b>${s.gpu.temp}°C</b> · 显存 <b>${(s.gpu.mem/1024).toFixed(1)} GB</b>`; }
  else g.textContent='GPU 待任务启动';
  if(s.final){ $('result').style.display='block';
    $('player').src='/api/media?p='+encodeURIComponent(s.final);
    $('finalPath').textContent='产物：'+s.final; }
  if(!s.running&&poll){ clearInterval(poll); poll=null; }
}
init();
</script></body></html>"""

if __name__ == "__main__":
    port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8787
    print(f"Film 控制台: http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, threaded=True)
