#!/usr/bin/env python3
"""全局模型路径设置。

工作台里所有用到的模型文件都由设置界面手动指定，按这里的固定路径传给
Tela，不再依赖 Tela 的自动搜索/回退。设置保存在 config/model_paths.json。
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CONFIG_DIR = os.path.join(ROOT, "config")
SETTINGS_PATH = os.path.join(CONFIG_DIR, "model_paths.json")

# 界面分组与字段元数据；不带任何默认模型路径，所有路径由用户在设置界面手动选择。
MODEL_GROUPS = [
    {
        "id": "h3",
        "title": "H3 视频生成",
        "hint": "生成模块使用；每个文件都按这里保存的路径显式传给 Tela。",
        "fields": [
            {
                "key": "h3_checkpoint",
                "label": "H3 主模型（DiT）",
                "hint": "选择 INT4 权重时默认按 W4A4 运行；选择 INT8 权重时按 INT8 运行。",
            },
            {
                "key": "h3_text_encoder",
                "label": "H3 文本/参考编码器（Qwen3VL 32B）",
                "hint": "文件名含 int4 的 4-bit 编码器按 W4A8 运行，其余默认按 INT8 运行。",
            },
            {
                "key": "h3_video_vae",
                "label": "H3 视频 VAE",
                "hint": "视频解码用的 ViT3D VAE；默认 INT8 版本。",
            },
            {
                "key": "h3_audio_vae",
                "label": "H3 音频 VAE",
                "hint": "生成音轨用的 BigVGAN 音频 VAE。",
            },
            {
                "key": "h3_latent_upscaler",
                "label": "SelfLift 潜空间放大权重",
                "hint": "只在勾选 SelfLift 时使用。",
            },
        ],
    },
    {
        "id": "image",
        "title": "图像编辑（Ideogram 4.6）",
        "hint": "生图 / 改图弹窗使用。",
        "fields": [
            {
                "key": "image_checkpoint",
                "label": "Ideogram 4.6 主模型",
                "hint": "当前使用 INT8-ConvRot 权重。",
            },
            {
                "key": "image_text_encoder",
                "label": "Ideogram 文本编码器（Qwen3VL 8B）",
                "hint": "Ideogram 4.6 配套的 Qwen3VL 8B 文本编码器。",
            },
            {
                "key": "image_vae",
                "label": "Ideogram VAE（Flux2）",
                "hint": "Ideogram 生图 / 改图配套的 Flux.2 VAE。",
            },
        ],
    },
    {
        "id": "relay",
        "title": "RelayVSR 放大（缩放裁剪模块）",
        "hint": "只在交付模块启用对应倍率时使用。",
        "fields": [
            {
                "key": "relay_x2_model",
                "label": "RelayVSR x2 主模型",
                "hint": "交付模块选择 RelayVSR x2 时使用。",
            },
            {
                "key": "relay_x2_vae",
                "label": "RelayVSR x2 Flash VAE",
                "hint": "RelayVSR x2 配套的解码 VAE。",
            },
            {
                "key": "relay_x4_model",
                "label": "RelayVSR x4 主模型",
                "hint": "交付模块选择 RelayVSR x4 时使用。",
            },
            {
                "key": "relay_x4_vae",
                "label": "RelayVSR x4 Flash VAE",
                "hint": "RelayVSR x4 配套的解码 VAE。",
            },
        ],
    },
]


def normalize_path(value):
    """把设置里的路径整理成绝对路径（Windows 下统一用正斜杠）。"""
    s = str(value or "").strip().strip('"').strip("'")
    if not s:
        return ""
    s = os.path.expanduser(s)
    if not os.path.isabs(s):
        s = os.path.join(ROOT, s)
    return os.path.normpath(s).replace("\\", "/")


FIELD_BY_KEY = {field["key"]: field
                for group in MODEL_GROUPS for field in group["fields"]}


def load_model_paths(path=None):
    """读取已保存设置；未保存过的字段保持为空（必须手动选择）。"""
    values = {key: "" for key in FIELD_BY_KEY}
    try:
        with open(path or SETTINGS_PATH, encoding="utf-8") as fh:
            raw = json.load(fh)
    except (OSError, ValueError):
        return values
    if isinstance(raw, dict):
        for key in FIELD_BY_KEY:
            if key in raw and isinstance(raw[key], str):
                values[key] = normalize_path(raw[key])
    return values


def save_model_paths(values, path=None):
    """保存模型路径，返回整理后的完整设置。"""
    if not isinstance(values, dict):
        raise ValueError("模型设置格式错误")
    target = path or SETTINGS_PATH
    current = load_model_paths(target)
    for key in FIELD_BY_KEY:
        if key in values:
            current[key] = normalize_path(values[key])
    os.makedirs(os.path.dirname(target), exist_ok=True)
    tmp = target + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(current, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, target)
    return current


def missing_files(values, keys):
    """列出指定字段里未选择或文件不存在的说明。"""
    out = []
    for key in keys:
        field = FIELD_BY_KEY.get(key, {"label": key})
        p = str((values or {}).get(key) or "").strip()
        if not p or not os.path.isfile(p):
            out.append(f"{field['label']}（{p or '未选择'}）")
    return out


def main_quant_for_path(path):
    """主模型路径 → 运行时主模型精度。INT4 权重默认走 W4A4。"""
    name = os.path.basename(str(path or "").replace("\\", "/")).lower()
    if "int4" in name or "w4a4" in name:
        return "int4-w4a4"
    return "int8"


def language_quant_for_path(path):
    """文本编码器路径 → 界面旧语义的 INT4/INT8 档位。"""
    name = os.path.basename(str(path or "").replace("\\", "/")).lower()
    if "int4" in name or "w4a8" in name:
        return "int4"
    return "int8"


def text_quant_for_path(path):
    """文本编码器路径 → Tela 的 --quant text 档位（4-bit 实际为 W4A8）。"""
    return "w4a8" if language_quant_for_path(path) == "int4" else "int8"


def video_vae_quant_for_path(path):
    """视频 VAE 路径 → 视频 VAE 解码精度。"""
    name = os.path.basename(str(path or "").replace("\\", "/")).lower()
    return "fp16" if "fp16" in name else "int8"


def image_quant_for_path(path):
    """Ideogram 主模型路径 → dit 精度（可选 BF16，默认 INT8）。"""
    name = os.path.basename(str(path or "").replace("\\", "/")).lower()
    return "bf16" if "bf16" in name else "int8"


def image_text_quant_for_path(path):
    """Ideogram 文本编码器路径 → text 精度（可选 BF16，默认 INT8）。"""
    name = os.path.basename(str(path or "").replace("\\", "/")).lower()
    return "bf16" if "bf16" in name else "int8"
