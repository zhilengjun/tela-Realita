# Ideogram 4.6 改图

> **本机已可用（2026-12-15 更新）**：tela v0.5.21（abi v5，当日替换二进制）已编译 Ideogram 4.6 家族
> （PR #299，在 v0.5.20→v0.5.21 区间合入）。`tela.dll` 内 `ideogram` 9 处、`snapback` 3 处。
> 本次实跑验证：`--snapback on` + 9.0 GB INT8 权重 + qwen3vl_8b_int8 + flux2-vae 全部就位，
> 768×1344 舞台图局部换道具（麦克风→白玫瑰），脸/衣服/舞台锁死无接缝，**11.9 s / 峰值 11.0 GiB**，
> 退出码 0。v0.5.20 时代的"不可用"结论已作废。
>
> 注意：`render --help` 的 quant 列表里**不列** `--snapback`（它是家族专属参数），
> 用 `grep -c -a ideogram tela.dll` 或直接实跑判断可用性，比翻 help 可靠。

来源：tela 自带文档 `skills/tela/tasks/image-edit.md`、`models/ideogram-4.6.md`（tela 0.5.21），此处按实际模型改写。

模型：`diffusion_models/ideogram_4.6_int8_convrot.safetensors`（9.0 GB）
配套：`text_encoders/qwen3vl_8b_int8_convrot.safetensors`、`vae/flux2-vae.safetensors`（自动发现）

架构：9.3B 单流 flow-matching DiT，12 步，**CFG-free**（`--cfg > 1` 和 `--prompt-neg` 会直接报错），Qwen3-VL-8B 文本编码，Flux.2 32 通道 VAE，原生 `--snapback`。

---

## 1. `--snapback` 怎么选

VAE 解码后把**未改动区域**按 60 px CIE Lab 匹配的羽化边界锁回 `--ref`，所以没有接缝光晕。

| 场景 | 用法 |
|---|---|
| 换道具、换表情、换衣服、换宠物，其余不动 | `--snapback on`（输出尺寸须等于 `ref[0]`） |
| 多轮连续编辑（e01→e02→e03） | `--snapback on`，每轮输出当下轮的 `--ref` |
| 换背景、白天转夜景、改天气、整体风格迁移 | `--snapback off` |

`on` 的两个约束：**不要传 `--size`**（会让 snapback 失配，模型内部自会把 `ref[0]` 对齐到 32 倍数再缩回原尺寸）；**不要套 `--preset ideogram4.6`**（它钉死 1024×1024）。

提示词里显式写"哪些保持不动"（`Keep her face, hair, and the cafe completely unchanged.`），编辑 diff 会收得更紧。

---

## 2. 常用配方

```bash
M=${COMFYUI_MODELS:-$TELA_MODELS}

# 局部换道具
tela render --checkpoint $M/diffusion_models/ideogram_4.6_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 \
  --ref portrait.png --snapback on --steps 12 --seed 42 \
  --prompt "Replace the white espresso cup with a chilled glass of orange spritz. Keep her face, dress and the cafe completely unchanged." \
  -o edit_cup.png

# 换表情
tela render ... --ref portrait.png --snapback on --steps 12 --seed 42 \
  --prompt "Change her serious expression into a warm candid laugh with eyes crinkled. Keep identity, hair, cup and background unchanged." \
  -o edit_laugh.png

# 整幅重画光照（背景必须换）
tela render ... --ref portrait.png --snapback off --size 1024x1408 --steps 12 --seed 42 \
  --prompt "Keep the same woman, pose and framing, but turn the sunny plaza behind her into a rain-soaked neon night with reflecting wet cobblestones." \
  -o edit_night.png

# 双参考换装：第一个 --ref 给人物，第二个给服装
tela render ... --ref cafe_portrait.png --ref outfit.jpg --snapback on --steps 12 --seed 42 \
  --prompt "Replace the dress on the woman in the first image with the black tank top and leather skirt from the second image. Keep her face, hairstyle and the cafe unchanged." \
  -o outfit_swap.png
```

双参考时顺序很重要：人物/角色表放第一个（"the first image"），服装放第二个。角色三视图换装要显式写"strict front view" / "strict back view"，否则背面板会扭向镜头。

低显存：`--vram-budget 8gb` 正常，最低 `--vram-budget 3gb --ram-budget 8gb`（峰值 2.64 GiB）。

---

## 3. 重放与元数据

渲染结果默认把完整 `RenderSpec` 写进 PNG 的 `tEXt` 块，可 1:1 重放或改单个参数：

```bash
tela render --from edit_cup.png -o replay.png                      # 1:1 重放
tela render --from edit_cup.png --seed 99 -o s99.png               # 换种子
tela render --from edit_cup.png --snapback off --prompt "..." -o b.png
tela render --from edit_cup.png --metadata none -o clean.png       # 去掉元数据再发布
```

---

## 4. 几何约束

- 单边 256~8192，最大 4096×4096（16.7 MP），宽高比最大 6:1
- 边长须为 16 的倍数（推荐 32）
- 省略 `--size` 时按 `ref[0]` 自动定尺寸（`--snapback on` 的前提）
- 只要 `--sampler euler`，其他采样器直接报错
