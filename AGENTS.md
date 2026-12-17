# 工程说明（维护者 / 编码代理）

`README.md` 只保留面向使用者的操作说明；本文件记录实现结构、约束和排障细节。改动工程实现时请同步更新本文件。

## 环境与启动

- Windows 本地 Flask 工作台：`scripts/film_server.py`，只绑定 `127.0.0.1`（默认 8787）。
- `python`、`tela`、`ffmpeg` 都按命令名从 `PATH` 调用；不要写死本机绝对路径，也不要加工程旁 Tela 目录兜底或 `TELA_EXE` / `TELA_PYTHON` 环境变量。
- `start_film_server.bat` 只做 `cd /d "%~dp0"` 后执行 `python scripts\film_server.py`。批处理必须保持 **ASCII + CRLF**（LF 或 UTF-8 中文会让 Windows cmd 解析错位）。
- 模型路径全部由设置界面手动选择，保存到 `config/model_paths.json`（用户数据、被 gitignore）。代码中不内置模型默认路径；设置文件不存在或字段为空时，对应功能启动会返回缺失模型提示。
- 当前 Tela 为 0.5.23（abi v5），目标机 RTX 4070 12GB（sm_89）。Tela 的模型参数全按显式路径传，避免自动查找/回退。

## 目录与脚本

| 文件 | 作用 |
|---|---|
| `scripts/film_server.py` | 网页服务：页面、API、任务进程、日志、设置弹窗 |
| `scripts/model_settings.py` | 模型路径字段定义、读写、校验；按路径派生精度 |
| `scripts/make_film.py` | 命令行兼容入口：依次调用三个模块走完全流程 |
| `scripts/mod_generate.py` | 模块 ① 生成：音频预处理 + 参考图 + 按首尾帧持续画窗口渲染 → 母版 |
| `scripts/mod_qc_repair.py` | 模块 ② 画面质检修复：质检 + 自动修复 |
| `scripts/qc_autofix.py` | 质检自动修复的视频后处理：亮度平滑与自适应锐度 |
| `scripts/mod_scale_crop.py` | 模块 ③ 缩放裁剪：可选 RelayVSR + Lanczos 缩放/裁切 + 交付编码 |
| `scripts/film_common.py` | 模块共用：ffprobe、帧网格、QC 调用、产物 meta |
| `scripts/render.py` | 单段/持续画窗口渲染，封装 tela 命令与续跑配置指纹 |
| `scripts/qc_video.py` | 成片质检：亮度/颜色/对比度、接缝、锐度、冻结/闪帧/闪烁、音频及源音频一致性 |
| `scripts/norm_light.py` | 亮度 gamma 归正 |
| `docs/sop.md` | 工作台手册（提示词模板、输入清单、排障） |
| `try/` | 历史实验记录、CLI 手动档、5 个已废弃旧脚本 |

数据/运行目录：`out/film_<tag>_work/`（母版、窗口、`resume.json`、`meta.json`）、`jobs/<tag>/<YYYYMMDD_HHMMSS>_<mode>.log`、`uploads/`、`refs/`、`config/`。`config/`、`jobs/`、`uploads/`、`out/` 均被 gitignore。

## 网页接口

- 页面：GET `/`；默认值 GET `/api/defaults`；参数校验 POST `/api/validate`。
- 时间线规划 POST `/api/timeline/plan`；上传 POST `/api/upload`。
- 模型设置：GET/POST `/api/model-settings`；设置里的本地文件浏览器 GET `/api/browse?dir=...`。
- 生成配置：GET `/api/configs`、GET `/api/config/load`、POST `/api/config/save`。
- 任务：POST `/api/start`、GET `/api/status`、POST `/api/stop`；已有窗口查询 `/api/generate/existing` 与清理 `/api/generate/clean`。
- 生图/改图：`/api/imagegen/start|status|stop|use`。
- 媒体预览：GET `/api/media?p=...`（限制在允许目录内；下载目录取 `~/Downloads`，不写死用户名）。

## 模型路径与精度

- 所有模型字段见 `scripts/model_settings.py`：H3 主模型、H3 文本/参考编码器、H3 视频 VAE、H3 音频 VAE、SelfLift 潜空间放大权重、Ideogram 主模型/文本编码器/VAE，以及 RelayVSR x2/x4 主模型与 Flash VAE。
- 主页面已移除「主模型精度」「语言模型精度」下拉。精度从所选文件路径派生：
  - 主模型文件名含 `int4`/`w4a4` → `int4-w4a4`（Tela `--quant dit=w4a4`）；其余 → `int8`。
  - 文本编码器文件名含 `int4`/`w4a8` → `w4a8`，否则 `int8`。
  - 视频 VAE 文件名含 `fp16` → `fp16`，否则 `int8`。
  - Ideogram 主模型/文本编码器含 `bf16` → `bf16`，否则 `int8`。
- 运行时传给 Tela 的参数包括 `--checkpoint`、`--text-encoder`、`--video-vae`、`--video-vae-decode`（Tela 0.5.23 隐藏参数，编码与解码同一个文件都要显式传，否则报 video VAE decoder not found）、`--audio-vae`。Ideogram 生图/改图还显式传 `--vae`。
- RelayVSR：`mod_scale_crop` 的 `--relayvsr-model` / `--relayvsr-vae` 显式路径拼成 `model:xN:vae=...:detail=...:interval=...`；没有显式路径时仍可回退旧 `relayvsr-xN` 别名（仅命令行兼容）。设置界面传的是显式路径。
- 工作台 `film_server` 启动时按 `model_settings.load_model_paths()` 校验本次所需字段，缺失直接 400 并列出字段名；不会自动扫描目录。
- 兼容旧命令行：`render.py` / `mod_generate.py` / `mod_scale_crop.py` 未显式传路径时读取 `config/model_paths.json`；`--model-quant` / `--language-quant` 仍可接受但精度以所选模型路径为准。旧的 `MAIN_MODEL_FILES`/`CKPT_INT4` 等内置路径常量已删除。
- 续跑指纹由 `render.profile_for(args, models)` 生成：包含 checkpoint（相对模型根路径或绝对路径）、`dit_quant`、`text_quant`、`spark`；若选了非旧版默认命名的文本编码器/VAE，会额外追加对应路径字段。旧 `resume.json` 的默认 INT8 + W4A8 配置可继续匹配。
- `model_settings.load_model_paths()` 在文件缺失时返回全空字段，不会生成默认路径。`model_settings.save_model_paths()` 只接受已知字段并规范化成绝对路径、正斜杠。

## 生成链内部

- 帧数只能是 `17k+5` 网格；`render.grid_frames` / `grid_frames_nearest` 主动算准，避免 tela 自动吸附导致整片重画。
- 参考图：不传首帧时作为 `<Picture 1>` 身份/构图参考（`:match` 按输出像素面积等比缩小，不放大不裁切）；首/尾帧锚点才做居中裁切并缩放到目标画布。每个持续画窗口只传 1 张参考图（窗口起点的图）。
- 时间线：按首/尾帧切持续画窗口；窗口内未勾选首尾帧的打点用 `tela --shots` 的 `chain` 接续（上一段尾帧自动成为下一段首帧），不跑 `--extend`（`:soft` 实测更慢且长链变软）。窗口之间独立。
- 默认每个 shot 内再窗口化：124 帧/窗、overlap 22、`warmup:2:5`、`rope local`。启用 SelfLift 时用无窗口 split 模式，不再开 `--window-*`。
- 窗口完成后的 storyboard / 窗口视频保留在 `out/film_<tag>_work/windows/`，音频切片在 `segments/`，合并成 `master.mp4`。
- 生成命令固定带 `--preview off`、`--lora none`、`--sampler lcm`、4 步、`shift 12/3`、`--vram-budget 12gb`（`mod_generate` 传入）；Spark 由页面勾选（默认 on），4 步窗口保留 `--spark-reblock-reuse off`。
- SelfLift：`--latent-upscaler <权重>:S1+S2:size=WxH`，倍率 1~2，目标尺寸取 32 的倍数；split 模式不能与窗口化、`--denoise <1`、`--remake` 等同用。

## 关键决策（已固化，勿推翻）

- **长片用窗口化**（124 帧/窗、overlap 22、`warmup:2:5`、rope local）。时间线只在同一个首尾帧持续画窗口内用 `--shots` 接续未勾选首尾帧的打点；跨窗口独立，避免逐段累积劣化。（历史实测：无锚点逐段链式 6 段锐度 −44%、亮度 −42%；窗口内接续仍应尽量用首尾帧控制累积。）
- **默认放大仍用 Lanczos；RelayVSR 是默认关闭的可选前置放大**——生成式放大在静止区有 13~30% 逐像素时间波动，且本机实测大输入会空转。要用时在缩放裁剪页显式勾选并选 x2/x4，之后仍按目标分辨率做 Lanczos 缩放 + 居中裁切。
- **帧数只能取 `17k+5`**；脚本自动吸附，填别的数等于整片重画。
- Tela 的 `--video-vae` 不足以指定解码器，必须同时传 `--video-vae-decode`（同一文件）；否则即便模型日志打印了路径，仍会报 `video VAE decoder not found`。
- 模型参数都必须显式路径传入，不能依赖 Tela 自动发现，否则结果会随模型目录里放的文件变化。

## 续跑、日志与排障

- 续跑清单：`out/film_<tag>_work/windows/resume.json`（format 3）。窗口 key 由全局元数据（尺寸、种子、模型指纹、SelfLift、窗口参数、输入媒体 sha256 等）和 shots 计算。只复用 `done == true` 且输出文件存在、key 匹配的窗口；storyboard 必须一致。
- 旧版 INT8/dense 的 `segments/part*.mp4` 与旧格式 `resume.json` 不复用；`_legacy_part_matches` 仅在无旧清单时按 ffprobe 内嵌元数据校验单 shot 分段。
- 每次运行写独立日志 `jobs/<tag>/<YYYYMMDD_HHMMSS>_<mode>.log`，header 记开始时间和完整命令，末尾记 returncode；网页日志区显示最近 200 行。旧版 `jobs/<tag>.log` 保留不动。`/api/status` 返回 `log_file`。tela/RelayVSR 约每 30 秒打印“仍在进行”心跳。
- 默认不打印完整外部命令；设环境变量 `FILM_TRACE_CMD=1` 再启动服务可显示。
- `film_server` 的 `JOB` 为单任务槽（生图与视频流程互斥）。启动任一视频模块前会终止并等待残留生图进程退出。

## 质检与修复内部

- 质检项：亮度/颜色/白平衡/对比度/饱和度漂移；真实接缝（从 `meta.renders` 读取，不再按固定步长猜；同时看亮度跳变与去亮度后的结构内容跳变）；原分辨率抽 17 点锐度曲线（末/首 <0.80 或中段最低/中位 <0.65 判失败，并检查单调下滑）；冻结/重复帧、孤立闪帧、亮度/锐度高频闪烁；音画时长、响度（LUFS/真峰值）、削波样本、静音段；源音频一致性（优先比对 `audio_full.wav`，旧产物缺失回退原始音频；`mod_qc_repair.py --audio-ref` 可显式指定）。
- 自动修复：亮度慢变漂移（>15% 自动 gamma 归正）、接缝亮度台阶/亮度闪烁（逐帧亮度平滑）、锐度下降/闪烁（对偏软帧自适应 unsharp）、音频削波/真峰值（limiter + 增益补偿）；修复后复检，中间视频自动清理，最终只留 `qc_fixed.mp4`。
- 冻结/闪帧、颜色/对比度漂移、接缝内容跳变、缺音轨/时长不一致、全静音/源音频不一致等只报告不造假；上传的任意视频没有生成接缝/源音频信息时相应检查跳过。
- 旧 `meta.json` 无 `renders` 记录时，按默认窗口参数（124/22）与 timeline 分段回退推算接缝。
- RelayVSR 内存预检：Tela 会把整段原生放大结果一次性放进帧缓冲，`帧数 × 原生宽 × 原生高 × 3 字节`。启动前按实际帧数/分辨率计算，超过安全线（x2 约 24 GiB，x4 约 8 GiB）不启动并弹窗；x4 超限而 x2 可行可一键改用 x2。中间文件 `out/film_<tag>_work/relayvsr_x2|x4.mp4`。

## 图像编辑

- 走 Ideogram 4.6 dev（Tela 0.5.23，INT8，12 步 euler，自动随机种子）；生图尺寸可选 1× /1.5×/2× 当前视频分辨率（32 对齐），支持改图 snapback。
- 模型路径来自设置的 `image_checkpoint` / `image_text_encoder` / `image_vae`；启动时显式 `--checkpoint` / `--text-encoder` / `--vae`，并按文件名派生 dit/text 精度。
- 生图/改图与视频流程互斥；结果暂存 `uploads/`，使用后缩放-居中裁切到当前视频分辨率写入 `refs/`（同名自动加序号）。

## 验证惯例

- 仓库没有现成测试套件；改动后至少用 `ast.parse`/`node --check` 检查语法与内嵌 JS，再用 Flask test client 检查关键 API 和页面结构。
- `render.py --dry-run` 可检查最终 tela 命令与 `--quant` 参数；模型路径设置需临时写入 `config/model_paths.json`（用完删除）或显式传 `--h3-model` 等参数。
- 真实冒烟可用最小尺寸/步数调用 Tela（例如 H3 5 帧、Ideogram 256×256、RelayVSR x2 单张图），输出放临时目录并清理。
- 全局约束：git 跟踪的代码/文档中不得出现本机绝对路径（如盘符路径、`Users/xxx`）；模型路径只能在设置文件或显式参数里出现。`config/*.json` 是用户数据（gitignore），不受此约束。启动批处理必须保持 ASCII + CRLF。
