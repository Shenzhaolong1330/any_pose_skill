# atomic_skills/object_locator 运行说明

## 使用哪个环境

项目目录：

```bash
cd /home/deepcybo/agentic_skills/atomic_skills/object_locator
```

使用这里已经建好的 Python 虚拟环境：

```bash
source /home/deepcybo/agentic_skills/atomic_skills/object_locator/.venv/bin/activate
```

当前已验证：

```text
Python: /home/deepcybo/agentic_skills/atomic_skills/object_locator/.venv/bin/python
torch: 2.12.1+cu130
CUDA: 可用
GPU: NVIDIA GeForce RTX 5080
```

`grounded_sam` 模式需要的 Hugging Face 下载绕过项已经写在 `.env`：

```bash
HF_HUB_DISABLE_XET=1
```

## 先检查

运行单测：

```bash
cd /home/deepcybo/agentic_skills/atomic_skills/object_locator
source .venv/bin/activate
python -m pytest -q
```

列出 RealSense：

```bash
object-locator --list-devices
```

当前机器上测试到的可用相机序列号：

```text
337322072568
347622074336
348522072761
```

注意：`config.yaml` 里当前默认 `serial_number: 344322074412` 不在已连接设备里；默认 `1280x720@30` 也不适合这台 D435i。运行时建议显式覆盖序列号和分辨率。

## 运行默认 Grounded-SAM 检测

这是已经跑通过的命令：

```bash
cd /home/deepcybo/agentic_skills/atomic_skills/object_locator
source .venv/bin/activate

object-locator \
  --config config.yaml \
  --serial-number 337322072568 \
  --width 640 \
  --height 480 \
  --fps 30 \
  --json
```

输出会写到 `config.yaml` 配置的 `runs/` 目录。最近一次 smoke test 已生成：

```text
runs/grounded_sam_smoke_result.json
runs/grounded_sam_smoke_panel.jpg
runs/grounded_sam_smoke_rgb.jpg
runs/grounded_sam_smoke_depth.jpg
```

## 快速采帧/颜色检测测试

如果只是验证相机、RGB/depth 采帧和输出链路，不想跑大模型：

```bash
cd /home/deepcybo/agentic_skills/atomic_skills/object_locator
source .venv/bin/activate

object-locator \
  --config config.yaml \
  --serial-number 337322072568 \
  --detector color \
  --target "red cube" \
  --color red \
  --width 640 \
  --height 480 \
  --fps 30 \
  --warmup-frames 5 \
  --frame-timeout-ms 5000 \
  --capture-retries 1 \
  --output runs/smoke_panel.jpg \
  --output-rgb runs/smoke_rgb.jpg \
  --output-depth runs/smoke_depth.jpg \
  --result-json runs/smoke_result.json \
  --history-dir "" \
  --json
```

如果画面里没有足够大的红色物体，结果会是 `found: false`，但这仍然说明相机采帧和程序链路是通的。

## OpenRouter/VLM 模式

只有使用 `--detector vlm` 或 `detector.mode: auto` 且需要回退 VLM 时，才需要配置 OpenRouter key。

编辑：

```bash
/home/deepcybo/agentic_skills/atomic_skills/object_locator/.env
```

把占位符换成真实 key：

```bash
OPENROUTER_API_KEY=sk-or-...
```

然后运行示例：

```bash
cd /home/deepcybo/agentic_skills/atomic_skills/object_locator
source .venv/bin/activate

object-locator \
  --config config.yaml \
  --serial-number 337322072568 \
  --detector vlm \
  --target "red cup" \
  --width 640 \
  --height 480 \
  --fps 30 \
  --json
```
