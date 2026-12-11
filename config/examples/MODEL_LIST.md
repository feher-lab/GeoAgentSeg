# 模型配置清单（论文对比用）

更新：2026-11-13。每个模型一个 JSON（同文件夹）。key 放在项目的 `keys\` 文件夹，每家公司一个文本文件，只由代码读取。
数据：NasalSeg 130 例，固定种子 20261110；结果在 `benchmarks\full_all_models`，配对比较见 `compare_all_methods.cmd`。

## 已完成（全量 130 例）

| 文件 | 厂商 | 模型 ID | 思考 | key 文件 | Dice 均值 | 每例耗时 | 备注 |
|---|---|---|---|---|---|---|---|
| openai-gpt-6-luna | OpenAI | gpt-6-luna | 默认 | openai.txt | 0.944 | 115 s | GPT-6 最小档 |
| openai-gpt-6.1-sol | OpenAI | gpt-6.1-sol | 默认 | openai.txt | 0.944 | 121 s | 中档；调用和输出 token 最少 |
| openai-gpt-6.1-terra | OpenAI | gpt-6.1-terra | 默认 | openai.txt | 0.944 | 114 s | P068 因服务端 HTTP 520 未完成，待补跑 |
| deepseek-flash-thinking | DeepSeek | deepseek-flash | 开 | deepseek.txt | 0.937 | 474 s | 选错 2 侧（P103） |
| deepseek-flash | DeepSeek | deepseek-flash | 关 | deepseek.txt | 0.913 | 28 s | 选错 8 侧；P037 待补跑 |

## Qwen 全量结果（2026-11-14，130 例；Dice 均值把失败病例记为 0）

| 文件 | Dice 均值 | 中位数 | 失败病例 | 每例耗时 | 输入 / 输出 token |
|---|---|---|---|---|---|
| qwen-qwen3.7-plus-nothink | 0.939 | 0.953 | 0 | 54 s | 4.66M / 0.25M |
| qwen-qwen3.7-plus | 0.936 | 0.952 | 0 | 680 s | 5.82M / 5.31M |
| qwen-qwen3.5-35b-a3b | 0.932 | 0.953 | 0 | 310 s | 4.72M / 6.99M |
| qwen-qwen3.7-flash | 0.922 | 0.953 | 2 | 414 s | 6.21M / 6.39M |
| qwen-qwen3-vl-plus | 0.800 | 0.949 | 18 | 112 s | 10.20M / 0.63M |

失败原因：多为后期补充精修或复核的回答格式不可用（ValueError），整例失败；按冻结规则未改代码。Gemini 两个模型因 Google 侧 HTTP 429（配额）和 HTTP 503 / 超时几乎全部失败，待账户配额确认后按"基础设施错误统一重跑"的同一规则补跑。

## Claude 全量结果（2026-11-14，130 例；失败病例记为 0）

| 文件 | Dice 均值 | 中位数 | 失败病例 | 每例耗时 | 输入 / 输出 token |
|---|---|---|---|---|---|
| anthropic-claude-sonnet-5-5 | 0.930 | 0.953 | 2（P063、P087） | 56 s | 9.16M / 0.61M |
| anthropic-claude-haiku-5-5 | 0.924 | 0.952 | 2（P031、P061） | 63 s | 11.14M / 1.08M |

失败原因均为 "API returned no usable text response"（模型未返回可用文本）。不计失败病例时 Sonnet 0.948、Haiku 0.945。

## 待测（`run_new_models.cmd`：全量，先 Qwen 再 Claude/Gemini）

| 文件 | 厂商 | 模型 ID | 思考 | key 文件 | 价格 $/百万 token（输入/输出） | 论文中的作用 |
|---|---|---|---|---|---|---|
| anthropic-claude-sonnet-5-5 | Anthropic | claude-sonnet-5-5 | 默认 | anthropic.txt | — | 换厂商：中档 |
| anthropic-claude-haiku-5-5 | Anthropic | claude-haiku-5-5 | 默认 | anthropic.txt | — | 换厂商：小档 |
| google-gemini-3.8-flash | Google | gemini-3.8-flash | 默认 | google.txt | — | 换厂商：中档 |
| google-gemini-3.5-flash-lite | Google | gemini-3.5-flash-lite | 默认 | google.txt | — | 换厂商：小档 |
| qwen-qwen3.7-plus | 阿里 | qwen3.7-plus | 开 | qwen.txt | 0.4 / 1.6 | Qwen 主力 |
| qwen-qwen3.7-plus-nothink | 阿里 | qwen3.7-plus | 关 | qwen.txt | 0.4 / 1.6 | 思考开/关对照 |
| qwen-qwen3.7-flash | 阿里 | qwen3.7-flash | 开 | qwen.txt | 0.03 / 0.13 | 最便宜的下限 |
| qwen-qwen3-vl-plus | 阿里 | qwen3-vl-plus | 关（默认） | qwen.txt | 0.2 / 1.6 | 专用视觉模型 |
| qwen-qwen3.5-35b-a3b | 阿里（开源权重） | qwen3.5-35b-a3b | 开 | qwen.txt | 0.25 / 2 | 开源权重代表（单卡可本地部署） |

Qwen 用国际站 `https://dashscope-intl.aliyuncs.com/compatible-mode/v1`（国内账号改为 `https://dashscope.aliyuncs.com/compatible-mode/v1`）。思考模式下 Qwen 不支持强制 JSON，所以 Qwen 的 `json_mode` 都是 false，JSON 从回答文本中解析。Qwen 价格取自阿里云国际站价格页（2026-11-13）；Claude、Gemini 价格以各自控制台为准。

Qwen 只测 5 个便宜且有代表性的（5 个同时跑，估计全量共约 $30）：最便宜（3.7-Flash）、专用视觉（3-VL-Plus）、主力商用思考开/关对照（3.7-Plus）、开源权重（3.5-35B-A3B）。
内容安全审核（`data_inspection_failed`）拒绝某一步时只跳过这一步，不再停掉整个模型；报告中记录被拒次数。

## 不测（成本），JSON 留在 `models\templates\frontier\`

| 模型 | 原因 |
|---|---|
| gpt-6-astra（OpenAI 旗舰） | 太贵；GPT 小档与中档已经结果相同 |
| claude-opus-5-5 | 太贵 |
| gemini-4-argon（Google 最新前沿） | 太贵 |
| Qwen 3.8-Max、3.5-Plus、3.5-397B / 122B / 27B | 2026-11-13 试跑后去掉：3.8-Max 每例约 $0.49、26 分钟；其余与保留的 5 个重复。删除用 `remove_unused_models.cmd` |

## 非在线基线

| 脚本 | 内容 | 结果文件夹 |
|---|---|---|
| `run_local_vlm.cmd` | 本地 Ollama 视觉模型（Qwen3-VL 8B/32B、Gemma 4 12B/31B、MedGemma 4B/27B，按显存挑选；必须有 vision 能力） | `benchmarks\pilot_local_vlm` / `full_local_vlm` |
| `run_nnunet.cmd` | nnU-Net v2，3d_fullres，5 折交叉验证（1000 或 250 轮） | `benchmarks\nnunet_cv` |
