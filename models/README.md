# 内置模型配置

这个目录保存内置模型配置及用于结构验证的轻量证据。

目录结构保持 Hugging Face model id 的形式：

```text
models/<org>/<model>/config.json
```

这里只放轻量文件：

- `config.json`
- `configuration_*.py`
- `modeling_*.py`
- `tokenization_*.py`

这里不放权重文件。`.safetensors`、`.bin`、`.gguf`、`.pt` 和 `.onnx` 已经在 `.gitignore` 里拦住。

## config 来源纪律（config.json = HF 原件，禁止自写）

每个 `config.json` 都是对应 Hugging Face 仓库
`https://huggingface.co/<org>/<id>/resolve/<revision>/config.json` 的**逐字节原件**，
版本以 `catalog.json` 的 `revision` 为准。目录未固定版本的历史条目使用 `main`。
不允许人工改写、删字段或补字段。理由：结构装配（`normalizeConfig` →
`resolveArchitecture` → assembler）与 header 真值校验都以官方 config 的结构性
字段为唯一事实来源，一旦自写就会与 checkpoint 脱钩，掩盖真实结构。

判据：所有内置 config 都带 HF 原生的 `transformers_version` 字段（无此字段视为
可疑自写件）。

**核对方法**（本机 HF 直连可用，`curl -L` 跟随 307 重定向）：逐模型拉 HF 原件
与本地 `config.json` 做键集 + 值的全量 diff，期望 `diff=0 missing=0`。

```bash
match=0; diff=0; missing=0
for m in $(git ls-files models/ | grep '/config.json$' | sed 's#models/##;s#/config.json##'); do
  revision=$(python3 - "$m" <<'PY'
import json
import sys

with open("models/catalog.json") as file:
    entry = next(row for row in json.load(file)["models"] if row["model_id"] == sys.argv[1])
print(entry.get("revision") or "main")
PY
)
  code=$(curl -sSL -m 30 "https://huggingface.co/$m/resolve/$revision/config.json" -o /tmp/hf_cfg.json -w "%{http_code}")
  if [ "$code" != "200" ] || [ ! -s /tmp/hf_cfg.json ]; then echo "MISSING $m ($code)"; missing=$((missing+1)); continue; fi
  res=$(python3 -c "
import json
a=json.load(open('models/$m/config.json')); b=json.load(open('/tmp/hf_cfg.json'))
ka,kb=set(a),set(b); lo=sorted(ka-kb); ro=sorted(kb-ka); vd=[k for k in ka&kb if a[k]!=b[k]]
print('MATCH' if not lo and not ro and not vd else 'DIFF local-only=%s remote-only=%s val-diff=%s'%(lo,ro,vd[:10]))")
  [ "$res" = "MATCH" ] && match=$((match+1)) || { echo "DIFF $m: $res"; diff=$((diff+1)); }
done
echo "TOTAL match=$match diff=$diff missing=$missing"   # 期望 diff=0 missing=0
```

> 历史全量核对覆盖当时的 59 个模型，结果为 `match=59 diff=0 missing=0`。
>
> 例外：`modeling_*.py` / `configuration_*.py` 等自定义源码同样是 HF 原件取证
> （见「变更纪律 3b」`scripts/fetch-evidence.mjs`），只做只读证据，不改写。

`header-truth.json` 是一次性 safetensors **header** 证据（`parameterTotal` / 按 dtype 计数），
由 `@huggingface/hub` 的 `parseSafetensorsMetadata` 生成，不下载权重数据区：

```bash
node scripts/fetch-header-truth.mjs --model=Qwen/Qwen3.5-0.8B
node scripts/fetch-header-truth.mjs              # catalog 全量，跳过 Kimi-K3
```

已有文件默认跳过；加 `--overwrite` 才重拉。量化 checkpoint 的 sidecar
还会保存按张量角色解码的逻辑参数摘要；这比只按 dtype 分桶更准确，因为
GPTQ 的 `qzeros` / `g_idx` / `scales` 与 compressed-tensors 的
`weight_scale` / `weight_shape` 都是辅助存储，不是模型参数。Kimi-K3 使用
`skeleton-truth.json`，因为其原生 MXFP4 checkpoint 的 `U8 weight_packed`
是存储单元而不是逻辑参数。相关文件同时保存：

- `parameterTotal` / `parameterCount`：header 存储单元；
- `logicalParameterTotal` / `logicalParameterCount`：按 tensor role 解码的逻辑
  参数量；MXFP4 的每个 packed U8 含两个 FP4 权重，并排除 `weight_scale`；
  GPTQ / compressed-tensors 同样排除各自辅助张量。

展示层使用逻辑参数量，成本 actual weight bytes 使用存储单元；两者不可混用。

若目录条目设置 `structure_mode: "checkpoint-skeleton"`，页面从固定版本的
`skeleton-truth.json` 展示含参模块路径、权重形状和 dtype。当前全部 75 个内置模型均已具备完整前向组网模板与成本分析能力。

`catalog.json` 是前端静态部署使用的模型索引。新增或删除模型后，在仓库根目录执行：

```bash
node scripts/generate-model-catalog.mjs
```

补充或更新内置模型的轻量配置元数据，在仓库根目录执行：

```bash
node scripts/download-builtin-metadata.mjs
```

下载 catalog 之外的新模型时，可显式传入 model id；完成后再生成 catalog：

```bash
node scripts/download-builtin-metadata.mjs --model=Qwen/Qwen3.8-Flash-Next
node scripts/generate-model-catalog.mjs
```

下载顺序为 Hugging Face mirror，再回退 ModelScope。脚本只下载
`config.json` 和模型所需的自定义 Python 文件，不会下载其它
tokenizer、generation 或 processor metadata，也不会覆盖已有文件；如需更新已有文件，显式增加
`--overwrite`。

## 快速使用

在仓库根目录执行：

```bash
.venv/bin/msv --root ./models list
.venv/bin/msv --root ./models serve --port 8000
```

前端启动后选择 `builtin` 或 `auto`，model id 直接填下面这些值即可。
如果需要验证后端本地模型目录，选择 `local`。

## 当前模型

### Qwen

- `Qwen/Qwen4-35B-A3B`
- `Qwen/Qwen4-35B-A3B-FP8`
- `Qwen/Qwen3.8-2.4T-A95B`
- `Qwen/Qwen3.8-2.4T-A95B-FP8`
- `Qwen/Qwen3.8-27B`
- `Qwen/Qwen3.8-27B-FP8`
- `Qwen/Qwen3.8-Flash-Next`
- `Qwen/Qwen3.8-Flash-Next-FP8`
- `Qwen/Qwen3.5-0.8B`
- `Qwen/Qwen3.5-0.8B-Base`
- `Qwen/Qwen3.5-2B`
- `Qwen/Qwen3.5-2B-Base`
- `Qwen/Qwen3.5-4B`
- `Qwen/Qwen3.5-4B-Base`
- `Qwen/Qwen3.5-9B`
- `Qwen/Qwen3.5-9B-Base`
- `Qwen/Qwen3.5-27B`
- `Qwen/Qwen3.5-27B-FP8`
- `Qwen/Qwen3.5-27B-GPTQ-Int4`
- `Qwen/Qwen3.5-35B-A3B`
- `Qwen/Qwen3.5-35B-A3B-Base`
- `Qwen/Qwen3.5-35B-A3B-FP8`
- `Qwen/Qwen3.5-35B-A3B-GPTQ-Int4`
- `Qwen/Qwen3.5-122B-A10B`
- `Qwen/Qwen3.5-122B-A10B-FP8`
- `Qwen/Qwen3.5-122B-A10B-GPTQ-Int4`
- `Qwen/Qwen3.5-397B-A17B`
- `Qwen/Qwen3.5-397B-A17B-FP8`
- `Qwen/Qwen3.5-397B-A17B-GPTQ-Int4`
- `Qwen/Qwen3.6-27B`
- `Qwen/Qwen3.6-27B-FP8`
- `Qwen/Qwen3.6-35B-A3B`
- `Qwen/Qwen3.6-35B-A3B-FP8`

### DeepSeek

- `deepseek-ai/DeepSeek-V4.1-Flash-1214`
- `deepseek-ai/DeepSeek-V4.1-Flash-1017`
- `deepseek-ai/DeepSeek-V4.1-Flash`
- `deepseek-ai/DeepSeek-V4-Flash-0731`
- `deepseek-ai/DeepSeek-V4-Flash-Vision-Exp`
- `deepseek-ai/DeepSeek-V4-Pro-0813`
- `deepseek-ai/DeepSeek-R1`
- `deepseek-ai/DeepSeek-V3.1`
- `deepseek-ai/DeepSeek-V3.2`
- `deepseek-ai/DeepSeek-V4-Flash`
- `deepseek-ai/DeepSeek-V4-Pro`

### GLM

- `zai-org/GLM-5.4`
- `zai-org/GLM-5.4-BF16`
- `zai-org/GLM-5.4-FP8`
- `zai-org/GLM-5.2-FP8`
- `zai-org/GLM-5.3`
- `zai-org/GLM-5.3-BF16`
- `zai-org/GLM-5.3-Flash`
- `zai-org/GLM-5.3-Flash-BF16`
- `zai-org/GLM-4.7`
- `zai-org/GLM-5`
- `zai-org/GLM-5.1`
- `zai-org/GLM-5.2`

### Kimi

- `moonshotai/Kimi-K3.1-Pro`
- `moonshotai/Kimi-K3`
- `moonshotai/Kimi-K2-Base`
- `moonshotai/Kimi-K2-Instruct`
- `moonshotai/Kimi-K2-Instruct-0905`
- `moonshotai/Kimi-K2-Thinking`
- `moonshotai/Kimi-K2.5`
- `moonshotai/Kimi-K2.6`
- `moonshotai/Kimi-K2.7-Code`

### MiniMax

- `MiniMaxAI/MiniMax-M3.1-Flash`
- `MiniMaxAI/MiniMax-M2.7`
- `MiniMaxAI/MiniMax-M3`
- `MiniMaxAI/MiniMax-M3-MXFP8`

### Ling (inclusionAI)

- `inclusionAI/Ling-3.3-flash`

### Hunyuan (tencent)

- `tencent/Hy4.1-flash`
- `tencent/Hy4.1-flash-INT4`

### ERNIE (baidu)

- `baidu/ERNIE-5.5-Flash-Preview`
- `baidu/ERNIE-5.5-Flash-Preview-BF16`
- `baidu/ERNIE-5.5-Flash-Preview-FP8`
## 内置模型目录

`catalog.json` 的模型条目支持以下元数据。

- `display_name`：Provider 弹窗和快捷入口显示的名称，缺省时使用模型 ID 的最后一段。
- `release_time`：ISO 8601 UTC 格式的公开仓库创建时间，Provider 弹窗默认按时间倒序排列。
- `revision`：固定的上游提交，用于校验配置和检查点证据的版本一致性。
- `structure_mode`：缺省使用组网模板，`checkpoint-skeleton` 使用检查点骨架。

运行 `node scripts/generate-model-catalog.mjs` 重建目录时会保留这些字段。
