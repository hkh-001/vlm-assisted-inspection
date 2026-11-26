---
title: Qwen多模态接口测试教程
date: 2026-10-10
tags:
  - Qwen
  - 多模态大模型
  - API测试
  - 异常识别
status: draft
---

# Qwen多模态接口测试教程

## 1 测试目的

本教程用于在正式拿到数据集之前，验证移动提供的Qwen视觉语言模型接口是否可以支持任务一的研究工作。

本次测试主要确认：

- API地址是否可以正常访问；
- 鉴权方式是否正确；
- 实际可用的模型ID是什么；
- 是否支持文本推理；
- 是否支持本地图片输入；
- 是否能够稳定输出结构化JSON；
- 同一图片重复推理的结果是否稳定；
- 单次推理耗时是否可以接受。

> [!warning] 密钥安全
> 群聊中已经出现过访问密钥，应将其视为已经泄露。正式测试前建议联系移动重新生成密钥。不要把真实密钥写入本教程、Python代码、截图、实验报告或Git仓库。

## 2 测试环境

本教程默认使用：

- macOS或Linux；
- zsh或bash终端；
- Python 3.9及以上版本；
- `curl`；
- 可选工具：`jq`；
- Python包：`openai`。

检查基本环境：

```bash
python3 --version
curl --version
```

本项目已经创建隔离环境`.venv-qwen`并安装所需依赖。每次新开终端后，先进入项目目录并激活环境：

```bash
cd "/Users/hkh/Desktop/project/灵媒实验室/projdct1"
source .venv-qwen/bin/activate
```

激活成功后，终端提示符通常会出现`(.venv-qwen)`。可运行以下命令验证：

```bash
python -c 'import openai, certifi; print("OpenAI SDK:", openai.__version__); print("环境正常")'
```

退出虚拟环境时执行：

```bash
deactivate
```

如果在另一台电脑上尚未创建环境，可以执行：

```bash
python3 -m venv .venv-qwen
source .venv-qwen/bin/activate
python -m pip install --upgrade pip
python -m pip install openai certifi
```

如果需要安装`jq`，macOS可以使用：

```bash
brew install jq
```

`jq`只用于美化JSON输出，不安装也可以完成测试。

## 3 安全配置接口地址和密钥

### 3.1 设置接口地址

将下面的占位内容替换为老师提供的API根地址。地址通常应以`/v1`结尾，不要在后面额外添加`/chat/completions`。

```bash
export CM_API_BASE="https://服务器地址:端口/网关路径/v1"
```

检查设置结果：

```bash
echo "$CM_API_BASE"
```

### 3.2 安全输入密钥

```bash
read -s CM_API_KEY
export CM_API_KEY
```

执行后粘贴新密钥并按回车。终端不会显示输入内容，这是正常现象。

检查变量是否存在，但不要打印完整密钥：

```bash
if [ -n "$CM_API_KEY" ]; then
  echo "API密钥已设置"
else
  echo "API密钥未设置"
fi
```

> [!danger] 不要执行
> 不要使用`echo "$CM_API_KEY"`打印密钥，也不要把密钥直接写成`api_key="真实密钥"`。

## 4 第一步 查询模型列表

先确认网关是否兼容常见的OpenAI API格式，并获得准确的模型ID。

```bash
curl -sS "$CM_API_BASE/models" \
  -H "Authorization: Bearer $CM_API_KEY" | jq
```

如果没有安装`jq`：

```bash
curl -sS "$CM_API_BASE/models" \
  -H "Authorization: Bearer $CM_API_KEY"
```

正常情况下可能返回：

```json
{
  "object": "list",
  "data": [
    {
      "id": "实际模型ID",
      "object": "model"
    }
  ]
}
```

复制视觉模型对应的准确`id`。不要根据群聊中的产品名称自行猜测模型ID。

将模型ID设置为环境变量：

```bash
export CM_MODEL_ID="从模型列表中复制的准确模型ID"
```

### 模型列表测试记录

- 测试时间：
- HTTP请求是否成功：
- 返回的视觉模型ID：
- 是否看到其他语言模型：
- 错误信息：

## 5 第二步 进行文本测试

先测试最简单的文本请求，以排除图片格式带来的问题。

```bash
curl -sS "$CM_API_BASE/chat/completions" \
  -H "Authorization: Bearer $CM_API_KEY" \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"$CM_MODEL_ID\",
    \"messages\": [
      {
        \"role\": \"user\",
        \"content\": \"请只回复：接口测试成功\"
      }
    ],
    \"temperature\": 0
  }" | jq
```

预期在响应中看到类似内容：

```json
{
  "choices": [
    {
      "message": {
        "role": "assistant",
        "content": "接口测试成功"
      }
    }
  ]
}
```

### 文本测试验收条件

- HTTP请求成功；
- 返回内容中包含`choices`；
- 模型正确返回文本；
- 没有鉴权、模型不存在或网关错误。

## 6 第三步 准备测试图片

测试初期不要直接上传敏感的机房、轨道或人员图片。建议先使用一张公开、普通、不涉密的JPEG或PNG图片。

将图片复制到当前测试目录，并命名为：

```text
test.jpg
```

检查文件是否存在：

```bash
ls -lh test.jpg
```

建议第一张测试图片满足：

- 文件大小小于5 MB；
- 分辨率不宜过高；
- 画面内容清晰；
- 包含容易识别的常见物体；
- 不包含人脸、工牌、设备编号或内部信息。

## 7 第四步 编写图片测试程序

在测试目录中创建文件`test_qwen_vision.py`，填入以下代码：

```python
import base64
import json
import mimetypes
import os
import time
from pathlib import Path

from openai import OpenAI


API_BASE = os.environ["CM_API_BASE"]
API_KEY = os.environ["CM_API_KEY"]
MODEL_ID = os.environ["CM_MODEL_ID"]
IMAGE_PATH = Path("test.jpg")


def image_to_data_url(image_path: Path) -> str:
    if not image_path.exists():
        raise FileNotFoundError(f"找不到图片：{image_path.resolve()}")

    mime_type = mimetypes.guess_type(image_path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"


client = OpenAI(
    base_url=API_BASE,
    api_key=API_KEY,
    timeout=120.0,
)

prompt = """
你是一个视觉检查助手。请分析图片，并严格输出JSON，不要输出Markdown代码块。

输出格式：
{
  "objects": ["图片中可确认的主要物体"],
  "is_anomaly": false,
  "anomaly_types": [],
  "description": "对图片内容的客观描述",
  "uncertain": false
}

要求：
1. 无法确认的信息不要猜测；
2. 如果无法判断是否异常，将uncertain设为true；
3. 当前只是接口测试，不使用专业场景标准；
4. 必须返回合法JSON。
""".strip()

start_time = time.perf_counter()

response = client.chat.completions.create(
    model=MODEL_ID,
    temperature=0,
    messages=[
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": prompt,
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": image_to_data_url(IMAGE_PATH),
                    },
                },
            ],
        }
    ],
)

elapsed = time.perf_counter() - start_time
content = response.choices[0].message.content

print(f"推理耗时：{elapsed:.2f}秒")
print("模型原始输出：")
print(content)

try:
    parsed = json.loads(content)
    print("JSON解析：成功")
    print(json.dumps(parsed, ensure_ascii=False, indent=2))
except json.JSONDecodeError as error:
    print("JSON解析：失败")
    print(f"错误：{error}")
```

## 8 第五步 运行图片测试

确保以下四项已经准备好：

- `CM_API_BASE`；
- `CM_API_KEY`；
- `CM_MODEL_ID`；
- 当前目录中的`test.jpg`。

确保已经激活`.venv-qwen`，然后执行：

```bash
python test_qwen_vision.py
```

理想输出示例：

```text
推理耗时：3.42秒
模型原始输出：
{"objects":["桌子","杯子"],"is_anomaly":false,"anomaly_types":[],"description":"桌面上放置了一个杯子","uncertain":false}
JSON解析：成功
```

### 图片测试验收条件

- 模型能够接收本地图片；
- 返回内容与图片基本相符；
- 不出现明显无依据描述；
- JSON可以被程序解析；
- 单次推理在超时时间内完成；
- 返回结果中没有服务端错误。

## 9 第六步 测试异常识别格式

基础图片测试通过后，可以使用一张不涉密的公开缺陷图片，把程序中的`prompt`替换为：

```python
prompt = """
你是异常检测助手。请检查图片中的物体是否存在可见异常。

允许输出的异常类别：
- crack：裂纹
- dent：凹陷
- missing_part：部件缺失
- surface_damage：表面破损
- foreign_object：异物
- normal：未发现异常
- unknown：无法判断

严格输出以下JSON，不要输出其他文字：
{
  "is_anomaly": true,
  "anomaly_types": ["从允许类别中选择"],
  "description": "异常的客观证据",
  "location": "异常在图片中的大致位置",
  "uncertain": false
}

无法从图像中确认时，使用unknown，不要猜测。
""".strip()
```

当前类别只是接口测试示例。拿到正式数据后，必须根据老师和移动确认的异常类别重新编写。

## 10 第七步 测试重复稳定性

同一张图片、同一提示词连续运行5次：

```bash
for i in 1 2 3 4 5; do
  echo "第 $i 次测试"
  python test_qwen_vision.py
done
```

记录结果：

| 次数 | 是否异常 | 异常类别 | JSON解析 | 推理耗时 | 主要描述是否一致 |
|---:|---|---|---|---:|---|
| 1 |  |  |  |  |  |
| 2 |  |  |  |  |  |
| 3 |  |  |  |  |  |
| 4 |  |  |  |  |  |
| 5 |  |  |  |  |  |

如果设置`temperature=0`后仍然频繁出现类别变化，需要向接口提供方确认：

- 后台模型版本是否固定；
- 是否路由到了不同模型；
- 是否支持随机种子；
- 网关是否修改了推理参数；
- 模型服务是否会自动升级。

## 11 第八步 测量接口耗时

文本接口可以使用`curl`输出详细耗时：

```bash
curl -sS -o response.json \
  -w "HTTP状态码: %{http_code}\n连接耗时: %{time_connect}s\n首字节耗时: %{time_starttransfer}s\n总耗时: %{time_total}s\n" \
  "$CM_API_BASE/chat/completions" \
  -H "Authorization: Bearer $CM_API_KEY" \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"$CM_MODEL_ID\",
    \"messages\": [
      {
        \"role\": \"user\",
        \"content\": \"请只回复测试成功\"
      }
    ],
    \"temperature\": 0
  }"
```

查看响应：

```bash
jq . response.json
```

## 12 常见错误排查

### 401 Unauthorized

可能原因：

- 密钥错误或已失效；
- 密钥前后包含空格；
- 鉴权格式不是`Bearer`；
- 已泄露的旧密钥被停用。

建议：申请新密钥，并向移动确认鉴权方式。

### 403 Forbidden

可能原因：

- 当前密钥没有访问视觉模型的权限；
- 服务限制了访问IP；
- 账号只开放了语言模型。

### 404 Not Found

可能原因：

- API根地址填写错误；
- 地址中重复添加了`/v1`；
- 网关不支持`/models`或`/chat/completions`；
- 实际接口不是OpenAI兼容格式。

### 400 Bad Request

可能原因：

- 模型ID错误；
- 图片输入字段不兼容；
- 图片过大；
- 网关不支持Base64 Data URL；
-请求JSON格式错误。

### 429 Too Many Requests

说明存在频率、并发或配额限制。需要询问：

- 每分钟请求数；
- 最大并发数；
- 单次图片数量；
- 是否真的不限制调用量。

### 502或503

通常表示网关或模型后端暂时不可用。记录发生时间、请求模型和错误信息后联系移动。

### SSL证书错误

不要在正式代码中直接关闭证书验证，也不要长期使用`curl -k`。应让接口提供方确认：

- 正式证书是否配置正确；
- 是否需要连接校园网或VPN；
- 是否需要安装内部CA证书；
- 是否提供正式域名而不是IP地址。

### 返回内容不是合法JSON

处理方式：

- 在提示词中明确“只输出JSON”；
- 提供完整JSON模板；
- 将`temperature`设置为0；
- 检查网关是否支持JSON Schema或结构化输出；
- 程序中保留解析失败和重试机制。

## 13 完整测试记录模板

### 基本信息

- 测试日期：
- 测试人员：
- API地址版本：
- 模型ID：
- Python版本：
- OpenAI SDK版本：
- 网络环境：

### 图片信息

- 图片文件名：
- 图片来源：
- 图片格式：
- 图片分辨率：
- 文件大小：
- 是否涉及敏感信息：否

### 推理配置

- Prompt版本：
- Temperature：0
- 超时时间：120秒
- 重复次数：5

### 测试结果

| 测试项 | 结果 | 备注 |
|---|---|---|
| `/models`可访问 |  |  |
| 文本推理成功 |  |  |
| 图片输入成功 |  |  |
| JSON输出成功 |  |  |
| 连续5次结果稳定 |  |  |
| 平均推理时间 |  |  |
| 是否出现超时 |  |  |
| 是否出现模型幻觉 |  |  |

### 初步结论

- 接口是否可用于后续实验：
- 主要问题：
- 需要移动协助解决的问题：
- 下一步计划：

## 14 测试通过标准

本次接口测试可以判定为通过，需要满足：

- [ ] 已更换群聊中暴露的旧密钥；
- [ ] 可以获得准确模型ID；
- [ ] 文本推理请求成功；
- [ ] 本地图片上传成功；
- [ ] 模型能够正确描述基础图片；
- [ ] 可以输出机器可解析的JSON；
- [ ] 同一图片重复测试结果基本一致；
- [ ] 已记录平均推理时间；
- [ ] 已确认现场数据是否允许上传公有云；
- [ ] 已获取API文档或图片请求示例。

## 15 测试后需要向移动确认的问题

如果基础接口打通，进一步询问：

1. 视觉模型的准确模型ID和版本是否固定？
2. 是否兼容OpenAI Chat Completions API？
3. 是否支持视频，还是需要自行抽帧？
4. 最大图片大小、分辨率和单次图片数量是多少？
5. 每分钟请求数和最大并发数是多少？
6. 是否支持固定JSON格式或JSON Schema？
7. 上传数据是否存储、记录或用于其他用途？
8. 是否允许上传轨道和机房现场数据？
9. 是否有模型微调或小模型训练资源？
10. 是否提供服务日志、失败重试和可用性保障？

## 16 下一步

接口测试通过后，等正式数据到位再开展：

```text
数据盘点
→ 异常类别定义
→ 人工真值检查
→ Qwen基础提示词测试
→ 提示词优化
→ 与YOLO比较
→ 统计Recall、Precision和F1
→ 评估伪标签质量和人工标注成本
```

在正式测试集上，人工标签只能用于结果核对，不能作为提示内容提供给Qwen，否则会产生答案泄漏。
