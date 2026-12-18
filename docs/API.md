# API 使用说明

## 推理服务

默认地址为 `http://127.0.0.1:8080`。完整请求格式见运行中的 [OpenAPI](http://127.0.0.1:8080/openapi.json)。下面的 Python 示例只依赖标准库，将当前目录的 sample.jpg 发给 demo 版本。

```python
import base64
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

payload = {
    "requestId": str(uuid4()),
    "source": "eo",
    "receivedAt": datetime.now(timezone.utc).isoformat(),
    "modelVersion": "demo",
    "imageBase64": base64.b64encode(Path("sample.jpg").read_bytes()).decode("ascii"),
}
req = urllib.request.Request("http://127.0.0.1:8080/infer/frame",
    data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=30) as response:
    print(json.load(response)["result"]["boxes"])
```

| 方法和路径 | 用法 |
| --- | --- |
| GET /health、/ready、/metrics | 存活、就绪和 Prometheus 指标 |
| POST /infer/frame | imageBase64 放纯 Base64 字符串。图片长边不超过 1920 像素 |
| POST /infer/batch | 将 imageBase64 替换为 framesBase64 数组，1 至 8 张图片 |
| POST /infer/video | 替换为 videoBase64，适合短视频。画质扩展使用 ?task=quality |
| POST /infer/cancel/{request_id} | 请求取消指定任务 |

请求使用带时区的时间戳和已注册的版本号。每次只提交一种媒体。响应包含 modelVersion、latencyMs、errorCode 和 result。检测框 bboxXyxy 为原图像素坐标。输入错误、缺少模型或超时请同时检查 HTTP 状态和 errorCode。服务默认超时 2 秒，按工作负载配置 TASK4_TIMEOUT_S。

## 网页后端

基地址为 `http://127.0.0.1:18782/api/v1`，使用 HTTP Basic。媒体上传使用原始文件字节。请求示例会提示输入密码。

```bash
curl -u viewer -H 'Content-Type: image/jpeg' --data-binary @sample.jpg   'http://127.0.0.1:18782/api/v1/visual/preview?model_version=demo'
```

| 入口 | 功能 |
| --- | --- |
| GET /status、/visual/models、/models | 网站状态、预览选项与已登记版本 |
| POST /visual/preview、/visual/quality | JPEG 实时推理（最大 2 MiB）与可选 MP4 画质分析 |
| GET /visual/video-detection | 可用视频源和视频功能状态 |
| POST /visual/video-detection/run?model_version=demo | 提交视频或追加 source 参数指定已配置视频源，逐行返回 NDJSON |
| GET /visual/platform、/visual/platform/archive、/visual/platform/targets | 外部平台状态、历史帧和目标索引，需另接数据源 |
| GET /visual/platform/inference-log、/metrics/series、/metrics/history、/events/stream | 请求记录、实时指标、历史趋势与 SSE |
| GET /samples、POST /samples?kind=image&name=sample.jpg | 样本列表与上传，kind 还可取 video |
| POST /comparisons、GET /comparisons/{job_id} | 同一份媒体的双模型对比 |
| GET 或 POST /datasets、/evaluations、/annotations | 数据集、评测任务和人工复核 |
| GET /evaluations/{job_id} | 查询评测任务 |
| GET /benchmarks/compare、/release-bundles、/deployments | 性能对照、组合和操作记录 |
| POST /benchmarks、/release-bundles、/deployments、/deployments/rollback | 仅限启用发布功能后的独立操作账号 |

参数、响应和所有路由的实现见 [portal/api.py](../portal/api.py)。在本地安装开发依赖后可以运行以下命令生成网页接口定义，无需连接数据库。

```bash
python -c 'import json, pathlib, secrets; from portal.api import create_app; from portal.config import Settings; print(json.dumps(create_app(Settings("postgresql://localhost/unused",pathlib.Path("."),"viewer",secrets.token_hex())).openapi()))' > portal-openapi.json
```
