# Vision Inference Portal

用自己的单类别 YOLO ONNX 模型跑图片、批量和视频检测。可以只启动推理 API，也可以启动网页查看识别框、对比版本、导入 COCO 标注做离线评测，查看吞吐、P95 和 P99。

仓库只提供框架、部署配置和测试。权重、训练数据、真实日志和设备配置均由使用者自行准备。

## 1. 接入模型

以下命令在仓库根目录执行，使用 Python 3.11 和 Bash。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p artifacts/onnx
cp /path/to/model.onnx artifacts/onnx/demo-fp32.onnx
python -m serving.register demo
```

- 支持固定输入 `[1,3,S,S]` 的 FP32 模型，默认 S 为 640。输入按等比补边、RGB、除以 255 处理。960 模型请在注册及启动前执行 `export VISION_IMAGE_SIZE=960`。
- 单输出为 `[1,5,N]` 或 `[1,N,5]`，包含中心点、宽高和一个类别分数。模型须关闭内置 NMS。默认类别为 `drone`，置信度阈值 0.25，NMS IoU 阈值 0.7。其他输出格式需修改 [解码器](serving/detection_runtime.py) 和 [注册检查](serving/register.py)。
- GPU 合批可另放同版本的 `demo-batch-fp32.onnx`，须支持一次 8 帧。注册程序会实际执行并校验输出形状。多个同尺寸版本放在同一目录，文件名使用不同版本号。重新注册会重建检测注册表，请勿手改或混放自定义画质注册表。

## 2. 选择启动方式

### 只用推理 API

```bash
python -m uvicorn serving.app:app --host 127.0.0.1 --port 8080
```

打开 [Swagger](http://127.0.0.1:8080/docs) 或按 [调用示例](docs/API.md) 发送图片。未注册模型时 `/health` 可用，`/ready` 返回 503。

### 完整网页和推理服务

使用 Linux Docker Engine 和 Compose v2。先停止占用 8080 的单独推理服务。首次启动前在本地生成密码并保存到 `.env`。

```bash
(umask 077 && set -C && printf 'PORTAL_DB_PASSWORD=%s\nPORTAL_BASIC_PASSWORD=%s\nVISION_IMAGE_SIZE=%s\n'   "$(openssl rand -hex 24)" "$(openssl rand -hex 24)" "${VISION_IMAGE_SIZE:-640}" > .env)
docker compose --env-file .env -f portal/compose.yaml up -d --build
```

访问 [管理网站](http://127.0.0.1:18782)，用户名为 `viewer`，密码见本机 `.env` 的 `PORTAL_BASIC_PASSWORD`。上传一张照片开始检测。至少注册两个版本才能并排比较。网页版选择预览模型只影响预览。换新权重请使用新版本号，重新注册后给上述启动命令追加 `--force-recreate`。

默认使用 CPU，端口仅绑定本机。推理接口没有内置登录。若需要远程访问，请配置带认证和 TLS 的反向代理，并设置 `PORTAL_PUBLIC_ORIGIN` 为网页实际来源。数据库持久化，上传媒体及转码缓存使用临时卷，停机后可能丢失。部署前请阅读 [运行说明](docs/OPERATIONS.md)。

## 3. 复测延迟与吞吐

在独立测试环境用同一张 1920×1080 图片比较单帧和 8 帧请求。

```bash
python -m benchmark.latency --model-version demo --image /path/to/1080p.jpg --requests 100 --batch 8
```

结果写入 `artifacts/reports/latency.json`。平均吞吐比为批量 FPS 除以单帧 FPS。P99 折算加速比为 8 × 单帧请求 P99 ÷ 8 帧请求 P99。硬件、模型和分辨率会影响结果。

[接口与请求示例](docs/API.md) · [GPU、视频源、日志、发布与测试](docs/OPERATIONS.md)
