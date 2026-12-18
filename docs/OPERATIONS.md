# 运行与验证

## 独立 GPU 推理

使用装有 NVIDIA 驱动和 NVIDIA Container Toolkit 的 Linux 主机。先按 [README](../README.md) 注册模型。在空闲的测试 GPU 上启动独立容器，按实际 GPU 编号修改 device。避免和本地 CPU 实例使用相同端口。

```bash
docker build -f docker/Dockerfile.gpu -t vision-inference:gpu .
docker run --rm --gpus device=0 -p 127.0.0.1:8080:8080 \
  -e VISION_IMAGE_SIZE="${VISION_IMAGE_SIZE:-640}" \
  -v "$PWD/artifacts:/app/artifacts:ro" vision-inference:gpu
```

镜像使用 ONNX Runtime CUDAExecutionProvider，禁用 TF32。每个会话的 arena 设为 3 GiB、按需扩展。驱动、工作空间和多版本会话还会占用显存。8 帧专用 FP32 会话需要同名批量制品。普通 CPU 路径支持批量请求，具体加速幅度需实测。

## 监控、媒体和评测

- Compose 的 inference 记录有限的请求元数据。collector 和 preview-collector 按日期读取 events 卷，分别写入 production 和 preview。预览请求使用 portal-preview- 前缀。单个流每天的文件达到 128 MiB 会丢弃后续事件，观察 inference_request_events_dropped 指标，定期归档或清理已入库的旧文件。
- 单独启动时可设置 `TASK4_REQUEST_EVENTS=1` 和可写的 `VISION_EVENT_DIRECTORY`。上传的原图不会随请求日志自动保存。外部平台的索引、媒体和日志适配见 [visual_source.py](../portal/visual_source.py) 与 [日志读取器](../portal/optical_log_reader.py)，请在本机按实际格式接入只读数据源。
- 网页支持本地视频逐帧检测。直播源在 .env 中设置，如 `PORTAL_VIDEO_SOURCES='{"cam1":{"label":"Camera 1","url":"rtsp://camera.example/live"}}'`，也可使用 HLS 地址。只配置可信源，保存后重建 visual 容器。
- 并排视频对比会归一化为 H.264、25 FPS、YUV420p、固定关键帧间隔、faststart，按每 5 帧检测一次、最多 150 个推理帧。对比 Worker 使用 CPU。用 COCO 标注与样本关联后才有真值精度指标。参见 [导入约束](../portal/coco.py)。
- 可选画质扩展由 `PORTAL_QUALITY_URL` 指向支持 active 路由的画质接口。源码位于 [quality](../quality) 和 [运行适配层](../serving/paired_quality.py)。自定义画质模型须同时适配评分、异常分类、特征顺序和制品校验，仅加载来源可信的 joblib。额外依赖见 requirements-quality.txt。
- PostgreSQL 使用持久卷。默认工作盘为 512 MiB tmpfs，适合短期对比。需要保存上传数据时，把 transient-work 改为 UID 10001 可写的持久卷并备份。另请核对 [存储上限](../portal/storage.py)。

## 可选的受控发布

默认网页不具备生产发布权限。以下组件适用于有专用 GPU、Linux Docker 主机和独立运维账号的部署。请先在隔离环境验证。

1. 注册单帧和 8 帧制品，运行 `python artifacts/fixtures/_write_ten_second_1080p.py`。在 artifacts/fixtures/smoke 放 4 张自备 JPEG，每张不超过 2 MiB。执行 `python -m portal.release_files stage /path/to/release`，再用同一命令把 stage 改为 verify 核验。
2. 复制 [主机配置模板](../portal/host-agent.example.json) 到仓库外，填写真实路径、GPU UUID、镜像 ID、CPU 分配和环境指纹，用 PORTAL_AGENT_CONFIG 指向文件。为主机代理配置 PORTAL_DATA_DIR、PORTAL_DATABASE_URL、TASK4_GATEWAY_TOKEN。将 Docker 管理权限留在主机侧。
3. 叠加 [发布配置](../portal/compose.m2.yaml)，填写其中要求的独立发布账号、网关数据库 URL、上游端点和内部令牌。使用 `python -m portal.host_agent check` 检查环境。生产客户端需要接入网关，直接请求基础服务的 8080 端口会绕过路由切换。
4. 独占 GPU 测试窗口内执行 `python -m portal.gpu_benchmark demo --approved-window`。检测发布校验规范化报告 SHA-256、制品哈希与环境指纹。画质和异常模型按同一配置组合发布。
5. 通过网页登记组合，在维护窗口运行 `python -m portal.host_agent bootstrap <组合UUID> --approved-window` 初始化检测路由。用 `python -m portal.host_agent run` 消费后续发布任务。热切时暂停后台 Worker 并借用 CPU，预热成功后更新路由，排空旧请求后释放旧实例。冷回滚依赖本地旧制品，可能出现短时 503。详见 [状态机](../portal/deployment.py)。

## 开发验证

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q -rs
npm --prefix portal/web ci
npm --prefix portal/web run build
docker compose --env-file .env -f portal/compose.yaml config -q
```

建议安装 FFmpeg、ffprobe 并使用 Node.js 24。数据库测试仅读取 PORTAL_TEST_DATABASE_URL，使用独立测试库，测试会创建和删除临时 schema。历史回放测试依赖未分发的原始验收材料。

生成 1080p 夹具后，在隔离测试实例上执行如下命令可验证多帧延迟和稳定性。现有服务需显式加 `--existing-server --port 8080`。务必在空闲测试环境运行。

```bash
python -m benchmark.latency --model-version demo --fixture-frames 40 --requests 100 --batch 8
python -m benchmark.soak --model-version demo --duration-s 300 --interval-s 10
```
