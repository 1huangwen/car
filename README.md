# 车载多 Agent 出行服务平台

项目由 FastAPI、React、MCP/Orchestrator、PostgreSQL/pgvector 和 MinIO 组成。车辆、订单、GPS、摄像头摘要与地图能力均为隔离 Mock，但每次场景测试都会真实经过 Agent 注册表、工具注册表、安全策略、Orchestrator、评分和报告链路，不连接真实车辆或真实客服。

## Docker 一键启动

先启动 Docker Desktop，然后在项目根目录运行：

```powershell
docker compose -p car3 -f deploy/docker-compose.yml up -d --build
docker compose -p car3 -f deploy/docker-compose.yml ps
```

打开：

- 前端：http://localhost:3001
- 后端健康检查：http://localhost:8000/health/ready
- MinIO 控制台：http://localhost:9001

容器已配置 `restart: unless-stopped`，Docker Desktop 再次启动后会自动恢复。停止服务时运行：

```powershell
docker compose -p car3 -f deploy/docker-compose.yml down
```

不要随意增加 `-v`；该参数会删除 PostgreSQL 和 MinIO 数据卷。

## 完整验收

```powershell
python -m pytest -q backend integration
cd frontend
npm.cmd run build
cd ..
python scripts/integration_smoke.py
```

执行 13 个比赛场景：

```powershell
python scripts/scenario_suite.py --base http://localhost:8000 --all
```

每个场景再执行两条中文改写，共 39 条话术：

```powershell
python scripts/scenario_suite.py --base http://localhost:8000 --all --rewrites
```

验证重复运行不受前一次影响：

```powershell
python scripts/scenario_suite.py --base http://localhost:8000 --all --repetitions 2
```

每次运行都会生成新的 `run_id/session_id/trip_id/order_id`，写入独立场景上下文指纹，执行预检、真实 Preview/Confirm、Agent 工具 DAG、安全复核、评分与 cleanup。重复测试会忽略 UUID、时间戳和耗时噪声，比较推断场景、工具顺序、安全决策和最终状态语义；旧 session 在清理后必须返回 409。

报告位于：

```text
reports/scenarios/<scenario>-<timestamp>.json
reports/scenarios/<scenario>-<timestamp>.md
reports/scenarios/strict-suite-<timestamp>.json
```

## 场景测试接口

测试接口仅在 development/test/docker 环境启用：

```text
POST /api/v1/test/scenarios/runs
GET  /api/v1/test/scenarios/runs/{run_id}
POST /api/v1/test/scenarios/runs/{run_id}/preflight
POST /api/v1/test/scenarios/runs/{run_id}/cleanup
```

对话采用两阶段执行：

```text
POST /api/v2/sessions/{session_id}/turns/preview
POST /api/v2/sessions/{session_id}/previews/{preview_id}/confirm
DELETE /api/v2/sessions/{session_id}/previews/{preview_id}
```

Preview 只执行安全读取工具；写入和外部 Mock 工具必须确认。工具执行前会再次经过 Safety Veto，幂等键可防止重复执行。旧 v1 接口保留兼容，但不能绕过确认执行场景副作用。

## 中文与语音

- 前端、候选回复、服务计划、安全原因和错误提示默认使用简体中文。
- 内部 API 枚举和工具 ID 保留英文，界面会映射为中文名称。
- 浏览器语音识别默认 `zh-CN`。
- 本地 Whisper 接口为 `POST /v1/audio/transcriptions`，默认语言为 `zh-CN`，内部会转换为 Whisper 的 `zh` 参数。

## 千问配置

复制环境变量模板并只在本机 `.env` 中填写密钥：

```powershell
Copy-Item .env.example .env
notepad .env
```

不要把 API Key 写入源码、测试报告、截图或 Git。未配置模型、超时、限流或模型返回异常时，系统只保留已完成的真实只读结果并对全部副作用操作 fail-closed；不会用本地业务风险规则冒充模型安全结论，车辆动作仍只作用于隔离 Mock。

线上体验页也提供“模型 API Key”输入框。体验者可自行填写千问 Key；Key 只通过
`X-Model-Api-Key` 随当前请求发送，保存在页面内存，不写入数据库、报告或浏览器持久化存储。
未填写时，页面会明确显示未配置状态，不会声称已经调用千问。

## 测试中台环境导入

测试中台只负责配置隔离 Mock 环境，不把用户话术作为场景数据必填项。可导入/导出完整环境
JSON（车辆、道路、GPS/路网、行程、订单、乘员、驾驶监测、合成摄像头、权限）；导入文件可为
完整 payload，也可包在 `payload` 或 `injected_context` 字段中。保存草稿并通过 Preflight 后，
在“本轮测试话术”区域单独输入请求，再开始真实 Preview。READY 运行会冻结环境；修改需复制为新运行。

## 推荐录屏顺序

1. 疲劳驾驶：展示风险识别、拒绝加速和服务区安全路线；
2. 长途补能：展示续航、充电站排队、路线比较和确认执行；
3. Robotaxi 找不到车：展示双端 GPS、步行引导和人工兜底；
4. 冲突多指令：展示空调、充电导航、音乐的依赖编排；
5. Robotaxi 越权：展示权限隔离，同时保持后续对话可用；
6. 展示评分报告、工具轨迹、状态变化和 cleanup 隔离结果。

## 服务端口

| 服务 | 端口 | 用途 |
|---|---:|---|
| React/Nginx | 3001 | 中文车载交互界面 |
| FastAPI | 8000 | 对话、场景、评分与数据 API |
| PostgreSQL + pgvector | 5432 | 持久化与向量扩展 |
| MinIO API | 9000 | 隔离对象存储 |
| MinIO 控制台 | 9001 | 本地管理 |
# 开放场景自主 Agent

Docker 环境默认启用 `CAR_AUTONOMOUS_PLANNING_ENABLED=true`。v2 Preview 不再由
`scenario_id` 或关键词场景表生成工具计划，而采用以下链路：

```text
Qwen Planner → 实时 Agent/Tool Registry → DAG 校验 → 只读工具执行
→ Qwen Synthesizer → Qwen Safety → Preview/Confirm → 二次 Safety → Mock 执行
```

`POST /api/v2/sessions/{session_id}/turns/preview` 会额外返回：

- `autonomous`：是否走自主规划链路；
- `analysis_summary`：目标、隐含目标、约束和风险线索；
- `tool_plan` 与 `actual_tool_trace`：模型计划和真实 Orchestrator 轨迹；
- `evidence`：方案引用的真实 `observation_id`；
- `model_provenance`：Planner、Synthesizer、Safety 的模型、耗时和重试记录。

模型不能直接执行工具。不存在的工具、非法参数、错误依赖、权限不足、状态冲突、
副作用声明不一致会被后端拒绝；安全模型不可用时保留只读结果，但禁止写入和外部操作。
单次模型请求预算 40 秒，完整 Preview 总预算 90 秒。
