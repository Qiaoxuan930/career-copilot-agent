# Python 异步高并发与 FastAPI 后端工程高频面经

## 1. FastAPI 异步编程为什么不能调用同步阻塞客户端？
FastAPI 的 `async def` 路由运行在单线程 `asyncio` 事件循环（Event Loop）上。大模型 API 调用属于典型的 **I/O 密集型操作**（耗时 2~10 秒）。如果在 `async def` 里使用同步 `requests` 或同步 `OpenAI()` 客户端，整个事件循环会被卡死，期间所有并发请求甚至 `/health` 探针都会排队阻塞。必须使用 `httpx.AsyncClient` 和 `AsyncOpenAI` 配合 `await` 让出事件循环。

## 2. asyncio.gather 与 Semaphore 并发限流与失败隔离
`asyncio.gather()` 可同时并发执行多个协程（如并行查向量和 BM25，或并发批跑评测集），总耗时取决于最慢的单个任务。在批量调用外部 LLM API 时，必须配合两点最佳实践：① 用 `asyncio.Semaphore(5)` 控制最大并发数，防止触发上游 429 限流；② 传入 **`return_exceptions=True`** 实现失败隔离，防止单个任务异常连累整批结果崩溃。

## 3. ContextVar 在全链路 trace_id 追踪中的作用
在异步并发场景下，普通全局变量会被并发协程互相覆盖导致日志串号，而多线程的 `threading.local()` 在单线程事件循环中无法隔离不同协程。Python 标准库的 `contextvars.ContextVar` 提供协程级上下文隔离，在 FastAPI HTTP 中间件里调用 `set_trace_id()` 后，深层所有函数都能安全读取当前请求专属的 `trace_id` 而无需层层传参。

## 4. FastAPI 依赖注入（Depends）与 SSE 流式推送
- **Depends 依赖注入**：实现路由与底层资源解耦；带 `yield` 的依赖（如 `get_db_session`）可在请求结束或报错时自动归还数据库连接；写 `pytest` 时可通过 `app.dependency_overrides` 零成本将真实大模型替换为 FakeLLM。
- **SSE（Server-Sent Events）**：基于 HTTP 单向长连接（`Content-Type: text/event-stream`），比 WebSocket 更轻量易穿代理，是 AI Agent 实时推送思考步骤、工具轨迹和打字机 Token 流的行业标配。
