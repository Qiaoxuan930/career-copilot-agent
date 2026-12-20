# PostgreSQL、Redis 生产实战与面试简历 STAR 技巧

## 1. Redis SETNX 分布式幂等锁如何防重复退款？
行动型 Agent 在网络重试或用户手抖连点“确认退款”时极易触发重复扣款/退款资损。标准解法是生成业务唯一幂等键 `idem:ticket:{ticket_id}:{tool}:{args_hash}`，执行写操作前调用原子命令 `SET key "LOCKED" NX EX 3600`（`NX` 仅当键不存在时成功，`EX` 设置过期防死锁）。首次请求抢锁成功后执行退款并缓存回执；重复请求抢锁失败直接拦截，返回首次办理结果并标记 `idempotent_hit=true`，实现重复退款拦截率 100%。

## 2. PostgreSQL JSONB 与 SQLAlchemy 2.0 异步连接池
在 Agent 系统中，工单主表适合严格关系型列（方便索引与事务状态机流转），而工具调用的动态入参 `arguments` 与返回值 `result` 天然适合 PostgreSQL 的 `JSONB` 字段（二进制存储且支持 GIN 索引）。借助 SQLAlchemy 2.0 `AsyncEngine` 与连接池（`pool_pre_ping=True`），可以屏蔽底层数据库方言，实现本地 SQLite 快速开发与生产 PostgreSQL 无缝切换。

## 3. 技术岗实习简历 STAR 写法黄金法则
- **S/T（一句话讲清背景与痛点）**：不要堆砌产品废话，直接点出工程难点（如“纯向量召回专有名词漏检”、“写操作幻觉导致资损风险”）。
- **A（核心架构与硬核技术决策）**：写清你选了什么方案、为什么这么选（如“BM25+Dense+RRF+Rerank”、“跨请求 HITL + Redis SETNX 幂等锁”）。
- **R（真实可复现的量化结果）**：必须给出基线到优化后的对比数字（如“Recall@5 从 X% 提升至 Y%”、“端到端处置率从 90.38% 提升至 96.15%，Token 成本直降 24.2%”），切忌编造无法自圆其说的假数据。
