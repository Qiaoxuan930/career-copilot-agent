# RAG 检索增强生成与 RAGAS 评测高频面经

## 1. 为什么需要混合检索（BM25 + Dense 向量）与 RRF？
纯向量（Dense）检索擅长捕捉同义词与语义相似性，但对专业缩写、函数名、错误码（例如 `SETNX`、`ContextVar`、`P95`、`LangGraph`）的精确字面匹配非常弱。引入中文 `jieba` 分词 + `BM25Okapi` 稀疏检索后，可以精准召回专有名词。由于 BM25 无界得分与余弦相似度 `[-1, 1]` 量纲不一致，生产中广泛采用 RRF（Reciprocal Rank Fusion）公式 `Score(d) = sum(1 / (k + rank(d)))`（通常取 `k=60`）按排名融合，避免调权重灾难。

## 2. 切分策略（Chunking）怎么选？
文档切分是 RAG 质量最大的隐形旋钮。常用参数为 `chunk_size=400~600` 字符、`chunk_overlap=60~100` 字符（15% 左右重叠防止跨段语义被截断）。对于技术文档与 Markdown 面经，最佳实践是**标题层级感知切分**：优先按 `## / ###` 边界切块，并将章节标题注入每个 Chunk 的元数据与首行，避免丢失上下文归属。

## 3. Rerank 重排序与 Lost in the Middle 效应
粗排阶段（Recall）通常召回 `top_k=10~20` 保证不漏掉关键文档；但把 20 条全塞进大模型会引发 **Lost in the Middle（中间信息遗忘效应）** 且徒增 Token 成本与延迟。因此引入 Cross-Encoder Rerank（如 BGE-Reranker）对 `(Query, Chunk)` 做交互精排，只保留最相关的 Top-3~5 条送入 LLM 生成。

## 4. RAGAS 四大核心评测指标
- **Recall@K（上下文召回率）**：标准答案所需的证据片段有多少比例出现在检索前 K 条中，反映召回漏检问题。
- **Context Precision（上下文精确度）**：检索回来的前 K 条中相关片段是否排在更靠前的位置，反映排序质量。
- **Faithfulness（忠实度）**：生成的回答中每条论断是否都有检索上下文支撑，直接衡量模型是否产生幻觉。
- **Answer Relevancy（答案相关性）**：生成的回答是否正面、完整地回应了用户的原始提问。
