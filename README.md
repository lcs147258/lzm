# 味澜智答 · 基于检索增强生成的食品企业智能问答系统

本科毕业设计全栈工程项目，严格按照以下技术栈实现并容器化部署：

- **检索引擎**：ParadeDB（PostgreSQL 16 + `pg_search` BM25） + `pgvector` HNSW 向量索引
- **开源模型（全部真实加载运行）**：`BAAI/bge-m3`（1024维语义检索）、`BAAI/bge-reranker-base`（CrossEncoder 原始问句精排）、`BAAI/bge-small-zh-v1.5`（102 条 FAQ 语义复核）、微调 `google-bert/bert-base-chinese`（高风险咨询二分类拦截）
- **核心架构**：Markdown 标题章节切分 + 父子分块（父块 1200 字 / 子块 300 字）、RRF 混合融合、保留关键约束（外卖/隔夜等）查询改写、102 条高频 FAQ 槽位二次校验快速通道、置信度分级回答与拒答、RAGAS + Key Facts / Claim 级离线评测体系
- **服务与前端**：FastAPI + Redis 7 + Vite/TypeScript/Three.js 3D WebGL 暖米色极简工作台 + Nginx

## 一键部署与访问

```bash
docker compose up -d --build
```

| 服务 | 容器名 | 宿主机端口 | 说明 |
| --- | --- | --- | --- |
| 前端工作台 & 反向代理 | `foodrag-frontend` | `http://localhost:8088` | 3D 导览 + 问答透视镜 + 知识库管理 + 离线评测台 |
| FastAPI 后端 API | `foodrag-backend` | `http://localhost:8008` | Swagger 文档：`http://localhost:8008/docs` |
| ParadeDB（pgvector + BM25） | `foodrag-paradedb` | `localhost:5439` | 向量 + BM25 单库双索引 |
| Redis 7 | `foodrag-redis` | `localhost:6389` | 问答缓存、多轮会话与动态配置 |

> 完整指导老师演示脚本与实验指标说明请见 [`docs/指导老师审阅与系统演示手册.md`](./docs/指导老师审阅与系统演示手册.md)。
