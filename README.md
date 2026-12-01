# 景区数字人导游 · 多景区 RAG 智能问答服务

> 中国软件杯大赛 A5 赛题「景区数字人导游」的后端智能问答服务：把景区文档变成可检索的知识库，让数字人导游据实回答游客问题，并且听得懂游客的语气。

![python](https://img.shields.io/badge/Python-3.12-3776AB)
![fastapi](https://img.shields.io/badge/FastAPI-0.136-009688)
![llm](https://img.shields.io/badge/LLM-DeepSeek-4B6BFB)
![embedding](https://img.shields.io/badge/Embedding-bge--small--zh--v1.5-orange)
![vector](https://img.shields.io/badge/VectorStore-FAISS-00599C)
![db](https://img.shields.io/badge/DB-MySQL-4479A1)

---

## 项目简介

数字人导游的难点不在于"会说话"，而在于**说得准、说得像人**。景区信息分散在导游词、官网、票务规则里，直接丢给大模型只会得到似是而非的答案；而一个只会念稿子的导游，游客问两句就不想理了。

本项目是这套数字人系统的**问答中台**：

- **说得准** —— 用 RAG 把景区文档切片、向量化、建索引，回答只依据检索到的资料，资料里没有就老实说不知道，杜绝票价、开放时间这类数字被编造；
- **说得像人** —— 先识别游客情绪（兴奋 / 好奇 / 焦虑 / 困惑 / 不满 / 疲劳 / 平静），再把对应的语气要求注入 Prompt，让同一个导游对"好累啊"和"门票多少钱"给出完全不同的回应；
- **接得上** —— 对上游提供 HTTP + SSE 接口，由 SpringBoot 业务后端调用，小程序端逐字收到回答，首字延迟从数秒降到几百毫秒。

系统整体为三层：微信小程序（前端交互与 3D 数字人）→ SpringBoot（业务、用户、订单）→ 本服务（RAG 智能问答）。

---

## 核心能力

### 🧠 多景区知识库隔离

每座景区一套独立的 FAISS 索引，存放在 `data/faiss/{scenic_id}.index` + `{scenic_id}.docs.pkl`。请求只带 `area_id`，服务自动路由到对应知识库，景区之间互不干扰，新增景区只需放入索引文件、无需改代码。

当前内置：`lingshan`（灵山胜境）、`nianhuawan`（拈花湾禅意小镇）。

### ♻️ 知识库热缓存（LFU + TTL）

`ScenicStore` 让同一景区的所有游客共用一份索引实例，避免每个请求重复加载上百 MB 的向量库：

- 同时最多缓存 10 个景区，超限时淘汰访问频率最低的（LFU）；
- 1 小时无人访问自动释放（TTL）；
- 后台更新知识库后可 `reload()` 热重载，无需重启服务；
- 全程加锁，多线程并发安全。

### 🔍 RAG 检索链路

```text
游客问题
   ├─ 向量化：bge-small-zh-v1.5（512 维，本地推理，不消耗 API 额度）
   ├─ 召回：FAISS IndexFlatIP（内积检索，向量已 L2 归一化 → 等价余弦相似度）
   └─ 取 Top-K 片段 → 拼进 Prompt 的「景区资料」区
```

文本入库时按 400 字切块、相邻块重叠 60 字，并优先在句号、问号、换行处断开，避免把一句话劈成两半。

### 🎭 情绪感知（两级识别）

| 级别 | 方式 | 特点 |
| --- | --- | --- |
| 一级 | 关键词规则匹配（`RULES`） | 零延迟、零成本，覆盖"好累""太贵""怎么办""为什么"等高频表达 |
| 二级 | DeepSeek 分类（temperature=0） | 规则未命中时兜底，返回严格 JSON |
| 兜底 | 异常即降级 `neutral` | 情感识别失败不影响主流程 |

识别结果不只是标签，还带 `tone_guide`（语气指导）和 `reason`（判定原因），直接参与 Prompt 构造。

### 💬 情绪驱动的回答风格

`PromptBuilder` 把情绪映射成具体写作要求，例如：

- `fatigued` → 优先推荐轻松路线、观光车和就近景点；
- `dissatisfied` → 先认可感受再给实际帮助，**不要过度道歉**；
- `curious` → 用生动的方式讲，可以补充有意思的细节。

同时 Prompt 里写死了一批硬约束：禁止客服套话（"非常理解您的感受"）、禁止每次同样句式开头、数字类信息必须来自资料、回答控制在 150 字以内、不使用 Markdown。

### 🧵 多轮对话记忆

`ConversationManager` 按 `session_id` 保存最近 10 轮问答（`deque(maxlen=20)`），提供两种注入形式：

- **历史文本**：格式化为「游客：… / 小慧：…」直接拼进 Prompt，保证上下文连贯；
- **情绪轨迹**：如 `neutral → curious → anxious，当前情绪：anxious`，让导游察觉游客状态在变化。

会话存在内存中，游客离开调用 `clear` 释放，不落库、不留痕。

### 🗄️ 结构化数据直查（绕过向量检索）

票价、开放时间、游览路线这类**精确信息**不该靠语义相似度碰运气。`QueryRouter` 用关键词判断意图，命中则直接查 MySQL：

| 命中关键词 | 查询 |
| --- | --- |
| 门票 / 票价 / 多少钱 | `ticket_type` 表 |
| 路线 / 怎么走 | `route` 表 |
| 开放时间 / 演出时间 | `attraction_spot` 表 |

查到的实时数据在 Prompt 中标注「实时数据（优先使用）」，优先级高于文档片段。

### ⚡ 流式输出（SSE）

`POST /api/chat/ask/stream` 返回 `text/event-stream`，按帧推送：

```text
data: {"type":"meta","session_id":"...","emotion":"fatigued"}

data: {"type":"token","content":"祥符禅寺"}

data: {"type":"token","content":"那边有千年银杏，"}

data: {"type":"done","emotion":"fatigued","hit":true,"elapsed_ms":1240}
```

前端可先用 `meta` 帧拿到情绪（驱动数字人表情/动作），再逐字渲染 `token`，最后用 `done` 帧的 `hit` 判断本次是否真的命中了知识库。

### 📄 文档结构化抽取

`POST /api/extract` 让大模型把非结构化景区文档抽成结构化条目：名称、类别（景点/票务/表演/餐饮/交通/路线）、简介、开放时间、票价、建议时长、注意事项；路线类还会抽出**有序节点** `waypoints`，可直接落库供小程序渲染路线图。

---

## 系统架构

```text
┌─────────────────┐      ┌──────────────────┐      ┌──────────────────────────┐
│  微信小程序      │      │    SpringBoot    │      │   本服务 (FastAPI:8001)   │
│  数字人 / 对话   │─────▶│  用户 / 订单 / 鉴权 │─────▶│  /api/chat  /api/extract │
└─────────────────┘      └──────────────────┘      └────────────┬─────────────┘
                                                                 │
                        ┌────────────────────────────────────────┼───────────────┐
                        ▼                    ▼                   ▼               ▼
                  ┌───────────┐      ┌──────────────┐    ┌────────────┐  ┌───────────┐
                  │ QueryRouter│      │  Retriever   │    │EmotionDet. │  │Conversation│
                  │ 意图分流   │      │ 向量召回      │    │ 情绪识别    │  │  多轮记忆  │
                  └─────┬─────┘      └──────┬───────┘    └─────┬──────┘  └─────┬─────┘
                        ▼                   ▼                  ▼               ▼
                  ┌───────────┐      ┌──────────────┐    ┌────────────┐  ┌───────────┐
                  │   MySQL   │      │ FAISS + bge  │    │  DeepSeek  │  │  内存队列  │
                  └───────────┘      └──────────────┘    └────────────┘  └───────────┘
                                            │
                                            ▼
                                    ┌──────────────┐        ┌────────────┐
                                    │ PromptBuilder│───────▶│    LLM     │
                                    │  情绪+资料拼装│        │ 流式生成    │
                                    └──────────────┘        └────────────┘
```

一次问答的执行顺序：`意图分流查库 → ‖情绪识别 + 向量召回（并行）→ 拼 Prompt → 流式生成 → 写入记忆 → 发 done 帧`。情绪识别与检索用线程池并行，避免串行叠加延迟。

---

## 目录结构

```text
Digital-Human-Tour-Guide/
├── main.py                      # FastAPI 入口：CORS、启动预热、路由注册
├── .env                         # 密钥与数据库配置（不应提交，见下方说明）
├── requirementsts.txt            # 依赖清单
├── data/
│   └── faiss/
│       ├── lingshan.index       # 灵山胜境向量索引
│       ├── lingshan.docs.pkl    # 对应的文本块
│       ├── nianhuawan.index     # 拈花湾向量索引
│       └── nianhuawan.docs.pkl
└── rag/
    ├── api/
    │   ├── chat.py              # 问答接口（同步 + SSE 流式 + 会话管理）
    │   ├── extract.py           # 文档结构化抽取接口
    │   └── routes.py            # 路由统一注册
    ├── core/
    │   ├── pipeline.py          # RAG 主流程编排
    │   ├── retriever.py         # 检索器
    │   ├── llm.py               # DeepSeek 客户端（阻塞 / 流式）
    │   ├── prompt.py            # 语气映射与 Prompt 构造
    │   ├── emotion_detector.py  # 两级情绪识别
    │   ├── query_router.py      # 意图分流（知识库 / 数据库）
    │   ├── conversation.py      # 多轮记忆与情绪轨迹
    │   └── scenic_store.py      # 多景区索引缓存（LFU + TTL）
    ├── config/config.py          # 全局参数集中配置
    ├── db/                       # MySQL 连接与查询仓库
    ├── embedding/embedder.py     # 向量化模型单例
    ├── ingestion/                # 文本切块、结构化抽取、建库
    └── vectorstore/faiss_store.py# FAISS 读写封装
```

---

## 快速开始

### 1. 环境要求

- Python 3.12
- MySQL 8.x（承载景点、票务、路线等结构化数据）
- 可访问 `api.deepseek.com` 的网络
- 首次运行需准备好 `BAAI/bge-small-zh-v1.5` 的本地模型缓存（代码以 `local_files_only=True` 加载）

### 2. 安装依赖

```bash
pip install -r requirementsts.txt
```

> 依赖清单文件名是 `requirementsts.txt`（多了一个 s），注意不要写成 `requirements.txt` 导致找不到文件。

### 3. 配置环境变量

在项目根目录创建 `.env`：

```ini
# DeepSeek 大模型
DEEPSEEK_API_KEY=sk-你的密钥

# MySQL 结构化数据
MYSQL_HOST=127.0.0.1
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=你的密码
MYSQL_DB=scenicAI
```

`rag/config/config.py` 通过 `python-dotenv` 读取以上变量，其余检索参数（切块大小、Top-K、向量维度等）也在该文件中集中调整。

### 4. 准备知识库

把构建好的索引放到 `data/faiss/` 下，命名规则为 `{scenic_id}.index` 与 `{scenic_id}.docs.pkl`。服务通过文件是否存在判断景区可用性：

```python
is_available("lingshan")   # → os.path.exists("data/faiss/lingshan.index")
```

`ScenicStore.BASE_PATH` 是**相对路径**，因此必须在项目根目录启动服务。

### 5. 启动

```bash
python main.py
# 或
uvicorn main:app --host 0.0.0.0 --port 8001
```

启动时会预热 embedder 与高频景区 `lingshan`，日志出现 `✅ 服务就绪` 后即可访问 `http://localhost:8001/docs` 查看交互式接口文档。

---

## API 一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 服务信息与可用接口索引 |
| POST | `/api/chat/ask` | 一次性返回完整回答（同步版） |
| POST | `/api/chat/ask/stream` | SSE 流式回答，**推荐使用** |
| DELETE | `/api/chat/session/{session_id}?area_id=` | 清除某个会话的历史 |
| GET | `/api/chat/session/{session_id}/history?area_id=` | 查询会话历史（调试用） |
| POST | `/api/extract` | 景区文档结构化抽取 |

### 请求 / 响应示例

```bash
curl -X POST http://localhost:8001/api/chat/ask/stream \
  -H "Content-Type: application/json" \
  -d '{
    "question": "我好累啊，附近有清静点的地方吗",
    "area_id": "lingshan",
    "session_id": "visitor_001",
    "visitor_name": "李女士"
  }'
```

同步接口的响应结构：

```json
{
  "code": 0,
  "message": "success",
  "data": {
    "answer": "祥符禅寺那边有棵千年银杏，人少也凉快……",
    "session_id": "visitor_001",
    "emotion": "fatigued",
    "hit": true,
    "elapsed_ms": 1240
  }
}
```

`hit` 表示本次回答是否引用了知识库或数据库内容，`false` 时前端可提示"建议咨询现场导览"。

---

## 关键配置

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `DEEPSEEK_MODEL` | `deepseek-chat` | 对话与情绪分类共用 |
| `EMBEDDING_MODEL` | `BAAI/bge-small-zh-v1.5` | 本地向量化，512 维 |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 400 / 60 | 文本切块粒度 |
| `TOP_K_VECTOR` / `TOP_K_FINAL` | 5 / 10 | 召回条数与送入模型的条数 |
| `EMBEDDING_DIM` | 512 | 必须与索引维度一致，否则加载报错 |
| `MAX_CACHED_SCENICS` | 10 | 同时缓存的景区数 |
| `TTL_SECONDS` | 3600 | 缓存空闲释放时间 |

---

## 已知限制

- **`.env` 不应进入版本库**：密钥与数据库口令请通过部署环境注入，仓库内只保留 `.env.example`；
- 会话记忆存在进程内存，服务重启即清空，也不支持多实例共享；
- `__pycache__/`、`.idea/` 等开发产物目前仍在仓库中，建议加入 `.gitignore`；
- 同步接口 `/api/chat/ask` 依赖 `pipeline.ask`，当前分支以流式接口为主，联调请优先使用 `/ask/stream`；
- 知识库目前只覆盖两座景区（灵山胜境、拈花湾），新增景区需离线构建索引；
- `main.py` 中的应用标题、CORS 仍为开发期配置（`allow_origins=["*"]`），上线前需收紧。

---

## Roadmap

- [ ] **混合检索**：向量召回 + BM25 关键词召回，用 RRF 融合，再做 Cross-Encoder 重排（`bge-reranker-base`），解决"专有名词查不准"的问题
- [ ] 会话记忆迁移到 Redis，支持多实例与断线续聊
- [ ] 情绪识别结果回传前端，驱动数字人表情与口型动画
- [ ] 知识库增量更新与管理后台（上传文档 → 自动切块建库 → 热重载）
- [ ] 检索效果评估集与离线评测脚本（Recall@K、MRR）
- [ ] 接入语音识别与合成，形成完整的语音导游闭环

---

## 赛题与致谢

本项目为中国软件杯大学生计算机大赛 **A5 赛题「景区数字人导游」**参赛作品的后端模块，与团队的小程序端、SpringBoot 业务端共同构成完整系统。

向量模型与重排模型来自 BAAI（北京智源人工智能研究院）开源；对话能力由 DeepSeek 提供。

---

## License

仓库暂未声明开源协议，如需复用请先联系作者。
