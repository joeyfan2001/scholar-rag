# Scholar RAG

基于学术论文的检索增强生成（RAG）系统，采用混合检索 + 重排序策略，为学术研究提供精准的问答服务。

## ✨ 特性

- 📚 **多模态检索**: 结合 BM25 关键词检索和 Dense 向量检索的混合策略
- 🎯 **智能重排序**: 使用 BGE Reranker 对检索结果进行二次排序，提升相关性
- 🔍 **精准溯源**: 每个回答都附带详细的引用来源和原文片段
- 💾 **缓存机制**: 文本分块结果本地缓存，提升加载速度
- 🤖 **多模型支持**: 支持多种 LLM 和嵌入模型配置

## 🏗️ 系统架构

```
Scholar RAG
├── 数据层
│   ├── Markdown 论文文件
│   └── 文本分块
├── 检索层
│   ├── BM25 检索器 (关键词)
│   ├── Dense 检索器 (向量)
│   └── Hybrid 检索器 (混合)
├── 排序层
│   └── Reranker (重排序)
└── 生成层
    └── LLM 助手 (答案生成)
```

## 📦 安装

### 环境要求

- Python 3.8+
- Ollama (用于本地嵌入模型)

### 安装步骤

1. 克隆仓库
```bash
git clone https://github.com/joeyfan2001/scholar_rag.git
cd scholar_rag
```

2. 创建虚拟环境
```bash
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
.venv\Scripts\activate     # Windows
```

3. 安装依赖
```bash
pip install -r requirements.txt
```

4. 启动 Ollama 服务
```bash
ollama serve
```

## ⚙️ 配置

在 `config.py` 中配置你的 API 密钥和模型设置：

```python
# LLM 配置
LLM_MODEL_ID = "qwen3.5-plus"
LLM_API_KEY = "your-api-key"
LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# Reranker & Embedding 配置
RERANKER_MODEL_NAME = "BAAI/bge-reranker-base"
EMBEDDING_MODEL_NAME = "bge-m3"
EMBEDDING_BASE_URL = "http://localhost:11434/api/embeddings"
```

## 🚀 使用方法

### 1. 准备数据

将学术论文的 Markdown 文件放入 `./data` 目录：

```
scholar_rag/
└── data/
    ├── paper1.md
    ├── paper2.md
    └── paper3.md
```

### 2. 运行系统

```bash
python main.py
```

### 3. 交互问答

系统启动后，你可以输入问题并获得基于论文的精准回答：

```
👤 请提问: 什么是注意力机制？
🔍 Hybrid 检索中...
🧠 Reranker 重排序...
🤖 LLM 正在生成回答...

============================== AI 回答 ===============================
注意力机制是一种模拟人类视觉注意力的神经网络技术，它允许模型在处理序列数据时动态地关注不同部分的信息（1）。...
================================================================

-------------------- 📚 引用来源  --------------------
（1） 来源论文: 《Attention Is All You Need》
    📌 章节: Introduction
    📝 原文片段: The dominant sequence transduction models are based on complex recurrent or convolutional neural networks...
------------------------------------------------------------
```

## 📁 项目结构

```
scholar_rag/
├── main.py              # 主程序入口
├── assistant.py         # LLM 助手
├── chunker.py           # 文本分块器
├── retrievers.py        # 检索器 (BM25/Dense/Hybrid)
├── reranker.py          # 重排序器
├── vector_store.py      # 向量数据库
├── config.py            # 配置文件
├── evaluate_ragas.py    # RAGAS 评估脚本
├── requirements.txt     # 依赖列表
├── data/                # 论文数据目录
└── chunk_cache/         # 分块缓存目录
```

## 🔧 核心组件

### PaperChunker
- 使用 RecursiveCharacterTextSplitter 进行智能分块
- 支持按标题切分论文章节
- 本地缓存分块结果，避免重复计算

### 检索器
- **BM25Retriever**: 基于关键词的传统检索
- **DenseRetriever**: 基于向量相似度的语义检索
- **HybridRetriever**: 结合两种方法的优势

### Reranker
- 使用 BGE Reranker 对检索结果重新排序
- 提升最相关内容的排名

### RagAssistant
- 集成 OpenAI API 进行答案生成
- 自动引用来源，确保可追溯性

## 📊 评估

使用 RAGAS 框架评估系统性能：

```bash
python evaluate_ragas.py
```

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

MIT License

## 🙏 致谢

- [ChromaDB](https://www.trychroma.com/) - 向量数据库
- [LangChain](https://github.com/langchain-ai/langchain) - 文本处理工具
- [BGE](https://github.com/FlagOpen/FlagEmbedding) - 嵌入和重排序模型
- [Ollama](https://ollama.ai/) - 本地模型服务
