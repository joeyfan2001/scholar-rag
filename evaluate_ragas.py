# evaluate_ragas.py
# 修复版：解决 NaN、Timeout 和 n=1 参数错误

import os
import json
from typing import List, Dict
import pandas as pd  # 用于更好地展示和保存结果

from datasets import Dataset
from ragas import evaluate, RunConfig  # 引入 RunConfig 控制并发
from ragas.metrics import (
    answer_relevancy,
    faithfulness,
    context_precision,
    context_recall,
)

# =========================
# 复用项目中的配置
# =========================
from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL_ID, EMBEDDING_MODEL_NAME

# 显式为 Ragas 构造一个 LLM（走 DashScope 的 OpenAI 兼容接口）
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import OllamaEmbeddings

# 【核心修复 1】配置评估专用 LLM (Judge LLM)
# 注意：评估模型必须是“非思考”模型。不要使用 R1 或 QwQ。
# 推荐使用 qwen-plus 或 qwen-max 的标准版本。
ragas_llm = LangchainLLMWrapper(
    ChatOpenAI(
        # 建议强制硬编码为一个稳定的标准模型，例如 "qwen-plus"
        # 如果你 config 里的 LLM_MODEL_ID 是思考模型，这里一定要改掉
        model="qwen-plus", 
        base_url=LLM_BASE_URL,
        api_key=LLM_API_KEY,
        temperature=0.0,  # 评估需要确定性，设为0
        timeout=120,      # 防止单次请求超时
        max_retries=3,    # 增加重试
       
    )
)

# 使用本地 Ollama Embedding 模型（与项目保持一致）
ragas_embeddings = LangchainEmbeddingsWrapper(
    OllamaEmbeddings(
        model=EMBEDDING_MODEL_NAME,  # bge-m3
        base_url="http://localhost:11434",
    )
)

# =========================
# 复用项目中的 RAG 组件
# =========================
from main import load_data_from_directory
from vector_store import ChromaVectorStore
from retrievers import BM25Retriever, DenseRetriever, HybridRetriever
from reranker import Reranker
from assistant import RagAssistant

def load_test_samples(path: str = "./test/test.json") -> List[Dict]:
    """加载人工构建的测试集（JSON 数组格式）。"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"未找到测试集文件: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("test.json 格式错误，顶层应为数组（list）。")

    samples: List[Dict] = []
    for i, item in enumerate(data):
        if "question" not in item:
            print(f"⚠️ 第 {i} 条样本缺少 question 字段，已跳过。")
            continue
        samples.append(
            {
                "question": item["question"],
                "ground_truth": item.get("ground_truth", ""),
                "ground_truth_contexts": item.get("ground_truth_contexts", []),
            }
        )
    return samples

def build_rag_pipeline():
    """构建与主程序一致的 RAG 检索与回答组件。"""
    print("⏳ 初始化向量库与检索组件...")
    vdb = ChromaVectorStore()
    bm25 = BM25Retriever()
    dense = DenseRetriever(vdb)
    hybrid = HybridRetriever(dense, bm25)
    reranker = Reranker()
    assistant = RagAssistant()

    print("📚 加载数据并构建索引...")
    chunks = load_data_from_directory("./data")
    if not chunks:
        raise RuntimeError("未从 ./data 加载到任何分块，无法进行评估。")

    vdb.add_chunks(chunks)
    bm25.add_chunks(chunks)
    print("✅ 数据入库与 BM25 索引构建完成。")

    return hybrid, reranker, assistant

def run_inference_on_samples(
    samples: List[Dict],
    hybrid: HybridRetriever,
    reranker: Reranker,
    assistant: RagAssistant,
    top_k_recall: int = 10,
    top_k_rerank: int = 4,
) -> List[Dict]:
    """对测试集中每个问题跑一遍完整 RAG 流程。"""
    eval_records: List[Dict] = []

    for idx, sample in enumerate(samples):
        question = sample["question"]
        ground_truth = sample.get("ground_truth", "")
        # ground_truth_contexts 如果测试集里没有，就设为空列表
        gt_contexts = sample.get("ground_truth_contexts", []) 
        
        # 注意：Ragas 要求 ground_truth 必须是字符串，不能为 None
        if ground_truth is None: ground_truth = ""

        print(f"\n🔍 [{idx + 1}/{len(samples)}] 评估问题: {question}")

        # 1. Hybrid 检索
        retrieved = hybrid.search(question, top_k=top_k_recall)
        if not retrieved:
            print("  ⚠️ 未检索到任何上下文，跳过该样本。")
            continue

        # 2. Reranker 重排序
        reranked = reranker.rerank(question, retrieved, top_k=top_k_rerank)
        if not reranked:
            print("  ⚠️ Rerank 后为空，跳过该样本。")
            continue

        # 3. 生成回答（主程序的 Assistant 可以是思考模型，这没关系）
        answer = assistant.generate_answer(question, reranked)

        # 4. 提取上下文文本
        contexts = [c["content"] for c in reranked]

        eval_records.append(
            {
                "question": question,
                "answer": answer,
                "contexts": contexts,
                "ground_truth": ground_truth,
                # ground_truth_contexts 主要是 Ragas 某些特定指标需要，通常 Context Recall 需要它
                # 如果你的 JSON 里没有这个字段，Ragas 的 context_recall 可能会报 NaN 或低分
                "ground_truth_contexts": gt_contexts, 
            }
        )

    return eval_records

def build_dataset_for_ragas(records: List[Dict]) -> Dataset:
    """转换为 HuggingFace Dataset。"""
    if not records:
        raise ValueError("没有可用于评估的样本。")

    data_dict = {
        "question": [r["question"] for r in records],
        "answer": [r["answer"] for r in records],
        "contexts": [r["contexts"] for r in records],
        "ground_truth": [r["ground_truth"] for r in records],
    }
    return Dataset.from_dict(data_dict)

def save_inference_results(records: List[Dict], output_path: str = "./inference_results.json"):
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"💾 推理结果已保存到: {output_path}")

def load_inference_results(input_path: str = "./inference_results.json") -> List[Dict]:
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"未找到推理结果文件: {input_path}")
        
    with open(input_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    print(f"📂 已加载推理结果: {len(records)} 个样本")
    return records

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="RAG系统评估脚本")
    parser.add_argument("--mode", choices=["inference", "evaluate", "all"], default="all",
                       help="运行模式: inference(仅推理), evaluate(仅评估), all(完整流程)")
    parser.add_argument("--input", default="./inference_results.json",
                       help="推理结果文件路径(用于evaluate模式)")
    parser.add_argument("--output", default="./inference_results.json",
                       help="推理结果保存路径(用于inference模式)")
    args = parser.parse_args()
    
    # ==================== 模式1: 仅推理 ====================
    if args.mode == "inference":
        test_samples = load_test_samples("./test/test.json")
        print(f"✅ 成功加载测试样本数量: {len(test_samples)}")
        
        hybrid, reranker, assistant = build_rag_pipeline()
        eval_records = run_inference_on_samples(
            test_samples,
            hybrid=hybrid,
            reranker=reranker,
            assistant=assistant
        )
        print(f"\n✅ 完成推理样本数量: {len(eval_records)}")
        
        if eval_records:
            save_inference_results(eval_records, args.output)
        return

    # ==================== 准备评估数据 (Evaluate/All 模式共用) ====================
    eval_records = []
    
    if args.mode == "all":
        # 先推理
        test_samples = load_test_samples("./test/test.json")
        hybrid, reranker, assistant = build_rag_pipeline()
        eval_records = run_inference_on_samples(
            test_samples,
            hybrid=hybrid,
            reranker=reranker,
            assistant=assistant
        )
        if eval_records:
            save_inference_results(eval_records, args.output)
    
    elif args.mode == "evaluate":
        # 加载已有结果
        eval_records = load_inference_results(args.input)

    if not eval_records:
        print("❌ 没有可评估的样本，程序结束。")
        return
        
    # ==================== 开始评估 ====================
    dataset = build_dataset_for_ragas(eval_records)
    
    print("\n📊 使用 Ragas 开始评估...")
    
    # 【核心修复 2】配置 RunConfig 以限制并发
    # max_workers=2: 将并发数降下来，避免超时和 Rate Limit
    run_config = RunConfig(
        max_workers=2,
        max_wait=180,  # 单个任务等待时间延长
        max_retries=3
    )

    try:
        result = evaluate(
            dataset,
            metrics=[
                answer_relevancy,
                faithfulness,
                context_precision,
                context_recall,
            ],
            llm=ragas_llm,
            embeddings=ragas_embeddings,
            run_config=run_config,   # 传入并发配置
            raise_exceptions=True   # 遇到单个错误不中断整个程序，会返回 NaN
        )
        
        print("\n" + "="*40)
        print("📝 Ragas 评估结果汇总")
        print("="*40)

        # 【核心修复 3】正确的结果打印方式
        
        # 1. 打印平均分 (Result 对象表现得像字典)
        print("🏆 平均指标分数:")
        try:
            # 将 Result 对象转为字典
            result_dict = dict(result)
            for k, v in result_dict.items():
                print(f"  🔹 {k}: {v:.4f}")
        except Exception as e:
            print(f"  无法打印平均分: {e}")

        # 2. 转换为 DataFrame 以查看详情
        print("\n📄 详细结果预览 (前5条):")
        df = result.to_pandas()
        
        # 检查是否存在 NaN (评估失败的标志)
        if df.isnull().values.any():
            print("⚠️ 【警告】检测到结果中包含 NaN！")
            print("   说明部分样本因为 API 超时或解析错误导致评估失败。")
            print("   请检查 inference_results.json 中的内容是否过长，或尝试降低 max_workers。")
        
        print(df.head().to_string())

        # 3. 保存到 Excel 方便人工检查
        output_excel = "ragas_evaluation_report.xlsx"
        df.to_excel(output_excel, index=False)
        print(f"\n💾 完整评估报告已保存至: {output_excel}")

    except Exception as e:
        print(f"\n❌ 评估过程发生严重错误: {e}")

if __name__ == "__main__":
    main()