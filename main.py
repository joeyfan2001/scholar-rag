import os
from vector_store import ChromaVectorStore
from retrievers import BM25Retriever, DenseRetriever, HybridRetriever
from reranker import Reranker
from assistant import RagAssistant
from chunker import PaperChunker

def load_data_from_directory(data_dir="./data"):
    """从指定目录读取所有 .md 文件并分块"""
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        print(f"⚠️ 未找到 {data_dir} 目录，已自动创建。请将 .md 文件放入该目录后重新运行程序。")
        return []

    all_chunks =[]
    chunker = PaperChunker()
    
    # 遍历目录下的所有文件
    for filename in os.listdir(data_dir):
        if filename.endswith(".md"):
            file_path = os.path.join(data_dir, filename)
            print(f"📄 正在读取文件: {filename}")
            
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            
            # 构造输入给 chunker 的字典
            # filename[:-3] 是为了去掉结尾的 ".md" 作为标题
            paper = {
                "title": filename[:-3],
                "text": content
            }
            
            # 切分当前文件并加入总集合
            chunks = chunker.chunk(paper)
            all_chunks.extend(chunks)
            
    return all_chunks


if __name__ == "__main__":
    print("⏳ 初始化系统中，请稍候...")
    
    # 1. 实例化核心组件
    vdb = ChromaVectorStore()
    bm25 = BM25Retriever()
    dense = DenseRetriever(vdb)
    hybrid = HybridRetriever(dense, bm25)
    reranker = Reranker()
    ai_assistant = RagAssistant()
    
    # ================= 数据入库逻辑 =================
    print("\n📚 开始加载本地数据...")
    chunks = load_data_from_directory("./data")
    
    if chunks:
        print(f"💾 共生成 {len(chunks)} 个文本块，正在写入向量库和 BM25 索引...")
        vdb.add_chunks(chunks)
        bm25.add_chunks(chunks)
        print("✅ 数据加载与建立索引完毕！")
    else:
        print("⚠️ 未能加载到任何数据，请检查 ./data 目录下是否有 .md 文件。")
    # ================================================

    print("\n🚀 Hybrid + Rerank RAG 已启动 (输入 exit 退出)")
    while True:
        user_query = input("\n👤 请提问: ")
        if user_query.lower() in ["exit", "quit"]:
            print("👋 感谢使用，再见！")
            break
            
        print("🔍 Hybrid 检索中...")
        retrieved = hybrid.search(user_query, top_k=10)
        
        print("🧠 Reranker 重排序...")
        # 这里的 relevant_chunks 就是真正喂给 LLM 的数据
        relevant_chunks = reranker.rerank(user_query, retrieved, top_k=4)
        
        if not relevant_chunks:
            print("❌ 未在知识库中找到相关资料。")
            continue
            
        print("🤖 LLM 正在生成回答...")
        answer = ai_assistant.generate_answer(user_query, relevant_chunks)
        
        # 1. 打印 LLM 的回答
        print("\n" + "="*30 + " AI 回答 " + "="*30)
        print(answer)
        print("="*67)

        # 2. 打印 参考文献/溯源信息
        print("\n" + "-"*20 + " 📚 引用来源 (References) " + "-"*20)
        for i, chunk in enumerate(relevant_chunks):
            metadata = chunk['metadata']
            content = chunk['content']
            
            # 为了美观，如果内容太长，可以只显示前200字，或者选择全部显示
            # 这里我做了简单的格式化
            print(f"（{i+1}） 来源论文: 《{metadata.get('title', '未知标题')}》")
            print(f"    📌 章节: {metadata.get('section', '未知章节')}")
            # print(f"    📝 原文片段: {content.strip()}") # 如果想看全称，用这一行
            print(f"    📝 原文片段: {content[:150].replace(chr(10), ' ')}...") # 只显示前150字，把换行符替换为空格
            print("-" * 60)
        print("\n")