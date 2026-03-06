# assistant.py

from openai import OpenAI
from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL_ID

class RagAssistant:
    def __init__(self):
        self.client = OpenAI(
            api_key=LLM_API_KEY,
            base_url=LLM_BASE_URL
        )

    def generate_answer(self, query, context_list):
        context_text = ""
        for i, item in enumerate(context_list):
            # 这里构建的顺序 [1], [2]... 对应列表中的 index
            context_text += f"""
--- 资料 [{i+1}] ---
来源论文: {item['metadata']['title']}
章节: {item['metadata']['section']}
内容: {item['content']}
"""
        
        system_prompt = """你是专业论文分析助手。根据给出的论文资料回答问题。
要求：
1. 回答必须在句子末尾引用来源，格式为 （1），（2） 等。
2. 回答要严谨，不要杜撰资料中没有的内容。
3. 如果资料不足，请回答：“根据现有文献资料，我无法回答这个问题”。
4. **不要在回答末尾生成“参考文献”列表，只需在正文中引用即可。**
"""
        user_prompt = f"""
背景知识:
{context_text}

问题: {query}
"""
        response = self.client.chat.completions.create(
            model=LLM_MODEL_ID,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1
        )
        return response.choices[0].message.content