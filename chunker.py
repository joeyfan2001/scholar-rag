import os
import re
import hashlib
import json
from langchain_text_splitters import RecursiveCharacterTextSplitter

class PaperChunker:
    def __init__(self, cache_dir="./chunk_cache"):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=1024,
            chunk_overlap=100,
            separators=["\n\n", "\n", " ", ""],
            strip_whitespace=True
        )
        self.cache_dir = cache_dir
        if not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir)

    def chunk(self, paper):
        title = paper["title"]
        paper_id = self._generate_paper_id(title)
        cache_file_path = os.path.join(self.cache_dir, f"{paper_id}.json")

        if os.path.exists(cache_file_path):
            print(f"📦 发现本地分块缓存: {title}")
            with open(cache_file_path, "r", encoding="utf-8") as f:
                return json.load(f)

        print(f"✂️ 开始切分论文: {title}")
        full_text = paper["text"]
        sections = self.split_by_headings(full_text)
        
        chunks =[]
        chunk_id = 0

        for sec in sections:
            sub_chunks = self.splitter.split_text(sec)
            section_heading = self._extract_heading(sec)
            for sub in sub_chunks:
                if not sub:
                    continue
                # 修复: 补充了将数据存入 chunks 的逻辑
                chunks.append({
                    "id": f"{paper_id}_{chunk_id}",
                    "text": sub,
                    "metadata": {
                        "title": title,
                        "section": section_heading
                    }
                })
                chunk_id += 1

        with open(cache_file_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)

        return chunks

    def split_by_headings(self, text):
        sections = re.split(r'(?=\n#{1,6} )', text)
        return[s.strip() for s in sections if s.strip()]

    def _extract_heading(self, section):
        lines = section.strip().splitlines()
        for line in lines:
            if line.startswith("#"):
                return line.lstrip("#").strip()
        return "unknown_section"

    def _generate_paper_id(self, title):
        return hashlib.md5(title.encode("utf-8")).hexdigest()[:8]