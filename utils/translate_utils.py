#!/usr/bin/env python3
"""
翻译工具集 - 支持多种翻译引擎，包括 LLM 智能翻译
"""

import json
import time
from typing import List, Dict, Any
import requests

class BaseTranslator:
    def translate(self, text: str) -> str:
        raise NotImplementedError
    
    def translate_batch(self, segments: List[Dict]) -> List[str]:
        raise NotImplementedError

class GoogleTranslator(BaseTranslator):
    def __init__(self):
        from googletrans import Translator
        self.translator = Translator()

    def translate(self, text: str) -> str:
        try:
            # 确保同步调用
            result = self.translator.translate(text, src='en', dest='zh-cn')
            if hasattr(result, 'text'):
                return result.text
            return str(result)
        except Exception as e:
            print(f"Google 翻译出错: {e}")
            return text
            
    def translate_batch(self, segments: List[Dict]) -> List[str]:
        return [self.translate(s.get('text', "")) for s in segments]

    def generate_metadata(self, transcript_segments: List[Dict]) -> Dict[str, Any]:
        return {
            "title": "【自动搬运】精彩视频分享",
            "desc": "本视频由 AI 自动转译生成。",
            "tags": ["搬运", "科技", "视频"]
        }


class LLMTranslator(BaseTranslator):
    """使用大语言模型进行上下文感知的智能翻译"""
    
    def __init__(self, api_key: str, base_url: str, model: str = "gpt-3.5-turbo"):
        self.api_key = api_key
        self.base_url = base_url
        self.model = model

    def translate_batch(self, segments: List[Dict]) -> List[str]:
        """
        批量翻译以保留上下文 (自动分块与重试)
        segments: 包含 'text' 键的字典列表
        """
        if not self.api_key:
            return [s['text'] for s in segments]

        final_translations = []
        batch_size = 30  # 每批处理30句，防止Token过多
        total_segments = len(segments)
        
        print(f"开始 LLM 翻译，共 {total_segments} 句，分 { (total_segments + batch_size - 1) // batch_size } 批处理...")

        for start_idx in range(0, total_segments, batch_size):
            end_idx = min(start_idx + batch_size, total_segments)
            batch_segments = segments[start_idx:end_idx]
            
            # 这里的 batch_idx 是相对于当前 batch 的索引
            full_text = "\n".join([f"[{i}] {s['text']}" for i, s in enumerate(batch_segments)])
            
            prompt = f"""You are a professional video subtitle translator. Translate the following English video transcript into idiomatic, natural-sounding Chinese (Simplified). 
            
Requirements:
1. Maintain a natural, conversational tone suitable for Bilibili audience.
2. Keep the meaning accurate but prioritize flow and local expressions over word-for-word translation.
3. Keep the original segment markers like [0], [1], etc. at the start of each translated line.
4. Return ONLY the translated lines with their markers.

Transcript:
{full_text}
"""
            
            # 重试逻辑
            max_retries = 3
            success = False
            
            for attempt in range(max_retries):
                try:
                    headers = {
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json"
                    }
                    
                    payload = {
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": "You are a professional translator expert in video localization."},
                            {"role": "user", "content": prompt}
                        ],
                        "temperature": 0.3
                    }
                    
                    # 增加超时时间到 120s
                    response = requests.post(f"{self.base_url}/chat/completions", headers=headers, json=payload, timeout=120)
                    response.raise_for_status()
                    result = response.json()
                    content = result['choices'][0]['message']['content']
                    
                    # 解析当前 batch 的结果
                    batch_translations_map = {}
                    for line in content.strip().split('\n'):
                        if ']' in line:
                            try:
                                idx_part, text_part = line.split(']', 1)
                                idx = int(idx_part.replace('[', '').strip())
                                batch_translations_map[idx] = text_part.strip()
                            except:
                                continue
                    
                    # 填充这一批次的结果
                    for i in range(len(batch_segments)):
                        # 如果 API 漏掉了某句，回退到原文
                        final_translations.append(batch_translations_map.get(i, batch_segments[i]['text']))
                        
                    print(f"  - 批次 {start_idx}-{end_idx} 翻译成功")
                    success = True
                    break
                    
                except Exception as e:
                    print(f"  - 批次 {start_idx}-{end_idx} 失败 (尝试 {attempt+1}/{max_retries}): {e}")
                    time.sleep(2) # 失败等待
            
            if not success:
                print(f"  ! 批次 {start_idx}-{end_idx} 彻底失败，将抛出异常")
                raise RuntimeError(f"DeepSeek 翻译在批次 {start_idx}-{end_idx} 连续失败")

        return final_translations

    def generate_metadata(self, transcript_segments: List[Dict]) -> Dict[str, Any]:
        """
        根据字幕内容生成 B站 元数据 (标题、简介、标签)
        """
        if not self.api_key:
            return {
                "title": "自动生成视频",
                "desc": "本视频由 AI 自动转译生成。",
                "tags": ["AI", "科技", "搬运"]
            }
            
        # 提取前 2000 个字符作为摘要参考
        full_text = " ".join([s['text'] for s in transcript_segments])[:2000]
        
        prompt = f"""Based on the video transcript below, generate metadata for a Bilibili video upload.
        
Requirements:
1. Title: Catchy, click-baity but accurate, in Chinese Simplified. Max 80 characters.
2. Description: A concise summary of the video content, in Chinese Simplified.
3. Tags: 5-8 relevant tags, separated by commas.
4. Output Format: JSON only, with keys "title", "desc", "tags" (list of strings).

Transcript:
{full_text}...
"""
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You are a professional Bilibili content operator."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.7,
            "response_format": {"type": "json_object"}
        }
        
        try:
            response = requests.post(f"{self.base_url}/chat/completions", headers=headers, json=payload, timeout=60)
            response.raise_for_status()
            result = response.json()
            content = result['choices'][0]['message']['content']
            return json.loads(content)
        except Exception as e:
            print(f"元数据生成失败: {e}")
            return {
                "title": "【AI搬运】精彩视频分享",
                "desc": f"视频内容摘要：{full_text[:100]}...",
                "tags": ["搬运", "分享", "视频"]
            }

def get_translator(config):
    """根据配置返回翻译器实例"""
    if config.get('engine') == 'llm' and config.get('api_key'):
        return LLMTranslator(
            api_key=config['api_key'],
            base_url=config.get('base_url', "https://api.openai.com/v1"),
            model=config.get('model', "gpt-3.5-turbo")
        )
    return GoogleTranslator()
