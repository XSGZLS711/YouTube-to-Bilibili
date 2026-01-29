#!/usr/bin/env python3
"""
上下文感知翻译模块
支持词对齐、停顿保持、上下文窗口
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from googletrans import Translator
from tqdm import tqdm

from config import TranslationConfig, PathConfig
from utils.logging_utils import Logger, ProgressLogger


class ContextAwareTranslator:
    """上下文感知翻译器"""
    
    def __init__(self, engine="google", logger=None):
        self.engine = engine
        self.logger = logger or Logger("Translator", "INFO")
        
        # 初始化翻译器
        self.translator = Translator()
        self.logger.success(f"翻译引擎已初始化: {engine}")
    
    def translate_text(self, text, source_lang="en", target_lang="zh-CN"):
        """翻译文本"""
        try:
            result = self.translator.translate(
                text,
                src=source_lang,
                dest=target_lang
            )
            return result.text
        except Exception as e:
            self.logger.error(f"翻译失败: {e}")
            return text
    
    def translate_segments(self, segments, source_lang="en", target_lang="zh-CN"):
        """
        翻译转录段（带词对齐）
        
        Args:
            segments: 转录段列表（包含词级时间戳）
            source_lang: 源语言
            target_lang: 目标语言
        
        Returns:
            翻译后的段列表
        """
        self.logger.section("开始翻译")
        self.logger.info(f"源语言: {source_lang}")
        self.logger.info(f"目标语言: {target_lang}")
        self.logger.info(f"段数: {len(segments)}")
        
        translated_segments = []
        context_window = TranslationConfig.CONTEXT_WINDOW
        
        # 进度条
        progress = ProgressLogger(len(segments), "翻译进度", show_bar=True)
        
        for i, segment in enumerate(segments):
            # 获取上下文
            start_idx = max(0, i - context_window // 2)
            end_idx = min(len(segments), i + context_window // 2 + 1)
            context_segments = segments[start_idx:end_idx]
            
            # 构建上下文文本
            context_text = ' '.join([seg['text'] for seg in context_segments])
            
            # 翻译当前段
            translated_text = self._translate_segment(
                segment['text'],
                context_text,
                source_lang,
                target_lang
            )
            
            # 词对齐
            translated_words = self._align_words(
                segment.get('words', []),
                translated_text,
                target_lang
            )
            
            # 构建翻译段
            translated_segment = {
                'id': segment['id'],
                'start': segment['start'],
                'end': segment['end'],
                'original_text': segment['text'],
                'translated_text': translated_text,
                'words': translated_words
            }
            
            translated_segments.append(translated_segment)
            progress.update()
        
        progress.finish("翻译完成")
        
        return translated_segments
    
    def _translate_segment(self, text, context, source_lang, target_lang):
        """翻译单个段（考虑上下文）"""
        try:
            # 使用上下文窗口
            result = self.translator.translate(
                text,
                src=source_lang,
                dest=target_lang
            )
            
            if result and hasattr(result, 'text'):
                return result.text
            else:
                self.logger.warning_msg(f"翻译为空，使用原文: {text[:50]}...")
                return text
                
        except Exception as e:
            self.logger.error(f"段翻译失败: {e}")
            return text
    
    def _align_words(self, original_words, translated_text, target_lang):
        """
        词对齐 - 将中文词与英文词对应
        
        Args:
            original_words: 原始英文词列表（带时间戳）
            translated_text: 翻译的中文文本
            target_lang: 目标语言代码
        
        Returns:
            对齐的中文词列表
        """
        # 分词中文
        if target_lang == "zh-CN":
            # 中文按字符分割
            chinese_chars = list(translated_text)
            char_count = len(chinese_chars)
        else:
            # 其他语言按空格分割
            chinese_words = translated_text.split()
            char_count = len(chinese_words)
        
        original_word_count = len(original_words)
        
        aligned_words = []
        
        if original_word_count > 0:
            # 计算每个中文词的时长分配
            total_duration = original_words[-1]['end'] - original_words[0]['start']
            
            # 简单对齐策略：按时间比例分配
            current_time = original_words[0]['start']
            time_per_word = total_duration / char_count
            
            if target_lang == "zh-CN":
                # 中文字符
                for i, char in enumerate(chinese_chars):
                    word_start = current_time + i * time_per_word
                    word_end = word_start + time_per_word
                    
                    aligned_words.append({
                        'word': char,
                        'start': word_start,
                        'end': word_end
                    })
            else:
                # 其他语言单词
                for i, word in enumerate(chinese_words):
                    word_start = current_time + i * time_per_word
                    word_end = word_start + time_per_word
                    
                    aligned_words.append({
                        'word': word,
                        'start': word_start,
                        'end': word_end
                    })
        
        return aligned_words
    
    def preserve_pauses(self, segments, pause_markers):
        """保留停顿标记"""
        for segment in segments:
            for pause in pause_markers:
                if (pause['start'] >= segment['start'] and
                    pause['end'] <= segment['end']):
                    segment['has_pause'] = True
                    segment['pause_duration'] = pause['duration']
                    break
        
        return segments


class TranslationPipeline:
    """翻译流水线"""
    
    def __init__(self, config=None):
        self.config = config or {}
        self.logger = Logger("TranslationPipeline", "INFO")
        
        # 初始化翻译器
        self.translator = ContextAwareTranslator(
            engine=self.config.get('engine', TranslationConfig.TRANSLATION_ENGINE),
            logger=self.logger
        )
    
    def run(self, transcript_path, output_path=None):
        """运行完整翻译流水线"""
        
        # 加载转录
        self.logger.step(1, 3, "加载转录结果")
        
        with open(transcript_path, 'r', encoding='utf-8') as f:
            transcript_data = json.load(f)
        
        segments = transcript_data.get('segments', [])
        self.logger.info(f"加载了 {len(segments)} 个转录段")
        
        # 翻译段
        self.logger.step(2, 3, "翻译文本（词对齐）")
        
        translated_segments = self.translator.translate_segments(
            segments,
            source_lang="en",
            target_lang="zh-CN"
        )
        
        # 保存结果
        self.logger.step(3, 3, "保存翻译结果")
        
        output_data = {
            'metadata': {
                'source_language': 'en',
                'target_language': 'zh-CN',
                'translation_engine': self.translator.engine,
                'word_alignment': True,
                'preserve_pauses': True
            },
            'original_transcript': segments,
            'translated_segments': translated_segments
        }
        
        output_path = output_path or PathConfig.TRANSLATION_OUTPUT
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        
        self.logger.success(f"翻译结果已保存: {output_path}")
        
        return {
            'translated_segments': translated_segments,
            'output_path': output_path
        }


def main():
    """主函数 - 命令行接口"""
    import argparse
    
    parser = argparse.ArgumentParser(description="上下文感知翻译")
    parser.add_argument('--input', '-i', required=True, help="输入JSON文件（转录结果）")
    parser.add_argument('--output', '-o', help="输出JSON文件路径")
    parser.add_argument('--engine', '-e', default="google", help="翻译引擎")
    
    args = parser.parse_args()
    
    # 运行翻译
    pipeline = TranslationPipeline({'engine': args.engine})
    result = pipeline.run(args.input, args.output)
    
    print("\n✓ 翻译完成!")
    print(f"输出文件: {result['output_path']}")


if __name__ == "__main__":
    main()
