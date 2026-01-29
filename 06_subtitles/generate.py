#!/usr/bin/env python3
"""
中英双语字幕生成模块
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import PathConfig
from utils.logging_utils import Logger


class BilingualSubtitleGenerator:
    """中英双语字幕生成器"""
    
    def __init__(self, logger=None):
        self.logger = logger or Logger("SubtitleGenerator", "INFO")
    
    def time_to_srt_format(self, seconds):
        """将秒数转换为SRT时间格式"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        milliseconds = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"
    
    def load_translation(self, translation_path):
        """加载翻译结果"""
        with open(translation_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        return data.get('translated_segments', [])
    
    def generate_srt(self, translated_segments, output_path):
        """
        生成中英双语SRT字幕
        
        Args:
            translated_segments: 翻译段列表
            output_path: 输出SRT文件路径
        """
        self.logger.section("生成中英双语字幕")
        self.logger.info(f"段数: {len(translated_segments)}")
        
        srt_content = []
        
        for i, segment in enumerate(translated_segments, 1):
            start_time = segment['start']
            end_time = segment['end']
            
            original_text = segment.get('original_text', '')
            translated_text = segment.get('translated_text', '')
            
            # SRT格式：中英文双语
            subtitle_text = f"{original_text}\n{translated_text}"
            
            # 时间格式
            start_srt = self.time_to_srt_format(start_time)
            end_srt = self.time_to_srt_format(end_time)
            
            # SRT条目
            entry = f"{i}\n{start_srt} --> {end_srt}\n{subtitle_text}\n\n"
            srt_content.append(entry)
        
        # 保存SRT文件
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.writelines(srt_content)
        
        self.logger.success(f"字幕已保存: {output_path}")
        self.logger.info(f"共生成 {len(srt_content)} 个字幕条目")
        
        return output_path


class SubtitlePipeline:
    """字幕流水线"""
    
    def __init__(self, config=None):
        self.config = config or {}
        self.logger = Logger("SubtitlePipeline", "INFO")
        
        # 初始化生成器
        self.generator = BilingualSubtitleGenerator(logger=self.logger)
    
    def run(self, translation_path, output_path=None):
        """运行字幕生成流水线"""
        
        # 加载翻译
        self.logger.step(1, 2, "加载翻译结果")
        
        segments = self.generator.load_translation(translation_path)
        
        if not segments:
            self.logger.error("没有找到翻译段")
            return None
        
        self.logger.info(f"加载了 {len(segments)} 个翻译段")
        
        # 生成字幕
        self.logger.step(2, 2, "生成中英双语SRT字幕")
        
        output_path = output_path or PathConfig.SUBTITLE_OUTPUT
        
        generated_path = self.generator.generate_srt(
            segments,
            output_path
        )
        
        self.logger.success("字幕生成完成!")
        
        return {
            'subtitle_path': generated_path,
            'segments_count': len(segments)
        }


def main():
    """主函数 - 命令行接口"""
    import argparse
    
    parser = argparse.ArgumentParser(description="生成中英双语字幕")
    parser.add_argument('--translation', '-t', required=True, help="翻译JSON文件")
    parser.add_argument('--output', '-o', help="输出SRT文件路径")
    
    args = parser.parse_args()
    
    # 运行字幕生成
    pipeline = SubtitlePipeline()
    result = pipeline.run(args.translation, args.output)
    
    if result:
        print("\n✓ 字幕生成完成!")
        print(f"输出文件: {result['subtitle_path']}")
    else:
        print("\n✗ 字幕生成失败")
        sys.exit(1)


if __name__ == "__main__":
    main()
