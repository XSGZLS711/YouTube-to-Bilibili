#!/usr/bin/env python3
"""
增强的Whisper转录模块
支持词级时间戳、VAD过滤、Apple Silicon优化
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from faster_whisper import WhisperModel
from tqdm import tqdm
import torch

from config import (
    WhisperConfig,
    PathConfig,
    PerformanceConfig
)
from utils.logging_utils import Logger, ProgressLogger
from utils.audio_utils import AudioProcessor, AudioAnalyzer


class EnhancedTranscriber:
    """增强的转录器 - 支持词级时间戳"""
    
    def __init__(self, model_size="large-v3", device=None, logger=None):
        self.model_size = model_size
        self.device = device or PerformanceConfig.DEVICE
        self.logger = logger or Logger("Transcriber", "INFO")
        
        self.model = None
        self.audio_processor = AudioProcessor(sample_rate=16000)
        self.audio_analyzer = AudioAnalyzer(sample_rate=16000)
        
        self._load_model()
    
    def _load_model(self):
        """加载Whisper模型"""
        self.logger.section("加载Whisper模型")
        
        # 根据设备选择计算类型
        if self.device.type == "cuda":
            compute_type = "float16"
        else:
            compute_type = "int8"
        
        self.logger.info(f"模型大小: {self.model_size}")
        self.logger.info(f"设备: {self.device}")
        self.logger.info(f"计算类型: {compute_type}")
        self.logger.info("正在下载/加载模型（首次运行较慢）...")
        
        self.model = WhisperModel(
            self.model_size,
            device=self.device.type,
            compute_type=compute_type,
            download_root=PerformanceConfig.CACHE_DIR
        )
        
        self.logger.success("模型加载完成")
    
    def transcribe(self, audio_path, output_path=None, language="en"):
        """
        转录音频为文本（带词级时间戳）
        
        Args:
            audio_path: 音频文件路径
            output_path: 输出JSON文件路径（可选）
            language: 源语言（默认英文）
        
        Returns:
            转录结果（包含词级时间戳）
        """
        self.logger.section("开始转录")
        self.logger.info(f"音频文件: {audio_path}")
        self.logger.info(f"源语言: {language}")
        
        # 加载音频
        audio, sr = self.audio_processor.load_audio(audio_path, sr=16000)
        duration = len(audio) / sr
        self.logger.info(f"音频时长: {duration:.2f}秒")
        
        # 转录
        self.logger.info("正在转录...")
        
        segments, info = self.model.transcribe(
            audio,
            language=language,
            word_timestamps=True,  # 关键：词级时间戳
            vad_filter=WhisperConfig.VAD_FILTER,
            beam_size=5,
            best_of=5,
            temperature=0.0,
            compression_ratio_threshold=2.4,
            no_speech_threshold=0.6
        )
        
        self.logger.success(f"转录完成: {info.language}语言")
        self.logger.info(f"检测语言: {info.language}")
        self.logger.info(f"音频时长: {info.duration:.2f}秒")
        
        # 处理结果
        transcript = self._process_segments(segments)
        
        # 统计信息
        num_words = sum(len(seg.get('words', [])) for seg in transcript)
        self.logger.info(f"段数: {len(transcript)}")
        self.logger.info(f"总词数: {num_words}")
        
        # 保存结果
        if output_path:
            self._save_transcript(transcript, audio_path, output_path)
        
        return transcript
    
    def _process_segments(self, segments):
        """处理转录段"""
        transcript = []
        
        for segment in segments:
            seg_data = {
                'id': segment.id,
                'start': float(segment.start),
                'end': float(segment.end),
                'text': segment.text.strip(),
                'avg_logprob': float(segment.avg_logprob),
                'no_speech_prob': float(segment.no_speech_prob),
                'words': []
            }
            
            # 处理词级时间戳
            if hasattr(segment, 'words') and segment.words:
                for word_info in segment.words:
                    word_data = {
                        'word': word_info.word.strip(),
                        'start': float(word_info.start),
                        'end': float(word_info.end),
                        'probability': float(word_info.probability)
                    }
                    seg_data['words'].append(word_data)
            
            transcript.append(seg_data)
        
        return transcript
    
    def _save_transcript(self, transcript, audio_path, output_path):
        """保存转录结果为JSON"""
        # 获取音频时长
        duration = self.audio_processor.get_duration(audio_path)
        
        # 构建输出结构
        output_data = {
            'metadata': {
                'audio_file': str(audio_path),
                'duration': duration,
                'language': 'en',
                'model': self.model_size,
                'word_timestamps': True
            },
            'segments': transcript,
            'statistics': {
                'total_segments': len(transcript),
                'total_words': sum(len(seg.get('words', [])) for seg in transcript),
                'avg_segment_duration': duration / len(transcript) if transcript else 0
            }
        }
        
        # 保存为JSON
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        
        self.logger.success(f"转录结果已保存: {output_path}")
    
    def analyze_speaker_characteristics(self, audio_path):
        """分析说话者特征"""
        self.logger.section("分析说话者特征")
        
        # 提取参考音频（前15秒）
        reference_audio, sr = self.audio_processor.load_audio(
            audio_path,
            duration=15.0
        )
        
        # 分析音频
        characteristics = self.audio_analyzer.comprehensive_analysis(
            audio_path
        )
        
        self.logger.success("说话者特征分析完成")
        
        return characteristics


class TranscriptionPipeline:
    """转录流水线"""
    
    def __init__(self, config=None):
        self.config = config or {}
        self.logger = Logger("TranscriptionPipeline", "INFO")
        
        # 初始化转录器
        self.transcriber = EnhancedTranscriber(
            model_size=self.config.get('model_size', WhisperConfig.MODEL_SIZE),
            logger=self.logger
        )
    
    def run(self, video_path, output_path=None):
        """运行完整转录流水线"""
        
        # 提取音频
        self.logger.step(1, 4, "提取音频")
        
        temp_audio = PathConfig.PROJECT_ROOT / ".cache" / "temp_audio.wav"
        temp_audio.parent.mkdir(parents=True, exist_ok=True)
        
        self.transcriber.audio_processor.extract_segment(
            video_path,
            temp_audio,
            0.0,
            self.transcriber.audio_processor.get_duration(video_path)
        )
        
        # 转录音频
        self.logger.step(2, 4, "转录音频（词级时间戳）")
        
        transcript = self.transcriber.transcribe(
            temp_audio,
            output_path or PathConfig.TRANSCRIPT_OUTPUT
        )
        
        # 分析说话者特征
        self.logger.step(3, 4, "分析说话者特征")
        
        speaker_features = self.transcriber.analyze_speaker_characteristics(
            temp_audio
        )
        
        # 保存说话者特征
        self.logger.step(4, 4, "保存分析结果")
        
        if output_path is None:
            output_path = PathConfig.TRANSCRIPT_OUTPUT
        
        # 添加说话者特征到转录结果
        with open(output_path, 'r', encoding='utf-8') as f:
            output_data = json.load(f)
        
        output_data['speaker_characteristics'] = speaker_features
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        
        self.logger.success(f"完整转录结果已保存: {output_path}")
        
        return {
            'transcript': transcript,
            'speaker_features': speaker_features,
            'output_path': output_path
        }


def main():
    """主函数 - 命令行接口"""
    import argparse
    
    parser = argparse.ArgumentParser(description="增强的Whisper转录")
    parser.add_argument('--audio', '-a', required=True, help="音频文件路径")
    parser.add_argument('--output', '-o', help="输出JSON文件路径")
    parser.add_argument('--model', '-m', default=WhisperConfig.MODEL_SIZE, help="Whisper模型大小")
    parser.add_argument('--language', '-l', default="en", help="源语言")
    
    args = parser.parse_args()
    
    # 运行转录
    transcriber = EnhancedTranscriber(model_size=args.model)
    transcript = transcriber.transcribe(
        args.audio,
        args.output,
        args.language
    )
    
    print("\n✓ 转录完成!")
    print(f"输出文件: {args.output}")


if __name__ == "__main__":
    main()
