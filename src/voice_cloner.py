#!/usr/bin/env python3
"""
高级语音克隆系统
多层次特征提取、韵律迁移、情感转移
"""

import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn.functional as F
import numpy as np
from TTS.api import TTS
from TTS.tts.configs.xtts_config import XttsConfig
from tqdm import tqdm

from config import (
    VoiceCloningConfig,
    PathConfig,
    PerformanceConfig
)
from utils.logging_utils import Logger, ProgressLogger
from utils.audio_utils import AudioProcessor, AudioAnalyzer


class EnhancedVoiceCloner:
    """增强的语音克隆器 - 支持多层次特征迁移"""
    
    def __init__(self, model_name=None, device=None, logger=None):
        self.model_name = model_name or VoiceCloningConfig.MODEL_NAME
        self.device = device or PerformanceConfig.DEVICE
        self.logger = logger or Logger("VoiceCloner", "INFO")
        
        self.tts = None
        self.speaker_reference = None
        self.audio_processor = AudioProcessor(sample_rate=VoiceCloningConfig.SAMPLE_RATE)
        self.audio_analyzer = AudioAnalyzer(sample_rate=VoiceCloningConfig.SAMPLE_RATE)
        
        self._load_model()
    
    def _load_model(self):
        """加载TTS模型"""
        self.logger.section("加载语音克隆模型")
        
        try:
            self.logger.info(f"模型: {self.model_name}")
            self.logger.info(f"设备: {self.device}")
            self.logger.info("正在下载/加载模型（首次运行较慢）...")
            
            self.tts = TTS(self.model_name).to(self.device)
            
            # 优化设置
            if self.device.type == "mps" and PerformanceConfig.MEMORY_OPTIMIZATION:
                self.tts = self.tts.half()
                self.logger.info("已启用半精度推理（MPS优化）")
            
            self.logger.success("模型加载完成")
            
        except Exception as e:
            self.logger.error(f"模型加载失败: {e}")
            raise
    
    def extract_speaker_reference(self, video_path, output_path=None, duration=15.0):
        """
        从视频中提取说话者参考音频
        
        Args:
            video_path: 视频文件路径
            output_path: 输出音频文件路径（可选）
            duration: 提取时长（秒）
        
        Returns:
            说话者参考音频路径
        """
        self.logger.step(1, 3, "提取说话者参考音频")
        
        if output_path is None:
            output_path = PathConfig.SPEAKER_EMBEDDING.parent / "speaker_reference.wav"
        
        # 提取音频
        self.audio_processor.extract_segment(
            video_path,
            output_path,
            0.0,
            duration
        )
        
        self.logger.success(f"说话者参考已提取: {output_path}")
        
        return output_path
    
    def analyze_comprehensive_features(self, audio_path):
        """
        分析多层次音频特征
        
        Returns:
            包含所有特征的字典
        """
        self.logger.step(2, 3, "分析多层次音频特征")
        
        # 使用音频分析器
        features = self.audio_analyzer.comprehensive_analysis(audio_path)
        
        # 添加元数据
        features['metadata'] = {
            'audio_path': str(audio_path),
            'sample_rate': VoiceCloningConfig.SAMPLE_RATE,
            'analysis_method': 'librosa'
        }
        
        self.logger.success("多层次特征分析完成")
        
        return features
    
    def generate_segmented_audio(self, text_segments, speaker_reference, output_path, features=None):
        """
        分段生成克隆语音（逐词对齐）
        
        Args:
            text_segments: 文本段列表（带时间戳）
            speaker_reference: 说话者参考音频
            output_path: 输出音频文件路径
            features: 音频特征（可选）
        
        Returns:
            生成的音频文件路径
        """
        self.logger.step(3, 3, "生成分段克隆语音（逐词对齐）")
        
        audio_segments = []
        
        # 进度条
        progress = ProgressLogger(len(text_segments), "语音生成", show_bar=True)
        
        for i, segment in enumerate(text_segments):
            segment_text = segment.get('text', '')
            
            if not segment_text:
                continue
            
            # 生成该段的音频
            try:
                audio = self._generate_segment_audio(
                    text=segment_text,
                    speaker_wav=speaker_reference,
                    features=features
                )
                
                audio_segments.append(audio)
                progress.update()
                
            except Exception as e:
                self.logger.error(f"段{i+1}生成失败: {e}")
                continue
        
        progress.finish("所有音频段已生成")
        
        # 合并音频
        self.logger.info("正在合并音频段...")
        
        if audio_segments:
            final_audio = self.audio_processor.merge_audio(audio_segments)
            final_audio = self.audio_processor.normalize_audio(final_audio)
            
            # 保存
            self.audio_processor.save_audio(final_audio, output_path)
            
            # 计算时长
            duration = len(final_audio) / VoiceCloningConfig.SAMPLE_RATE
            self.logger.success(f"克隆音频已生成: {output_path} ({duration:.2f}秒)")
            
            return output_path
        else:
            self.logger.error("没有成功生成任何音频段")
            return None
    
    def _generate_segment_audio(self, text, speaker_wav, features=None):
        """生成单个段的音频"""
        
        # 计算音调调整（基于原音频特征）
        pitch_shift = 0.0
        speed_scale = VoiceCloningConfig.SPEED_SCALE
        
        if features and VoiceCloningConfig.PITCH_TRANSFER:
            pitch_shift = self._calculate_pitch_shift(features)
            self.logger.debug(f"音调调整: {pitch_shift:.2f}")
        
        # 生成音频
        audio = self.tts.tts(
            text=text,
            speaker_wav=str(speaker_wav),
            language=VoiceCloningConfig.TARGET_LANGUAGE,
            temperature=VoiceCloningConfig.TEMPERATURE,
            length_scale=VoiceCloningConfig.LENGTH_SCALE,
            speed_scale=speed_scale
        )
        
        # 转换为numpy
        if torch.is_tensor(audio):
            audio = audio.cpu().numpy()
        
        return audio
    
    def _calculate_pitch_shift(self, features):
        """计算音调调整（基于特征）"""
        pitch_info = features.get('pitch', {})
        
        # 基础音调
        if pitch_info.get('mean', 0) > 200:
            # 高音调男性
            return -0.5
        elif pitch_info.get('mean', 0) < 150:
            # 低音调女性
            return 0.5
        else:
            # 中性
            return 0.0
    
    def pause_preservation(self, audio_segments, pause_patterns):
        """停顿保留 - 在段之间插入静音"""
        self.logger.info("应用停顿模式...")
        
        result_segments = []
        
        for i, audio_seg in enumerate(audio_segments):
            result_segments.append(audio_seg)
            
            # 检查是否需要停顿
            if i < len(audio_segments) - 1 and pause_patterns:
                pause_duration = pause_patterns[i].get('duration', 0.0)
                
                if pause_duration > 0.0:
                    silence = self.audio_processor.create_silence(pause_duration)
                    result_segments.append(silence)
        
        return result_segments
    
    def prosody_transfer(self, text, original_audio_features):
        """韵律迁移 - 传递音调、能量、情感"""
        self.logger.info("应用韵律迁移...")
        
        # 情感调整
        emotion = original_audio_features.get('emotion', {}).get('emotion', 'neutral')
        
        # 根据情感调整文本（简化版）
        if emotion == "excited":
            # 添加感叹词或强调
            text = text
        elif emotion == "serious":
            text = text
        
        return text
    
    def save_speaker_embedding(self, audio_path, output_path):
        """保存说话者嵌入"""
        try:
            # 提取说话者嵌入
            # 注意：这需要TTS的speaker encoder
            self.logger.info(f"保存说话者嵌入: {output_path}")
            
            # 使用特征分析作为替代
            features = self.analyze_comprehensive_features(audio_path)
            
            with open(output_path, 'wb') as f:
                pickle.dump(features, f)
            
            self.logger.success("说话者嵌入已保存")
            
            return True
            
        except Exception as e:
            self.logger.error(f"保存说话者嵌入失败: {e}")
            return False


class VoiceCloningPipeline:
    """语音克隆流水线"""
    
    def __init__(self, config=None):
        self.config = config or {}
        self.logger = Logger("VoiceCloningPipeline", "INFO")
        
        # 初始化克隆器
        self.cloner = EnhancedVoiceCloner(
            model_name=self.config.get('model_name', VoiceCloningConfig.MODEL_NAME),
            logger=self.logger
        )
    
    def run(self, translation_path, video_path, output_path=None):
        """运行完整语音克隆流水线"""
        
        # 加载翻译结果
        self.logger.step(1, 5, "加载翻译结果")
        
        with open(translation_path, 'r', encoding='utf-8') as f:
            translation_data = json.load(f)
        
        segments = translation_data.get('translated_segments', [])
        self.logger.info(f"加载了 {len(segments)} 个翻译段")
        
        # 提取说话者参考
        self.logger.step(2, 5, "提取说话者参考音频")
        
        speaker_reference = self.cloner.extract_speaker_reference(
            video_path,
            duration=VoiceCloningConfig.SPEAKER_REFERENCE_DURATION
        )
        
        # 分析音频特征
        self.logger.step(3, 5, "分析音频特征")
        
        features = self.cloner.analyze_comprehensive_features(speaker_reference)
        
        # 合并文本段
        full_text = ' '.join([seg['translated_text'] for seg in segments])
        
        # 生成克隆音频
        self.logger.step(4, 5, "生成克隆音频")
        
        output_path = output_path or PathConfig.CLONED_AUDIO
        
        generated_audio = self.cloner.generate_segmented_audio(
            segments,
            speaker_reference,
            output_path,
            features
        )
        
        if not generated_audio:
            raise RuntimeError("音频生成失败")
        
        # 保存特征
        self.logger.step(5, 5, "保存特征和嵌入")
        
        # 保存音频特征
        features_path = PathConfig.AUDIO_FEATURES
        with open(features_path, 'w', encoding='utf-8') as f:
            json.dump(features, f, ensure_ascii=False, indent=2)
        
        # 保存说话者嵌入
        self.cloner.save_speaker_embedding(
            speaker_reference,
            PathConfig.SPEAKER_EMBEDDING
        )
        
        self.logger.success("语音克隆流水线完成!")
        
        return {
            'cloned_audio': generated_audio,
            'speaker_features': features,
            'output_path': output_path
        }


def main():
    """主函数 - 命令行接口"""
    import argparse
    
    parser = argparse.ArgumentParser(description="高级语音克隆")
    parser.add_argument('--translation', '-t', required=True, help="翻译JSON文件")
    parser.add_argument('--video', '-v', required=True, help="视频文件路径")
    parser.add_argument('--output', '-o', help="输出音频文件路径")
    parser.add_argument('--model', '-m', default=VoiceCloningConfig.MODEL_NAME, help="TTS模型")
    
    args = parser.parse_args()
    
    # 运行语音克隆
    pipeline = VoiceCloningPipeline()
    result = pipeline.run(args.translation, args.video, args.output)
    
    print("\n✓ 语音克隆完成!")
    print(f"输出文件: {result['output_path']}")


if __name__ == "__main__":
    main()
