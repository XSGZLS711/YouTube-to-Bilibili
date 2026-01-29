#!/usr/bin/env python3
"""
全局配置文件
管理所有模块的配置参数
"""

import os
import torch
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.absolute()

class DeviceConfig:
    """设备配置 - 自动检测并选择最佳设备"""
    
    @staticmethod
    def get_device():
        """自动检测并返回最佳设备"""
        if torch.backends.mps.is_available():
            device = torch.device("mps")
            print(f"✓ 检测到Apple Silicon GPU (MPS)")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
            print(f"✓ 检测到NVIDIA GPU (CUDA)")
        else:
            device = torch.device("cpu")
            print(f"✓ 使用CPU模式")
        return device
    
    @staticmethod
    def get_device_name():
        """获取设备名称"""
        if torch.backends.mps.is_available():
            return "mps"
        elif torch.cuda.is_available():
            return "cuda"
        return "cpu"


class PathConfig:
    """路径配置"""
    
    PROJECT_ROOT = PROJECT_ROOT
    
    # 输入路径
    INPUT_VIDEO = PROJECT_ROOT / "01_download" / "video" / "input.mp4"
    
    # 转录路径
    TRANSCRIPT_OUTPUT = PROJECT_ROOT / "02_transcription" / "transcripts" / "result_en.json"
    
    # 翻译路径
    TRANSLATION_OUTPUT = PROJECT_ROOT / "03_translation" / "translations" / "result_zh.json"
    
    # 语音克隆路径
    VOICE_CLONING_DIR = PROJECT_ROOT / "04_voice_cloning"
    SPEAKER_EMBEDDING = VOICE_CLONING_DIR / "output" / "speaker_embedding.pkl"
    AUDIO_FEATURES = VOICE_CLONING_DIR / "output" / "audio_features.json"
    CLONED_AUDIO = VOICE_CLONING_DIR / "output" / "cloned_audio.wav"
    
    # 唇同步路径
    LIP_SYNC_DIR = PROJECT_ROOT / "05_lip_sync"
    WAV2LIP_CHECKPOINT = LIP_SYNC_DIR / "models" / "wav2lip.pth"
    SYNCED_VIDEO = LIP_SYNC_DIR / "output" / "synced_video.mp4"
    TEMP_DIR = LIP_SYNC_DIR / "temp"
    
    # 字幕路径
    SUBTITLE_OUTPUT = PROJECT_ROOT / "06_subtitles" / "subtitles" / "bilingual.srt"
    
    # 最终输出路径
    FINAL_VIDEO = PROJECT_ROOT / "07_composition" / "output" / "final_video.mp4"


class WhisperConfig:
    """Whisper转录配置"""
    
    # 模型选择 (质量优先)
    MODEL_SIZE = "large-v3"
    
    # 词级时间戳（关键功能）
    WORD_TIMESTAMPS = True
    
    # VAD过滤
    VAD_FILTER = True
    
    # 语言检测
    DETECT_LANGUAGE = True
    
    # 计算类型 (优化性能)
    COMPUTE_TYPE = "float16" if DeviceConfig.get_device() == "cuda" else "int8"
    
    # 批处理大小
    BATCH_SIZE = 16


class VoiceCloningConfig:
    """语音克隆配置"""
    
    # 模型选择
    MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
    
    # 目标语言
    TARGET_LANGUAGE = "zh-cn"
    
    # 温度参数 (控制随机性)
    TEMPERATURE = 0.7
    
    # 长度缩放
    LENGTH_SCALE = 1.0
    
    # 速度缩放
    SPEED_SCALE = 1.0
    
    # 分段处理 (质量优先)
    SEGMENT_BY_WORDS = True
    
    # 保持停顿
    PRESERVE_PAUSES = True
    
    # 音调迁移
    PITCH_TRANSFER = True
    
    # 情感转移
    EMOTION_TRANSFER = True
    
    # 说话者参考音频时长（秒）
    SPEAKER_REFERENCE_DURATION = 15.0
    
    # 采样率
    SAMPLE_RATE = 24000


class TranslationConfig:
    """翻译配置"""
    
    # 翻译API选择 (免费模型)
    # 选项: "google", "deepl", "chatgpt", "local"
    TRANSLATION_ENGINE = "google"
    
    # 保持停顿
    PRESERVE_PAUSES = True
    
    # 词对齐
    ALIGN_WORDS = True
    
    # 上下文窗口大小 (句子数)
    CONTEXT_WINDOW = 3
    
    # API超时（秒）
    TIMEOUT = 30
    
    # 重试次数
    MAX_RETRIES = 3


class LipSyncConfig:
    """唇同步配置"""
    
    # Wav2Lip检查点路径
    CHECKPOINT_PATH = PathConfig.WAV2LIP_CHECKPOINT
    
    # 面部检测填充 (top, bottom, left, right)
    FACE_PADDING = (0, 20, 0, 0)
    
    # 调整因子 (质量优先)
    RESIZE_FACTOR = 1
    
    # 使用平滑
    USE_SMOOTHING = False
    
    # 批处理大小 (MPS优化)
    BATCH_SIZE = 16
    
    # 混合精度 (节省显存)
    USE_HALF_PRECISION = True
    
    # 帧率
    TARGET_FPS = 30


class SubtitleConfig:
    """字幕配置"""
    
    FONT_SIZE = 24
    FONT_NAME = "SF Pro Display"
    PRIMARY_COLOR = "&H00FFFFFF"
    OUTLINE_COLOR = "&H40000000"
    BACK_COLOR = "&H80000000"
    BORDER_STYLE = 3
    OUTLINE = 2
    SHADOW = 1
    MARGIN_BOTTOM = 80
    MARGIN_LR = 20
    ALIGNMENT = 2
    LINE_SPACING = 8
    
    # 字幕样式
    STYLE = "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=1,Shadow=0,MarginV=50"


class CompositionConfig:
    """视频合成配置"""
    
    # 视频编码器
    VIDEO_CODEC = "libx264"
    
    # 音频编码器
    AUDIO_CODEC = "aac"
    
    # 视频质量
    CRF = 23
    
    # 音频比特率
    AUDIO_BITRATE = "192k"
    
    # 嵌入字幕
    BURN_SUBTITLES = True
    
    # 质量检查
    QUALITY_CHECK = True


class LoggingConfig:
    """日志配置"""
    
    # 日志级别 (DEBUG, INFO, WARNING, ERROR)
    LOG_LEVEL = "INFO"
    
    # 日志文件路径
    LOG_FILE = PROJECT_ROOT / "pipeline.log"
    
    # 控制台输出
    CONSOLE_OUTPUT = True
    
    # 显示进度条
    SHOW_PROGRESS = True


class QualityConfig:
    """质量保证配置"""
    
    # 最小音色相似度
    MIN_VOICE_SIMILARITY = 0.85
    
    # 最小音调相关性
    MIN_PITCH_CORRELATION = 0.80
    
    # 最小停顿准确度
    MIN_PAUSE_ACCURACY = 0.90
    
    # 最小情感转移准确度
    MIN_EMOTION_ACCURACY = 0.75
    
    # 最小MOS评分
    MIN_MOS_SCORE = 4.0
    
    # 唇同步质量
    MAX_LIP_SYNC_ERROR_MS = 40
    MIN_FRAME_ACCURACY = 0.95


class PerformanceConfig:
    """性能配置"""
    
    # 设备
    DEVICE = DeviceConfig.get_device()
    DEVICE_NAME = DeviceConfig.get_device_name()
    
    # 线程数
    NUM_WORKERS = 4
    
    # 内存优化
    MEMORY_OPTIMIZATION = True
    
    # 缓存目录
    CACHE_DIR = PROJECT_ROOT / ".cache"
    
    # 临时文件清理
    CLEAN_TEMP_FILES = True


# 创建必要的目录
def setup_directories():
    """创建所有必要的目录"""
    directories = [
        PathConfig.PROJECT_ROOT / "01_download" / "video",
        PathConfig.TRANSCRIPT_OUTPUT.parent,
        PathConfig.TRANSLATION_OUTPUT.parent,
        PathConfig.VOICE_CLONING_DIR / "output",
        PathConfig.LIP_SYNC_DIR / "output",
        PathConfig.LIP_SYNC_DIR / "temp",
        PathConfig.LIP_SYNC_DIR / "models",
        PathConfig.SUBTITLE_OUTPUT.parent,
        PathConfig.FINAL_VIDEO.parent,
        PerformanceConfig.CACHE_DIR,
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    
    print(f"✓ 目录结构已创建")


# 配置汇总
def print_config():
    """打印当前配置"""
    print("\n" + "="*60)
    print("项目配置")
    print("="*60)
    print(f"设备: {PerformanceConfig.DEVICE_NAME}")
    print(f"Whisper模型: {WhisperConfig.MODEL_SIZE}")
    print(f"语音克隆模型: {VoiceCloningConfig.MODEL_NAME}")
    print(f"翻译引擎: {TranslationConfig.TRANSLATION_ENGINE}")
    print(f"唇同步批大小: {LipSyncConfig.BATCH_SIZE}")
    print(f"质量优先级: 最高")
    print("="*60 + "\n")


if __name__ == "__main__":
    setup_directories()
    print_config()
