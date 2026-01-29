#!/usr/bin/env python3
"""
全局配置文件
管理所有模块的配置参数
"""

import os
import torch
import sys
import platform
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.absolute()

class DeviceConfig:
    """设备配置 - 自动检测并选择最佳设备"""
    
    @staticmethod
    def get_device():
        """自动检测并返回最佳设备"""
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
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
    
    @staticmethod
    def get_model_root():
        """根据系统自动识别模型存储主路径"""
        system = platform.system()
        local_models = PROJECT_ROOT / "models"
        if local_models.exists():
            return local_models
            
        if system == "Darwin":  # Mac
            return Path.home() / "Models" / "AI_Models"
        elif system == "Windows":
            return Path("D:/AI_Models")
        else:
            return PROJECT_ROOT / "models"

    # 模型基准路径
    MODEL_ROOT = get_model_root()

    # 输入路径
    INPUT_VIDEO = PROJECT_ROOT / "data" / "input" / "input.mp4"
    
    # 唇同步模型路径
    WAV2LIP_CHECKPOINT = MODEL_ROOT / "wav2lip" / "wav2lip.pth"
    S3FD_CHECKPOINT = MODEL_ROOT / "face_detection" / "s3fd.pth"
    
    # 缓存与临时目录
    CACHE_DIR = PROJECT_ROOT / ".cache"
    TEMP_DIR = PROJECT_ROOT / "data" / "temp"

    # 输出路径映射
    TRANSCRIPT_OUTPUT = PROJECT_ROOT / "data" / "transcripts" / "result_en.json"
    TRANSLATION_OUTPUT = PROJECT_ROOT / "data" / "translations" / "result_zh.json"
    SPEAKER_REFERENCE = PROJECT_ROOT / "data" / "audio" / "speaker_reference.wav"
    CLONED_AUDIO = PROJECT_ROOT / "data" / "audio" / "cloned_audio.wav"
    FINAL_VIDEO = PROJECT_ROOT / "data" / "output" / "final_video.mp4"
    SUBTITLE_OUTPUT = PROJECT_ROOT / "data" / "subtitles" / "bilingual.srt"

class WhisperConfig:
    """Whisper转录配置"""
    MODEL_SIZE = "large-v3"
    WORD_TIMESTAMPS = True
    VAD_FILTER = True
    DETECT_LANGUAGE = True
    COMPUTE_TYPE = "float16" if DeviceConfig.get_device_name() == "cuda" else "int8"
    BATCH_SIZE = 16

class VoiceCloningConfig:
    """语音克隆配置"""
    MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
    TARGET_LANGUAGE = "zh-cn"
    TEMPERATURE = 0.7
    LENGTH_SCALE = 1.0
    SPEED_SCALE = 1.0
    SEGMENT_BY_WORDS = True
    PRESERVE_PAUSES = True
    PITCH_TRANSFER = True
    EMOTION_TRANSFER = True
    SPEAKER_REFERENCE_DURATION = 15.0
    SAMPLE_RATE = 24000

class TranslationConfig:
    """翻译配置"""
    TRANSLATION_ENGINE = "google"
    PRESERVE_PAUSES = True
    ALIGN_WORDS = True
    CONTEXT_WINDOW = 3
    TIMEOUT = 30
    MAX_RETRIES = 3

class LipSyncConfig:
    """唇同步配置"""
    CHECKPOINT_PATH = PathConfig.WAV2LIP_CHECKPOINT
    FACE_PADDING = (0, 20, 0, 0)
    RESIZE_FACTOR = 1
    USE_SMOOTHING = False
    BATCH_SIZE = 16
    USE_HALF_PRECISION = True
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
    STYLE = "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=1,Shadow=0,MarginV=50"

class CompositionConfig:
    """视频合成配置"""
    VIDEO_CODEC = "libx264"
    AUDIO_CODEC = "aac"
    CRF = 23
    AUDIO_BITRATE = "192k"
    BURN_SUBTITLES = True
    QUALITY_CHECK = True

class LoggingConfig:
    """日志配置"""
    LOG_LEVEL = "INFO"
    LOG_FILE = PROJECT_ROOT / "pipeline.log"
    CONSOLE_OUTPUT = True
    SHOW_PROGRESS = True

class PerformanceConfig:
    """性能配置"""
    DEVICE = DeviceConfig.get_device()
    DEVICE_NAME = DeviceConfig.get_device_name()
    NUM_WORKERS = 4
    MEMORY_OPTIMIZATION = True
    CACHE_DIR = PathConfig.CACHE_DIR
    CLEAN_TEMP_FILES = True

def setup_directories():
    """创建所有必要的目录"""
    directories = [
        PathConfig.INPUT_VIDEO.parent,
        PathConfig.TRANSCRIPT_OUTPUT.parent,
        PathConfig.TRANSLATION_OUTPUT.parent,
        PathConfig.CLONED_AUDIO.parent,
        PathConfig.FINAL_VIDEO.parent,
        PathConfig.SUBTITLE_OUTPUT.parent,
        PathConfig.TEMP_DIR,
        PerformanceConfig.CACHE_DIR,
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    
    print(f"✓ 目录结构已创建")

def print_config():
    """打印当前配置"""
    print("\n" + "="*60)
    print("项目配置")
    print("="*60)
    print(f"设备: {PerformanceConfig.DEVICE_NAME}")
    print(f"模型根目录: {PathConfig.MODEL_ROOT}")
    print(f"Whisper模型: {WhisperConfig.MODEL_SIZE}")
    print(f"语音克隆模型: {VoiceCloningConfig.MODEL_NAME}")
    print(f"翻译引擎: {TranslationConfig.TRANSLATION_ENGINE}")
    print(f"唇同步批大小: {LipSyncConfig.BATCH_SIZE}")
    print("="*60 + "\n")

if __name__ == "__main__":
    setup_directories()
    print_config()
