#!/usr/bin/env python3
"""
音频速度调整工具
使用 pyrubberband 进行高质量的时间拉伸
"""

import os
import numpy as np
import soundfile as sf
import pyrubberband as pyrb


def load_audio(audio_path, target_sr=24000):
    """加载音频并重采样到目标采样率"""
    audio, orig_sr = sf.read(audio_path)
    
    if orig_sr != target_sr:
        import librosa
        audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)
    
    return audio, target_sr


def adjust_audio_speed(input_path, output_path, target_duration, sr=24000, max_rate=2.0):
    """
    调整音频时长到目标时长
    
    Args:
        input_path: 输入音频路径
        output_path: 输出音频路径
        target_duration: 目标时长（秒）
        sr: 采样率
        max_rate: 最大拉伸比例（防止过度拉伸）
    
    Returns:
        float: 实际使用的拉伸比例
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"音频文件不存在: {input_path}")
    
    # 加载音频
    audio, audio_sr = load_audio(input_path, sr)
    current_duration = len(audio) / audio_sr
    
    # 计算需要的拉伸比例
    # rate = current / target
    # rate > 1 表示加速，rate < 1 表示减速
    rate = current_duration / target_duration
    
    # 限制最大拉伸比例
    if rate > max_rate:
        rate = max_rate
    elif rate < 1.0 / max_rate:
        rate = 1.0 / max_rate
    
    print(f"  [语速调整] 当前: {current_duration:.2f}s, 目标: {target_duration:.2f}s, 比例: {rate:.3f}x")
    
    if abs(rate - 1.0) < 0.01:
        # 时长差异小于1%，不需要调整
        sf.write(output_path, audio, audio_sr)
        return 1.0
    
    # 使用 pyrubberband 进行时间拉伸
    try:
        stretched_audio = pyrb.time_stretch(audio, audio_sr, rate)
    except Exception as e:
        print(f"  [警告] pyrubberband 失败: {e}, 使用线性插值")
        # 备用方案：使用 scipy 进行简单的重采样
        from scipy.signal import resample
        new_length = int(len(audio) / rate)
        stretched_audio = resample(audio, new_length)
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 保存
    sf.write(output_path, stretched_audio, audio_sr)
    
    actual_duration = len(stretched_audio) / audio_sr
    print(f"  [语速调整] 调整后: {actual_duration:.2f}s")
    
    return rate


def speed_up_audio(input_path, output_path, speed_factor):
    """
    加速音频（speed_factor > 1）或减速（speed_factor < 1）
    
    Args:
        input_path: 输入路径
        output_path: 输出路径
        speed_factor: 速度因子 (例如 1.2 表示加速20%)
    """
    audio, sr = load_audio(input_path)
    
    # pyrubberband 使用 tempo 形式：rate > 1 表示加速
    stretched_audio = pyrb.time_stretch(audio, sr, speed_factor)
    
    sf.write(output_path, stretched_audio, sr)


def get_audio_duration(audio_path, sr=24000):
    """获取音频时长"""
    audio, _ = load_audio(audio_path, sr)
    return len(audio) / sr


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 4:
        print("用法: python audio_speed_utils.py <输入> <输出> <目标时长(秒)>")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    target_duration = float(sys.argv[3])
    
    adjust_audio_speed(input_file, output_file, target_duration)
    print(f"完成: {output_file}")
