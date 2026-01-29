#!/usr/bin/env python3
"""
音频处理工具集
提供音频处理、分析、转换等功能
"""

import librosa
import numpy as np
import soundfile as sf
from pathlib import Path


class AudioProcessor:
    """音频处理器"""
    
    def __init__(self, sample_rate=24000):
        self.sample_rate = sample_rate
    
    def load_audio(self, audio_path, sr=None, offset=0.0, duration=None):
        """加载音频文件"""
        if sr is None:
            sr = self.sample_rate
        
        audio, sr = librosa.load(
            str(audio_path),
            sr=sr,
            offset=offset,
            duration=duration,
            mono=False
        )
        
        # 转换为单声道
        if audio.ndim > 1:
            audio = librosa.to_mono(audio)
        
        return audio, sr
    
    def save_audio(self, audio, output_path, sr=None):
        """保存音频文件"""
        if sr is None:
            sr = self.sample_rate
        
        sf.write(str(output_path), audio, sr)
        print(f"✓ 音频已保存: {output_path}")
    
    def extract_segment(self, audio_path, output_path, start_time, end_time):
        """提取音频片段"""
        audio, sr = self.load_audio(audio_path, offset=start_time, duration=end_time - start_time)
        self.save_audio(audio, output_path, sr)
        return audio
    
    def get_duration(self, audio_path):
        """获取音频时长（秒）"""
        audio, sr = self.load_audio(audio_path)
        duration = len(audio) / sr
        return duration
    
    def normalize_audio(self, audio):
        """音频归一化"""
        peak = np.max(np.abs(audio))
        if peak > 0:
            audio = audio / peak
        return audio
    
    def apply_fade_in_out(self, audio, fade_duration=0.1):
        """应用淡入淡出"""
        fade_samples = int(fade_duration * self.sample_rate)
        
        # 淡入
        if fade_samples > 0 and len(audio) > fade_samples * 2:
            audio[:fade_samples] *= np.linspace(0, 1, fade_samples)
            audio[-fade_samples:] *= np.linspace(1, 0, fade_samples)
        
        return audio
    
    def create_silence(self, duration):
        """创建静音"""
        num_samples = int(duration * self.sample_rate)
        silence = np.zeros(num_samples, dtype=np.float32)
        return silence
    
    def merge_audio(self, audio_list, sample_rate=None):
        """合并多个音频段"""
        if sample_rate is None:
            sample_rate = self.sample_rate
        
        return np.concatenate(audio_list)
    
    def change_sample_rate(self, audio, original_sr, target_sr):
        """改变采样率"""
        return librosa.resample(audio, orig_sr=original_sr, target_sr=target_sr)
    
    def apply_volume_adjustment(self, audio, gain_db=0.0):
        """应用音量调整（分贝）"""
        gain_linear = 10 ** (gain_db / 20)
        return audio * gain_linear


class AudioAnalyzer:
    """音频分析器 - 分析音调、能量、停顿等"""
    
    def __init__(self, sample_rate=24000):
        self.sample_rate = sample_rate
        self.processor = AudioProcessor(sample_rate)
    
    def analyze_pitch(self, audio):
        """分析音调"""
        pitches, magnitudes = librosa.piptrack(y=audio, sr=self.sample_rate)
        
        # 提取有声帧的音调
        voiced_pitches = pitches[magnitudes > np.max(magnitudes) * 0.1]
        voiced_pitches = voiced_pitches[voiced_pitches > 0]
        
        if len(voiced_pitches) > 0:
            pitch_mean = np.mean(voiced_pitches)
            pitch_std = np.std(voiced_pitches)
            pitch_min = np.min(voiced_pitches)
            pitch_max = np.max(voiced_pitches)
        else:
            pitch_mean = 0
            pitch_std = 0
            pitch_min = 0
            pitch_max = 0
        
        return {
            'mean': float(pitch_mean),
            'std': float(pitch_std),
            'min': float(pitch_min),
            'max': float(pitch_max),
            'range': float(pitch_max - pitch_min)
        }
    
    def analyze_energy(self, audio, frame_length=2048, hop_length=512):
        """分析能量"""
        energy = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)
        
        energy_mean = np.mean(energy)
        energy_std = np.std(energy)
        energy_min = np.min(energy)
        energy_max = np.max(energy)
        
        # 能量轮廓（时序）
        energy_contour = energy.flatten()
        
        return {
            'mean': float(energy_mean),
            'std': float(energy_std),
            'min': float(energy_min),
            'max': float(energy_max),
            'contour': energy_contour
        }
    
    def analyze_speaking_rate(self, audio):
        """分析语速"""
        # 使用过零率分析
        zero_crossings = librosa.zero_crossings(audio)
        speaking_rate = np.mean(zero_crossings)
        
        # 估算每秒音节数
        syllables_per_second = speaking_rate * self.sample_rate / 1000
        
        return {
            'zero_crossing_rate': float(speaking_rate),
            'syllables_per_second': float(syllables_per_second),
            'words_per_minute': float(syllables_per_second * 60 / 4)  # 估算
        }
    
    def detect_pauses(self, audio, silence_threshold=0.01, min_pause_duration=0.3):
        """检测停顿"""
        # 计算短时能量
        frame_length = 2048
        hop_length = 512
        energy = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)
        energy = energy.flatten()
        
        # 检测静音段
        silence_frames = energy < silence_threshold
        silence_frames = silence_frames.astype(int)
        
        # 找到停顿
        pauses = []
        in_pause = False
        pause_start = 0
        
        frame_duration = hop_length / self.sample_rate
        
        for i, is_silent in enumerate(silence_frames):
            if is_silent and not in_pause:
                # 开始停顿
                pause_start = i * frame_duration
                in_pause = True
            elif not is_silent and in_pause:
                # 结束停顿
                pause_end = i * frame_duration
                duration = pause_end - pause_start
                
                if duration >= min_pause_duration:
                    pauses.append({
                        'start': float(pause_start),
                        'end': float(pause_end),
                        'duration': float(duration)
                    })
                
                in_pause = False
        
        return pauses
    
    def analyze_emotion(self, audio):
        """分析情感（基础版本）"""
        # 计算音频特征
        energy = self.analyze_energy(audio)
        pitch = self.analyze_pitch(audio)
        
        # 基于音调变化和能量推断情感
        pitch_variation = pitch['std']
        energy_level = energy['mean']
        
        if energy_level > 0.05 and pitch_variation > 50:
            emotion = "excited"
        elif energy_level > 0.03 and pitch_variation > 30:
            emotion = "positive"
        elif energy_level < 0.01 and pitch_variation < 20:
            emotion = "calm"
        elif energy_level > 0.04 and pitch_variation < 25:
            emotion = "serious"
        else:
            emotion = "neutral"
        
        return {
            'emotion': emotion,
            'pitch_variation': pitch_variation,
            'energy_level': energy_level
        }
    
    def comprehensive_analysis(self, audio_path):
        """综合音频分析"""
        print("正在分析音频...")
        
        audio, sr = self.processor.load_audio(audio_path)
        
        # 音调分析
        pitch_info = self.analyze_pitch(audio)
        print(f"  音调: {pitch_info['mean']:.2f} ± {pitch_info['std']:.2f} Hz")
        
        # 能量分析
        energy_info = self.analyze_energy(audio)
        print(f"  能量: {energy_info['mean']:.4f} ± {energy_info['std']:.4f}")
        
        # 语速分析
        rate_info = self.analyze_speaking_rate(audio)
        print(f"  语速: {rate_info['words_per_minute']:.1f} 词/分钟")
        
        # 停顿分析
        pauses = self.detect_pauses(audio)
        print(f"  停顿: {len(pauses)} 个")
        
        # 情感分析
        emotion_info = self.analyze_emotion(audio)
        print(f"  情感: {emotion_info['emotion']}")
        
        return {
            'pitch': pitch_info,
            'energy': energy_info,
            'speaking_rate': rate_info,
            'pauses': pauses,
            'emotion': emotion_info,
            'duration': len(audio) / sr
        }


class VADProcessor:
    """语音活动检测处理器"""
    
    def __init__(self, threshold=0.01, min_speech_duration=0.3, min_silence_duration=0.5):
        self.threshold = threshold
        self.min_speech_duration = min_speech_duration
        self.min_silence_duration = min_silence_duration
        self.sample_rate = 24000
    
    def segment_audio(self, audio_path):
        """将音频分割为语音段和静音段"""
        analyzer = AudioAnalyzer(self.sample_rate)
        audio, sr = analyzer.processor.load_audio(audio_path)
        
        # 检测停顿
        pauses = analyzer.detect_pauses(audio, self.threshold, self.min_silence_duration)
        
        # 构建段
        segments = []
        current_time = 0.0
        
        for pause in pauses:
            # 语音段
            if pause['start'] - current_time >= self.min_speech_duration:
                segments.append({
                    'start': current_time,
                    'end': pause['start'],
                    'type': 'speech',
                    'duration': pause['start'] - current_time
                })
            
            # 静音段
            segments.append({
                'start': pause['start'],
                'end': pause['end'],
                'type': 'silence',
                'duration': pause['duration']
            })
            
            current_time = pause['end']
        
        # 添加最后的语音段
        audio_duration = len(audio) / sr
        if audio_duration - current_time >= self.min_speech_duration:
            segments.append({
                'start': current_time,
                'end': audio_duration,
                'type': 'speech',
                'duration': audio_duration - current_time
            })
        
        return segments


if __name__ == "__main__":
    analyzer = AudioAnalyzer()
    result = analyzer.comprehensive_analysis("test_audio.wav")
    print("\n分析完成!")
