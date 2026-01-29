#!/usr/bin/env python3
"""
视频处理工具集 - 不依赖OpenCV的简化版本
使用subprocess调用FFmpeg
"""

import subprocess
import json
from pathlib import Path


class FFmpegProcessor:
    """FFmpeg处理器"""
    
    @staticmethod
    def extract_audio_from_video(video_path, output_audio_path, sample_rate=24000):
        """从视频中提取音频"""
        cmd = [
            'ffmpeg',
            '-i', str(video_path),
            '-vn',
            '-ar', str(sample_rate),
            '-ac', '1',
            '-y',
            str(output_audio_path)
        ]
        
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            print(f"✓ 音频已提取: {output_audio_path}")
            return True
        except subprocess.CalledProcessError as e:
            print(f"✗ 音频提取失败: {e.stderr}")
            return False
    
    @staticmethod
    def merge_audio_to_video(video_path, audio_path, output_path):
        """合并音频和视频"""
        cmd = [
            'ffmpeg',
            '-i', str(video_path),
            '-i', str(audio_path),
            '-c:v', 'copy',
            '-c:a', 'aac',
            '-map', '0:v:0',
            '-map', '1:a:0',
            '-shortest',
            '-y',
            str(output_path)
        ]
        
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            print(f"✓ 音频和视频已合并: {output_path}")
            return True
        except subprocess.CalledProcessError as e:
            print(f"✗ 合并失败: {e.stderr}")
            return False
    
    @staticmethod
    def embed_subtitles(video_path, subtitle_path, output_path, subtitle_style=None):
        """嵌入中英双语字幕到视频"""
        import subprocess
        from pathlib import Path
        
        subtitle_path_str = str(subtitle_path)
        escaped_subtitle_path = subtitle_path_str.replace(':', '\\:').replace("'", "\\'")
        
        force_style = (
            "FontName=SF Pro Display,"
            "FontSize=24,"
            "PrimaryColour=&H00FFFFFF,"
            "OutlineColour=&H40000000,"
            "BackColour=&H80000000,"
            "BorderStyle=3,"
            "Outline=2,"
            "Shadow=1,"
            "MarginV=80,"
            "MarginL=20,"
            "MarginR=20,"
            "Alignment=2,"
            "LineSpacing=8"
        )
        
        cmd = [
            'ffmpeg',
            '-i', str(video_path),
            '-vf', f"subtitles='{escaped_subtitle_path}':force_style='{force_style}'",
            '-c:a', 'copy',
            '-y',
            str(output_path)
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0:
                print(f"✓ 字幕已嵌入: {output_path}")
                return True
            else:
                print(f"✗ 字幕嵌入失败: {result.stderr}")
                return False
        except Exception as e:
            print(f"✗ 字幕嵌入失败: {e}")
            return False
    
    @staticmethod
    def get_video_info(video_path):
        """获取视频信息"""
        cmd = [
            'ffprobe',
            '-v', 'error',
            '-show_entries', 'stream=width,height,r_frame_rate,duration',
            '-of', 'json',
            str(video_path)
        ]
        
        try:
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            info = json.loads(result.stdout)
            
            # 提取信息
            video_stream = info.get('streams', [{}])[0]
            
            return {
                'fps': eval(video_stream.get('r_frame_rate', '30')),
                'width': video_stream.get('width', 1920),
                'height': video_stream.get('height', 1080),
                'duration': float(info.get('format', {}).get('duration', 0))
            }
        except Exception as e:
            print(f"✗ 获取视频信息失败: {e}")
            return None
    
    @staticmethod
    def get_video_duration(video_path):
        """获取视频时长"""
        cmd = [
            'ffprobe',
            '-v', 'error',
            '-show_entries', 'format=duration',
            '-of', 'json',
            str(video_path)
        ]
        
        try:
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            info = json.loads(result.stdout)
            duration = float(info.get('format', {}).get('duration', 0))
            return duration
        except Exception as e:
            print(f"✗ 获取时长失败: {e}")
            return 0.0


if __name__ == "__main__":
    processor = FFmpegProcessor()
    
    print("FFmpeg视频处理工具")
    print("="*50)
