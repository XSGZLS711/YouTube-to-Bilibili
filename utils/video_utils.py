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
    def merge_audio_to_video(video_path, audio_path, output_path, bg_audio_path=None, keep_background=True, bg_volume=0.3):
        """合并音频和视频，支持混音"""
        bg_src = bg_audio_path if bg_audio_path else video_path
        if keep_background:
            # 混音逻辑：背景音(bg_volume) + 新配音(1.0)
            filter_complex = (
                f"[2:a]volume={bg_volume}[bg];"
                f"[1:a]volume=1.0[voice];"
                f"[bg][voice]amix=inputs=2:duration=first:dropout_transition=2[a]"
            )
            cmd = [
                'ffmpeg',
                '-i', str(video_path),
                '-i', str(audio_path),
                '-i', str(bg_src),
                '-filter_complex', filter_complex,
                '-map', '0:v:0',
                '-map', '[a]',
                '-c:v', 'copy',
                '-c:a', 'aac',
                '-y',
                str(output_path)
            ]
        else:
            cmd = [
                'ffmpeg',
                '-i', str(video_path),
                '-i', str(audio_path),
                '-c:v', 'copy',
                '-c:a', 'aac',
                '-map', '0:v:0',
                '-map', '1:a:0',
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
    def embed_subtitles(video_path, subtitle_path, output_path):
        """嵌入 SRT 字幕到视频 - 使用临时文件避开路径转义问题"""
        import subprocess
        import shutil
        import os
        from pathlib import Path
        import time
        
        subtitle_path_str = str(subtitle_path)
        # 终极方案：将字幕文件拷贝到当前工作目录，使用极简文件名
        tmp_name = f"tmp_{int(time.time())}.srt"
        tmp_path = Path.cwd() / tmp_name
        
        try:
            shutil.copy2(subtitle_path_str, str(tmp_path))
            
            # 基础样式
            force_style = (
                "FontName=Arial,"
                "FontSize=18,"
                "PrimaryColour=&H00FFFFFF,"
                "OutlineColour=&H00000000,"
                "BorderStyle=1,"
                "Outline=1,"
                "Shadow=1,"
                "MarginV=40,"
                "Alignment=2"
            )
            
            cmd = [
                'ffmpeg',
                '-i', str(video_path),
                '-vf', f"subtitles={tmp_name}:force_style='{force_style}'",
                '-c:a', 'copy',
                '-y',
                str(output_path)
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0:
                print(f"✓ 字幕已嵌入: {output_path}")
                return True
            else:
                print(f"✗ 字幕嵌入失败: {result.stderr}")
                return False
        except Exception as e:
            print(f"✗ 字幕处理异常: {e}")
            return False
        finally:
            if tmp_path.exists():
                os.remove(tmp_path)
    
    @staticmethod
    def get_duration(video_path):
        """获取视频时长"""
        cmd = [
            'ffprobe',
            '-v', 'error',
            '-show_entries', 'format=duration',
            '-of', 'json',
            str(video_path)
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True)
            info = json.loads(result.stdout)
            return float(info.get('format', {}).get('duration', 0))
        except Exception as e:
            print(f"✗ 获取时长失败: {e}")
            return 0.0
