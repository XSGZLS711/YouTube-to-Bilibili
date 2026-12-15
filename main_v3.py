#!/usr/bin/env python3
"""
YouTube to Bilibili AI Translator - 主流水线 v3.0
完整整合：下载→转录→翻译(LLM)→语音克隆→人声分离→合成
"""

import os
import sys
import json
import time
import shutil
import subprocess
from pathlib import Path
from typing import List, Dict, Any

sys.path.insert(0, str(Path(__file__).parent))

from config import (
    PathConfig,
    PerformanceConfig,
    TranslationConfig,
    setup_directories,
    print_config
)
from utils.logging_utils import Logger, setup_logger
from utils.device_utils import DeviceManager
from utils.video_utils import FFmpegProcessor
from utils.translate_utils import get_translator

class YouTubeToBilibiliPipeline:
    """YouTube到Bilibili的完整流水线"""
    
    def __init__(self, config=None):
        self.config = config or {}
        self.logger = setup_logger("YouTubeToBilibili", "INFO")
        self.device_manager = DeviceManager()
        self.device = self.device_manager.get_device()
        self.start_time = 0.0
    
    def step_download_video(self, youtube_url: str) -> bool:
        """步骤1：下载YouTube视频"""
        self.logger.section("步骤1: 下载YouTube视频")
        import yt_dlp
        
        ydl_opts = {
            'format': 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best',
            'outtmpl': str(PathConfig.INPUT_VIDEO.parent / 'input.%(ext)s'),
            'writethumbnail': True, # 下载封面
            'quiet': False,
            'no_warnings': False,
            'nocheckcertificate': True,
            'ignoreerrors': False,
            'extractor_args': {'youtube': {'player_client': ['android', 'ios']}},
        }
        
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([youtube_url])
            
            if PathConfig.INPUT_VIDEO.exists():
                self.logger.success(f"视频已下载: {PathConfig.INPUT_VIDEO}")
                return True
            self.logger.error("视频文件未找到")
            return False
        except Exception as e:
            self.logger.error(f"下载失败: {e}")
            return False
    
    def step_extract_audio(self) -> Path:
        """步骤2：提取音频与人声分离"""
        self.logger.section("步骤2: 提取音频与人声分离")
        from utils.audio_utils import AudioProcessor
        processor = AudioProcessor(sample_rate=24000)
        
        temp_audio = PathConfig.CACHE_DIR / "temp_audio.wav"
        temp_audio.parent.mkdir(parents=True, exist_ok=True)
        
        duration = processor.get_duration(PathConfig.INPUT_VIDEO)
        self.logger.info(f"视频时长: {duration:.2f}s")
        
        processor.extract_segment(PathConfig.INPUT_VIDEO, temp_audio, 0.0, duration)
        
        # 人声分离 (Demucs)
        self.logger.info("正在执行人声分离以提取背景音...")
        separate_dir = PathConfig.CACHE_DIR / "separated"
        separate_dir.mkdir(parents=True, exist_ok=True)
        
        cmd = [
            sys.executable, "-m", "demucs.separate",
            "-n", "htdemucs",
            "--two-stems", "vocals",
            "-o", str(separate_dir),
            str(temp_audio)
        ]
        
        try:
            subprocess.run(cmd, check=True)
            no_vocals_path = separate_dir / "htdemucs" / "temp_audio" / "no_vocals.wav"
            if no_vocals_path.exists():
                shutil.copy(no_vocals_path, PathConfig.BACKGROUND_AUDIO)
                self.logger.success(f"背景音已提取: {PathConfig.BACKGROUND_AUDIO}")
            else:
                shutil.copy(temp_audio, PathConfig.BACKGROUND_AUDIO)
        except Exception as e:
            self.logger.error(f"人声分离失败: {e}")
            shutil.copy(temp_audio, PathConfig.BACKGROUND_AUDIO)
            
        return temp_audio
    
    def step_transcribe(self, audio_path: Path) -> List[Dict[str, Any]]:
        """步骤3：转录音频"""
        self.logger.section("步骤3: 转录音频")
        import whisper
        import torch
        
        device_str = "cpu" if sys.platform == "darwin" else self.device.type
        model = whisper.load_model("base", device=device_str)
        
        result: Any = model.transcribe(str(audio_path), language="en", word_timestamps=True, fp16=False)
        
        transcript = []
        segments = result.get('segments', [])
        for seg in segments:
            segment_data = {
                'id': seg.get('id', 0),
                'start': float(seg.get('start', 0.0)),
                'end': float(seg.get('end', 0.0)),
                'text': seg.get('text', "").strip(),
                'words': []
            }
            if 'words' in seg:
                for w in seg.get('words', []):
                    segment_data['words'].append({
                        'word': w.get('word', "").strip(),
                        'start': float(w.get('start', 0.0)),
                        'end': float(w.get('end', 0.0))
                    })
            transcript.append(segment_data)
        
        with open(PathConfig.TRANSCRIPT_OUTPUT, 'w', encoding='utf-8') as f:
            json.dump({'segments': transcript}, f, ensure_ascii=False, indent=2)
            
        return transcript
    
    def step_translate(self, transcript: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """步骤4：翻译文本"""
        self.logger.section("步骤4: 翻译文本")
        trans_config = {
            'engine': TranslationConfig.TRANSLATION_ENGINE,
            'api_key': TranslationConfig.LLM_API_KEY,
            'base_url': TranslationConfig.LLM_BASE_URL,
            'model': TranslationConfig.LLM_MODEL
        }
        translator = get_translator(trans_config)
        
        if trans_config['engine'] == 'llm':
            translations = translator.translate_batch(transcript)
        else:
            translations = [translator.translate(s['text']) for s in transcript]
            
        translated_segments = []
        for i, segment in enumerate(transcript):
            translated_segments.append({
                'id': segment['id'],
                'start': segment['start'],
                'end': segment['end'],
                'original_text': segment['text'],
                'translated_text': translations[i] if i < len(translations) else segment['text']
            })
            
        with open(PathConfig.TRANSLATION_OUTPUT, 'w', encoding='utf-8') as f:
            json.dump({'translated_segments': translated_segments}, f, ensure_ascii=False, indent=2)
            
        return translated_segments
    
    def step_voice_clone(self, translated_segments: List[Dict[str, Any]], video_path: Path) -> Path:
        """步骤5：语音克隆（防截断优化）"""
        self.logger.section("步骤5: 语音克隆")
        import torch
        import numpy as np
        import pyrubberband as pyrb
        import soundfile as sf
        from TTS.api import TTS
        
        original_load = torch.load
        torch.load = lambda *a, **k: original_load(*a, **{**k, 'weights_only': False})
        try:
            tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cpu")
        finally:
            torch.load = original_load
            
        # 纯人声参考音频路径 (Demucs 输出)
        vocals_path = PathConfig.CACHE_DIR / "separated" / "htdemucs" / "temp_audio" / "vocals.wav"
        if not vocals_path.exists():
            self.logger.warning("未找到纯人声轨道，将使用原始音频(含背景音)作为参考")
            vocals_path = PathConfig.CACHE_DIR / "temp_audio.wav"
            
        sample_rate = 24000
        all_audio = []
        
        # 临时片段参考音频路径
        temp_seg_ref = PathConfig.CACHE_DIR / "temp_seg_ref.wav"

        # 进度条与日志控制
        try:
            from tqdm import tqdm
            # 自定义进度条格式
            pbar = tqdm(total=len(translated_segments), unit="句", bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]")
            iterator = enumerate(translated_segments)
        except ImportError:
            self.logger.warning("未安装 tqdm，将使用普通日志模式")
            pbar = None
            iterator = enumerate(translated_segments)

        # 抑制底层警告
        import warnings
        import contextlib
        warnings.filterwarnings("ignore")

        # 定义静默上下文管理器 (用于屏蔽 TTS 的 C++ 级日志)
        @contextlib.contextmanager
        def suppress_stdout_stderr():
            """A context manager that redirects stdout and stderr to devnull"""
            with open(os.devnull, 'w') as fnull:
                with contextlib.redirect_stderr(fnull) as err, contextlib.redirect_stdout(fnull) as out:
                    yield (err, out)

        # 记录上一次成功的动态参考音频，用于短句回退
        last_valid_ref = str(vocals_path)

        for i, segment in iterator:
            text = segment['translated_text']
            start_time = float(segment['start'])
            end_time = float(segment['end'])
            
            # 更新进度条描述
            if pbar:
                pbar.set_description(f"[语音克隆] 处理片段 {i+1}")
            
            # === 贪婪时间轴策略 ===
            # 计算这一句的"最大可用结束时间"
            if i < len(translated_segments) - 1:
                next_start = float(translated_segments[i+1]['start'])
                max_end_time = max(end_time, next_start - 0.05) # 留极小缝隙防止粘连
            else:
                max_end_time = end_time + 1.0 
            
            target_dur = max_end_time - start_time
            
            # 给文字末尾增加标点和空格，防止截断
            if text and text[-1] not in ['。', '！', '？']:
                text += "。"
            text += " "
            
            # === 纯净动态参考音频策略 (Aggressive Strict Mode) ===
            # 1. 严格截取: 不仅不扩展，反而向内收缩 0.1s，确保不切到前后的人
            # 2. 智能回退: 如果切出来太短，就用"上一个成功的人声" (通常短句是同一个人说的)
            current_ref_wav = last_valid_ref # 默认使用上一个有效的
            
            try:
                # 向内收缩 0.1s 防溢出
                ref_start = start_time + 0.1
                ref_end = end_time - 0.1
                ref_dur = ref_end - ref_start
                
                # 要求至少有 0.5s 才尝试提取新参考
                if ref_dur >= 0.5: 
                    subprocess.run([
                        "ffmpeg", "-i", str(vocals_path), 
                        "-ss", str(ref_start), "-t", str(ref_dur), 
                        "-ar", "24000", "-ac", "1", "-y", str(temp_seg_ref),
                        "-loglevel", "quiet" # 禁止 ffmpeg 输出
                    ], check=True, capture_output=True)
                    current_ref_wav = str(temp_seg_ref)
                    last_valid_ref = current_ref_wav # 更新缓存
            except Exception:
                pass 

            # 语速设置：1.0 (最自然)
            tts_speed = 1.0

            try:
                # 强力静默 TTS 输出
                # 注意：如果 TTS 库直接写 fd 1/2，这个 redirect 可能抓不住
                # 但对于大多数 Python 封装库足够了
                with suppress_stdout_stderr():
                    wav = tts.tts(
                        text=text.strip(), 
                        speaker_wav=current_ref_wav, 
                        language="zh-cn",
                        speed=tts_speed 
                    )
            except Exception as e:
                # 只有严重错误才打印，否则静默填充
                # if not pbar: self.logger.error(f"TTS失败: {e}")
                wav = [0.0] * int(target_dur * sample_rate)

            wav = np.array(wav, dtype=np.float32)
            
            # === 智能对齐策略 ===
            current_dur = len(wav) / sample_rate
            
            # 如果生成得太长(超过了下一句开始的时间)，必须压缩
            if current_dur > target_dur:
                ratio = current_dur / target_dur
                effective_ratio = min(2.5, ratio)
                try:
                    wav = pyrb.time_stretch(wav, sample_rate, effective_ratio)
                except: pass
            
            # 绝对定位
            expected_start = int(start_time * sample_rate)
            current_pos = sum(len(a) for a in all_audio)
            
            if expected_start > current_pos:
                all_audio.append(np.zeros(expected_start - current_pos, dtype=np.float32))
            
            all_audio.append(wav)
            
            # 更新进度条
            if pbar: pbar.update(1)
            
        if pbar: pbar.close()
            
        final_wav = np.concatenate(all_audio)
        sf.write(str(PathConfig.CLONED_AUDIO), final_wav, sample_rate)
        return PathConfig.CLONED_AUDIO
    
    def step_generate_subtitles(self, translated_segments: List[Dict[str, Any]]) -> Path:
        """步骤6：生成 SRT 字幕"""
        self.logger.section("步骤6: 生成字幕")
        def to_srt_time(sec):
            h, m, s = int(sec//3600), int((sec%3600)//60), sec%60
            return f"{h:02d}:{m:02d}:{int(s):02d},{int((s%1)*1000):03d}"
            
        srt_lines = []
        for i, seg in enumerate(translated_segments, 1):
            srt_lines.append(f"{i}\n{to_srt_time(seg['start'])} --> {to_srt_time(seg['end'])}\n{seg['original_text']}\n{seg['translated_text']}\n\n")
            
        with open(PathConfig.SUBTITLE_OUTPUT, 'w', encoding='utf-8') as f:
            f.writelines(srt_lines)
        return PathConfig.SUBTITLE_OUTPUT

    def step_compose_video(self, video_path: Path, audio_path: Path, subtitle_path: Path) -> Path:
        """步骤7：合成视频"""
        self.logger.section("步骤7: 合成视频")
        processor = FFmpegProcessor()
        temp_video = PathConfig.CACHE_DIR / "temp_with_audio.mp4"
        
        success = processor.merge_audio_to_video(
            video_path, audio_path, temp_video,
            bg_audio_path=PathConfig.BACKGROUND_AUDIO,
            keep_background=True, bg_volume=0.1
        )
        if not success: return video_path
        
        processor.embed_subtitles(temp_video, subtitle_path, PathConfig.FINAL_VIDEO)
        return PathConfig.FINAL_VIDEO

    def run_pipeline(self, youtube_url: str):
        self.start_time = time.time()
        setup_directories()
        
        # === 强制全量清理 ===
        # 只要运行，就清理所有旧的中间文件，确保处理的是新视频
        self.logger.info("正在清理旧的缓存文件，确保新视频从头开始处理...")
        
        files_to_clean = [
            PathConfig.INPUT_VIDEO,           # 旧视频文件
            PathConfig.TRANSCRIPT_OUTPUT,     # 旧转录
            PathConfig.TRANSLATION_OUTPUT,    # 旧翻译
            PathConfig.CACHE_DIR / "temp_audio.wav", # 旧音频
            PathConfig.BACKGROUND_AUDIO,      # 旧背景音
            PathConfig.CLONED_AUDIO,          # 旧配音
            PathConfig.SUBTITLE_OUTPUT,       # 旧字幕
            PathConfig.FINAL_VIDEO            # 旧产物
        ]
        
        for f in files_to_clean:
            if f.exists():
                try:
                    os.remove(f)
                except Exception: pass
                
        # 同时也清理分离的人声目录
        separated_dir = PathConfig.CACHE_DIR / "separated"
        if separated_dir.exists():
            shutil.rmtree(separated_dir, ignore_errors=True)
        
        # 步骤1: 下载
        if not self.step_download_video(youtube_url): return
        
        # 步骤2: 提取音频
        temp_audio = self.step_extract_audio() 
        
        # 步骤3,4: 转录/翻译
        transcript = self.step_transcribe(temp_audio)
        translated = self.step_translate(transcript)
        
        # 步骤5: 语音克隆
        cloned_audio = self.step_voice_clone(translated, PathConfig.INPUT_VIDEO)
        
        # 步骤6: 生成字幕
        subtitle_path = self.step_generate_subtitles(translated)
        
        # 合成最终视频 (使用原始视频和克隆音频)
        final_video_path = self.step_compose_video(PathConfig.INPUT_VIDEO, cloned_audio, subtitle_path)
        self.logger.success(f"处理完成! 耗时: {time.time()-self.start_time:.1f}s")
        
        # 步骤8: 自动上传 Bilibili
        self.step_upload_bilibili(transcript, final_video_path)

    def step_upload_bilibili(self, transcript: List[Dict[str, Any]], video_path: Path):
        """步骤8: 生成元数据并上传 B站"""
        self.logger.section("步骤8: 上传 Bilibili")
        
        # 1. 检查凭证
        cred_path = PathConfig.PROJECT_ROOT / "data" / "auth" / "bilibili_cookies.json"
        if not cred_path.exists():
            self.logger.warning("未找到 B站 登录凭证，跳过上传。")
            self.logger.info("请运行 python tools/bilibili_auth.py 进行扫码登录。")
            return

        # 2. 生成元数据
        self.logger.info("正在利用 DeepSeek 生成爆款标题和简介...")
        
        # 初始化翻译器以借用其 LLM 能力
        trans_config = {
            'engine': TranslationConfig.TRANSLATION_ENGINE,
            'api_key': TranslationConfig.LLM_API_KEY,
            'base_url': TranslationConfig.LLM_BASE_URL,
            'model': TranslationConfig.LLM_MODEL
        }
        translator = get_translator(trans_config)
        
        # 如果是 LLMTranslator，则调用 generate_metadata
        if hasattr(translator, 'generate_metadata'):
            metadata = translator.generate_metadata(transcript)
        else:
            metadata = {
                "title": "国外优质视频搬运 (AI配音)",
                "desc": "本视频由 AI 自动转译生成。",
                "tags": ["AI", "搬运", "科技"]
            }
            
        self.logger.info(f"生成的标题: {metadata.get('title')}")
        self.logger.info(f"生成的标签: {metadata.get('tags')}")
        
        # 3. 执行上传
        from utils.bilibili_uploader import upload_sync
        
        # 查找封面文件 (input.jpg 或 input.webp)
        cover_path = PathConfig.INPUT_VIDEO.parent / "input.jpg"
        if not cover_path.exists():
            cover_path = PathConfig.INPUT_VIDEO.parent / "input.webp"
            
        try:
            upload_sync(
                credential_path=cred_path,
                video_path=video_path,
                cover_path=cover_path,
                title=metadata.get('title', "AI Video"),
                desc=metadata.get('desc', "Generated by AI"),
                tags=metadata.get('tags', ["AI", "Tech"])
            )
            self.logger.success("B站 上传任务执行完毕！")
        except Exception as e:
            self.logger.error(f"上传失败: {e}")

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', '-u', required=True)
    args = parser.parse_args()
    pipeline = YouTubeToBilibiliPipeline()
    pipeline.run_pipeline(args.url)

if __name__ == "__main__":
    main()
