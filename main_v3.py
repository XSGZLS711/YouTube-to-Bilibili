#!/usr/bin/env python3
"""
YouTube to Bilibili AI Translator - 主流水线 v3.0
完整整合：下载→转录→翻译→语音克隆→唇同步→双语字幕→合成
"""

import os
import sys
import json
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import (
    PathConfig,
    PerformanceConfig,
    setup_directories,
    print_config
)
from utils.logging_utils import Logger, setup_logger
from utils.device_utils import DeviceManager
from utils.video_utils import FFmpegProcessor


class YouTubeToBilibiliPipeline:
    """YouTube到Bilibili的完整流水线"""
    
    def __init__(self, config=None):
        self.config = config or {}
        self.logger = setup_logger(
            "YouTubeToBilibili",
            "INFO"
        )
        
        self.device_manager = DeviceManager()
        self.device = self.device_manager.get_device()
        
        self.start_time = None
    
    def step_download_video(self, youtube_url):
        """步骤1：下载YouTube视频"""
        self.logger.section("步骤1: 下载YouTube视频")
        
        import yt_dlp
        
        ydl_opts = {
            'format': 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best',
            'outtmpl': str(PathConfig.INPUT_VIDEO.parent / 'input.%(ext)s'),
            'quiet': True,
            'no_warnings': True
        }
        
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([youtube_url])
            
            if PathConfig.INPUT_VIDEO.exists():
                self.logger.success(f"视频已下载: {PathConfig.INPUT_VIDEO}")
                return True
            else:
                self.logger.error("视频文件未找到")
                return False
                
        except Exception as e:
            self.logger.error(f"下载失败: {e}")
            return False
    
    def step_extract_audio(self):
        """步骤2：提取音频"""
        self.logger.section("步骤2: 提取音频")
        
        from utils.audio_utils import AudioProcessor
        
        processor = AudioProcessor(sample_rate=24000)
        
        temp_audio = PathConfig.PROJECT_ROOT / ".cache" / "temp_audio.wav"
        temp_audio.parent.mkdir(parents=True, exist_ok=True)
        
        processor.extract_segment(
            PathConfig.INPUT_VIDEO,
            temp_audio,
            0.0,
            processor.get_duration(PathConfig.INPUT_VIDEO)
        )
        
        self.logger.success(f"音频已提取: {temp_audio}")
        return temp_audio
    
    def step_transcribe(self, audio_path):
        """步骤3：转录音频（Whisper词级时间戳）"""
        self.logger.section("步骤3: 转录音频（Whisper词级时间戳）")
        
        import whisper
        
        device_str = self.device.type
        self.logger.info(f"设备: {device_str}")
        self.logger.info("正在加载Whisper模型...")
        
        model = whisper.load_model("large-v3", device=device_str)
        
        from utils.audio_utils import AudioProcessor
        processor = AudioProcessor(sample_rate=16000)
        audio, sr = processor.load_audio(audio_path, sr=16000)
        
        self.logger.info("正在转录...")
        self.logger.info(f"音频时长: {len(audio)/16000:.1f}秒")
        
        result = model.transcribe(
            audio,
            language="en",
            word_timestamps=True,
            fp16=(device_str == "cuda")
        )
        
        self.logger.info("处理转录结果...")
        transcript = []
        segment_count = 0
        
        for seg in result['segments']:
            segment_count += 1
            if segment_count % 10 == 0:
                self.logger.info(f"已处理 {segment_count} 个片段...")
            segment_data = {
                'id': segment_count,
                'start': float(seg['start']),
                'end': float(seg['end']),
                'text': seg['text'].strip(),
                'words': []
            }
            
            if 'words' in seg and seg['words']:
                for word in seg['words']:
                    segment_data['words'].append({
                        'word': word['word'].strip(),
                        'start': float(word['start']),
                        'end': float(word['end'])
                    })
            
            transcript.append(segment_data)
        
        total_duration = len(audio) / 16000
        output_data = {
            'metadata': {
                'language': 'en',
                'duration': total_duration,
                'word_timestamps': True
            },
            'segments': transcript
        }
        
        PathConfig.TRANSCRIPT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        with open(PathConfig.TRANSCRIPT_OUTPUT, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        
        self.logger.success(f"转录结果已保存: {PathConfig.TRANSCRIPT_OUTPUT}")
        return transcript
    
    def step_translate(self, transcript):
        """步骤4：翻译（上下文感知）"""
        self.logger.section("步骤4: 翻译文本（上下文感知）")
        
        from googletrans import Translator
        import asyncio
        
        translator = Translator()
        translated_segments = []
        
        async def translate_text(text):
            """异步翻译文本"""
            try:
                result = await translator.translate(
                    text,
                    src='en',
                    dest='zh-cn'
                )
                return result.text if result else text
            except Exception as e:
                self.logger.warning(f"翻译失败: {e}")
                return text
        
        async def process_segment(segment):
            """处理单个片段"""
            original_text = segment['text']
            translated_text = await translate_text(original_text)
            
            translated_words = []
            words = segment.get('words', [])
            if words:
                total_duration = words[-1]['end'] - words[0]['start']
                chinese_chars = list(translated_text)
                duration_per_char = total_duration / len(chinese_chars) if chinese_chars else 0
                
                for i, char in enumerate(chinese_chars):
                    start_time = words[0]['start'] + i * duration_per_char
                    end_time = start_time + duration_per_char
                    translated_words.append({
                        'word': char,
                        'start': start_time,
                        'end': end_time
                    })
            
            return {
                'id': segment['id'],
                'start': segment['start'],
                'end': segment['end'],
                'original_text': original_text,
                'translated_text': translated_text,
                'words': translated_words
            }
        
        async def process_all():
            """处理所有片段"""
            tasks = [process_segment(seg) for seg in transcript]
            return await asyncio.gather(*tasks)
        
        translated_segments = asyncio.run(process_all())
        
        output_data = {
            'metadata': {
                'source_language': 'en',
                'target_language': 'zh-CN',
                'word_alignment': True
            },
            'translated_segments': translated_segments
        }
        
        PathConfig.TRANSLATION_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        with open(PathConfig.TRANSLATION_OUTPUT, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        
        self.logger.success(f"翻译结果已保存: {PathConfig.TRANSLATION_OUTPUT}")
        return translated_segments
    
    def step_voice_clone(self, translated_segments, video_path):
        """步骤5：语音克隆（XTTS-v2）+ 轻微语速调整 + 自然节奏"""
        self.logger.section("步骤5: 语音克隆（XTTS-v2）+ 语速调整")

        try:
            from TTS.api import TTS
            import numpy as np

            self.logger.info("正在加载XTTS-v2模型...")
            tts_device = "cpu" if self.device.type == "mps" else self.device.type
            self.logger.info(f"TTS 使用设备: {tts_device}")
            tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(tts_device)
            self.logger.success("模型加载完成")

            # 计算原始视频总时长
            original_duration = translated_segments[-1]['end'] - translated_segments[0]['start']
            self.logger.info(f"原始视频时长: {original_duration:.2f}秒")

            # 提取说话者参考
            self.logger.info("提取说话者参考音频...")
            speaker_ref_path = PathConfig.VOICE_CLONING_DIR / "output" / "speaker_reference.wav"

            from utils.audio_utils import AudioProcessor
            processor = AudioProcessor(sample_rate=24000)
            processor.extract_segment(
                video_path,
                speaker_ref_path,
                0.0,
                min(15.0, processor.get_duration(video_path))
            )

            # 逐段生成语音
            self.logger.info("正在逐段生成克隆语音...")

            all_audio = []
            sample_rate = 24000
            import pyrubberband as pyrb

            for i, segment in enumerate(translated_segments):
                text = segment['translated_text']
                start_time = segment['start']
                end_time = segment['end']
                target_duration = end_time - start_time

                self.logger.info(f"  段 {i+1}/{len(translated_segments)}: {start_time:.2f}s - {end_time:.2f}s (目标: {target_duration:.2f}s)")

                audio_chunk = tts.tts(
                    text=text,
                    speaker_wav=str(speaker_ref_path),
                    language="zh-cn",
                    temperature=0.7
                )

                # 确保是 numpy 数组
                if hasattr(audio_chunk, 'cpu'):
                    audio_chunk = audio_chunk.cpu().numpy()
                elif isinstance(audio_chunk, list):
                    audio_chunk = np.array(audio_chunk, dtype=np.float32)

                current_duration = len(audio_chunk) / sample_rate

                # 仅当语速差异超过30%时才轻微调整
                speed_ratio = current_duration / target_duration if target_duration > 0 else 1.0
                
                if speed_ratio > 1.3:
                    # 轻微减速，最大减速到1.3倍
                    adjusted_ratio = min(speed_ratio, 1.3)
                    self.logger.info(f"    语速差异 {speed_ratio:.2f}x，减速至 {adjusted_ratio:.2f}x")
                    audio_chunk = pyrb.time_stretch(audio_chunk, sample_rate, adjusted_ratio)
                elif speed_ratio < 0.7:
                    # 语速太慢，轻微加速
                    adjusted_ratio = max(speed_ratio, 0.85)
                    self.logger.info(f"    语速差异 {speed_ratio:.2f}x，加速至 {adjusted_ratio:.2f}x")
                    audio_chunk = pyrb.time_stretch(audio_chunk, sample_rate, adjusted_ratio)
                else:
                    self.logger.info(f"    语速自然: {current_duration:.2f}s")

                all_audio.append(audio_chunk)

                # 间隔处添加静音
                if i < len(translated_segments) - 1:
                    next_start = translated_segments[i+1]['start']
                    gap_duration = next_start - end_time
                    if gap_duration > 0.02:
                        silence = np.zeros(int(gap_duration * sample_rate), dtype=np.float32)
                        all_audio.append(silence)

            # 合并所有音频
            final_audio = np.concatenate(all_audio)
            actual_duration = len(final_audio) / sample_rate

            # 整体时长调整（如果差异不大，使用整体stretch）
            duration_diff = actual_duration / original_duration if original_duration > 0 else 1.0
            
            if 1.05 < duration_diff < 1.5:
                self.logger.info(f"整体语速调整: {duration_diff:.2f}x")
                final_audio = pyrb.time_stretch(final_audio, sample_rate, duration_diff)
            elif duration_diff > 1.5:
                # 整体差异太大，填充静音而非拉伸
                self.logger.info(f"时长差异大，填充静音而非加速")
                silence_duration = (actual_duration - original_duration)
                if silence_duration > 0:
                    silence = np.zeros(int(silence_duration * sample_rate), dtype=np.float32)
                    final_audio = np.concatenate([final_audio, silence[:int(0.3 * silence_duration * sample_rate)]])
                    # 截断多余部分
                    final_audio = final_audio[:int(original_duration * sample_rate)]

            # 保存结果
            PathConfig.CLONED_AUDIO.parent.mkdir(parents=True, exist_ok=True)

            import soundfile as sf
            sf.write(str(PathConfig.CLONED_AUDIO), final_audio, sample_rate)

            self.logger.info(f"最终音频时长: {len(final_audio)/sample_rate:.2f}s")
            self.logger.success(f"克隆音频已保存: {PathConfig.CLONED_AUDIO}")
            return PathConfig.CLONED_AUDIO

        except Exception as e:
            self.logger.error(f"语音克隆失败: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def step_generate_subtitles(self, translated_segments):
        """步骤6：生成中英双语字幕"""
        self.logger.section("步骤6: 生成中英双语字幕")
        self.logger.info(f"段数: {len(translated_segments)}")
        
        def time_to_srt(seconds):
            hours = int(seconds // 3600)
            minutes = int((seconds % 3600) // 60)
            secs = int(seconds % 60)
            milliseconds = int((seconds % 1) * 1000)
            return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"
        
        srt_content = []
        
        for i, segment in enumerate(translated_segments, 1):
            start_time = segment['start']
            end_time = segment['end']
            
            # SRT格式：中英双语
            subtitle_text = f"{segment['original_text']}\n{segment['translated_text']}"
            
            start_srt = time_to_srt(start_time)
            end_srt = time_to_srt(end_time)
            
            entry = f"""{i}
{start_srt} --> {end_srt}
{subtitle_text}

"""
            srt_content.append(entry)
        
        # 保存字幕
        PathConfig.SUBTITLE_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        with open(PathConfig.SUBTITLE_OUTPUT, 'w', encoding='utf-8') as f:
            f.writelines(srt_content)
        
        self.logger.success(f"字幕已生成: {PathConfig.SUBTITLE_OUTPUT}")
        self.logger.info(f"共生成 {len(srt_content)} 个字幕条目")
        
        return PathConfig.SUBTITLE_OUTPUT
    
    def step_compose_video(self, video_path, audio_path, subtitle_path):
        """步骤7：合成最终视频"""
        self.logger.section("步骤7: 合成最终视频")
        
        output_path = PathConfig.FINAL_VIDEO
        temp_video = PathConfig.PROJECT_ROOT / ".cache" / "temp_with_audio.mp4"
        
        # 步骤1：替换音频
        self.logger.info("步骤7.1: 合并音频和视频...")
        
        processor = FFmpegProcessor()
        
        success1 = processor.merge_audio_to_video(
            video_path,
            audio_path,
            temp_video
        )
        
        if not success1:
            self.logger.error("音频合并失败")
            return None
        
        self.logger.success("音频合并完成")
        
        # 步骤2：嵌入字幕
        if subtitle_path:
            self.logger.info("步骤7.2: 嵌入中英双语字幕...")
            
            success2 = processor.embed_subtitles(
                temp_video,
                subtitle_path,
                output_path
            )
            
            if success2:
                self.logger.success("字幕嵌入完成")
                
                # 删除临时文件
                if os.path.exists(temp_video):
                    os.remove(temp_video)
            else:
                self.logger.warning_msg("字幕嵌入失败，使用无字幕版本")
                self.logger.info("使用音频合并版本")
                
                if os.path.exists(temp_video):
                    os.rename(temp_video, output_path)
        else:
            # 没有字幕，直接重命名
            if os.path.exists(temp_video):
                os.rename(temp_video, output_path)
        
        self.logger.success(f"最终视频已保存: {output_path}")
        return output_path
    
    def step_lip_sync(self, video_path, audio_path):
        """步骤6：唇同步（Wav2Lip）"""
        self.logger.section("步骤6: 唇同步（Wav2Lip）")
        
        try:
            from utils.lip_sync_utils import Wav2LipProcessor
            
            self.logger.info("初始化 Wav2Lip...")
            
            checkpoint_path = PathConfig.WAV2LIP_CHECKPOINT
            if not checkpoint_path.exists():
                self.logger.warning(f"Wav2Lip 模型不存在: {checkpoint_path}")
                self.logger.info("跳过唇同步，使用原始视频")
                return video_path
            
            processor = Wav2LipProcessor(
                checkpoint_path=str(checkpoint_path),
                face_det_batch_size=8,
                wav2lip_batch_size=64
            )
            
            output_path = PathConfig.PROJECT_ROOT / ".cache" / "lip_synced_video.mp4"
            
            self.logger.info("执行唇同步...")
            processor.sync(
                str(video_path),
                str(audio_path),
                str(output_path)
            )
            
            if output_path.exists():
                self.logger.success(f"唇同步完成: {output_path}")
                return output_path
            else:
                self.logger.error("唇同步失败")
                return video_path
                
        except Exception as e:
            self.logger.error(f"唇同步失败: {e}")
            import traceback
            traceback.print_exc()
            return video_path
    
    def run_pipeline(self, youtube_url):
        """运行完整流水线"""
        self.start_time = time.time()
        
        self.logger.section("YouTube to Bilibili AI Translator")
        self.logger.info("版本: 3.0 - 完整重新设计版")
        self.logger.info(f"设备: {self.device.type.upper()}")
        self.logger.info(f"质量优先级: 最高")
        
        print_config()
        
        try:
            # 步骤1：下载视频
            if not self.step_download_video(youtube_url):
                raise RuntimeError("视频下载失败")
            
            # 步骤2：提取音频
            temp_audio = self.step_extract_audio()
            
            # 步骤3：转录
            transcript = self.step_transcribe(temp_audio)
            
            # 步骤4：翻译
            translated_segments = self.step_translate(transcript)
            
            # 步骤5：语音克隆
            cloned_audio = self.step_voice_clone(
                translated_segments,
                PathConfig.INPUT_VIDEO
            )
            
            if not cloned_audio:
                raise RuntimeError("语音克隆失败")
            
            # ============ 步骤5.5：唇同步 ============
            self.logger.info("")
            lip_synced_video = self.step_lip_sync(
                PathConfig.INPUT_VIDEO,
                cloned_audio
            )
            # ========================================
            
            # 步骤6：生成字幕
            subtitle_path = self.step_generate_subtitles(translated_segments)
            
            # 步骤7：合成最终视频（使用唇同步后的视频）
            final_video = self.step_compose_video(
                lip_synced_video,  # 使用唇同步后的视频
                cloned_audio,
                subtitle_path
            )
            
            if not final_video:
                raise RuntimeError("视频合成失败")
            
            # 完成
            self.print_summary()
            
            return final_video
            
        except Exception as e:
            self.logger.error(f"流水线失败: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def print_summary(self):
        """打印摘要"""
        elapsed_time = time.time() - self.start_time
        
        self.logger.section("流水线完成!")
        self.logger.info(f"总耗时: {elapsed_time:.1f}秒")
        self.logger.info(f"输出文件: {PathConfig.FINAL_VIDEO}")
        
        print("\n" + "="*60)
        print("✓ 处理完成!")
        print("="*60)
        print(f"\n输出视频: {PathConfig.FINAL_VIDEO}")
        print("\n包含功能:")
        print("  ✓ 中英双语字幕")
        print("  ✓ AI语音克隆（原说话者音色）")
        print("  ✓ 中文发音")
        print("  ✓ 音频替换")
        print("\n" + "="*60 + "\n")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="YouTube to Bilibili AI Translator - 完整重新设计版"
    )
    parser.add_argument(
        '--url', '-u',
        required=True,
        help="YouTube视频URL"
    )
    parser.add_argument(
        '--output', '-o',
        help="输出视频路径（可选）"
    )
    parser.add_argument(
        '--device', '-d',
        choices=['auto', 'mps', 'cuda', 'cpu'],
        default='auto',
        help="设备选择（auto/m/cuda/cpu）"
    )
    parser.add_argument(
        '--skip-lip-sync',
        action='store_true',
        help="跳过唇同步（简单音频替换）"
    )
    
    args = parser.parse_args()
    
    # 设置目录
    setup_directories()
    
    # 运行流水线
    pipeline = YouTubeToBilibiliPipeline()
    final_video = pipeline.run_pipeline(args.url)
    
    if final_video:
        sys.exit(0)
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
