#!/usr/bin/env python3
"""
Wav2Lip 唇同步处理器
使用 Wav2Lip 模型实现视频中人物的唇形与新音频同步
"""

import os
import cv2
import torch
import numpy as np
import subprocess
import soundfile as sf
from pathlib import Path
from tqdm import tqdm
import sys

# 添加 Wav2Lip 到路径
WAV2LIP_DIR = Path(__file__).parent.parent / "Wav2Lip"
sys.path.insert(0, str(WAV2LIP_DIR))


class Wav2LipProcessor:
    """Wav2Lip 唇同步处理器"""
    
    def __init__(self, checkpoint_path=None, face_det_batch_size=8, wav2lip_batch_size=64):
        """
        初始化 Wav2Lip 处理器
        
        Args:
            checkpoint_path: Wav2Lip 模型检查点路径
            face_det_batch_size: 人脸检测批大小
            wav2lip_batch_size: Wav2Lip 批大小
        """
        self.checkpoint_path = checkpoint_path
        self.face_det_batch_size = face_det_batch_size
        self.wav2lip_batch_size = wav2lip_batch_size
        
        # 设备检测
        if torch.cuda.is_available():
            self.device = 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            self.device = 'mps'
        else:
            self.device = 'cpu'
        
        print(f"[Wav2Lip] 使用设备: {self.device}")
        
        # 加载模型
        self.model = self._load_model()
        self.img_size = 96
        self.mel_step_size = 16
    
    def _load_model(self):
        """加载 Wav2Lip 模型"""
        from Wav2Lip.models import Wav2Lip
        
        model = Wav2Lip()
        
        if self.checkpoint_path and os.path.isfile(self.checkpoint_path):
            print(f"[Wav2Lip] 加载检查点: {self.checkpoint_path}")
            
            # TorchScript 存档需要特殊处理
            try:
                # 尝试使用 torch.jit.load 直接加载
                model = torch.jit.load(self.checkpoint_path, map_location=self.device)
                print("[Wav2Lip] 使用 TorchScript 加载成功")
            except Exception as e:
                print(f"[Wav2Lip] TorchScript 加载失败: {e}")
                print("[Wav2Lip] 尝试标准加载...")
                
                try:
                    if self.device == 'cuda':
                        checkpoint = torch.load(self.checkpoint_path, weights_only=False)
                    else:
                        checkpoint = torch.load(
                            self.checkpoint_path,
                            weights_only=False
                        )
                    
                    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                        state_dict = checkpoint["state_dict"]
                        new_state_dict = {}
                        for k, v in state_dict.items():
                            new_s = k.replace('module.', '')
                            new_state_dict[new_s] = v
                        model.load_state_dict(new_state_dict)
                        print("[Wav2Lip] 标准加载成功")
                    else:
                        # 如果是直接的状态字典
                        model.load_state_dict(checkpoint)
                        print("[Wav2Lip] 直接加载成功")
                except Exception as e2:
                    print(f"[Wav2Lip] 标准加载也失败: {e2}")
        else:
            print(f"[Wav2Lip] 警告: 检查点文件不存在: {self.checkpoint_path}")
        
        model = model.to(self.device)
        model.eval()
        return model
    
    def _load_audio(self, audio_path, sample_rate=16000):
        """加载并处理音频"""
        import Wav2Lip.audio as audio
        
        wav = audio.load_wav(audio_path, sample_rate)
        mel = audio.melspectrogram(wav)
        
        if np.isnan(mel.reshape(-1)).sum() > 0:
            raise ValueError('梅尔频谱包含 NaN!')
        
        return mel
    
    def _split_mel_to_chunks(self, mel, fps, num_frames):
        """将梅尔频谱分割成与帧数匹配的块"""
        mel_chunks = []
        mel_idx_multiplier = 80. / fps
        mel_step_size = 16
        
        i = 0
        while len(mel_chunks) < num_frames:
            start_idx = int(i * mel_idx_multiplier)
            if start_idx + mel_step_size > len(mel[0]):
                # 填充最后的块
                last_chunk = np.zeros((mel.shape[0], mel_step_size))
                remaining = len(mel[0]) - start_idx
                if remaining > 0:
                    last_chunk[:, :remaining] = mel[:, start_idx:]
                mel_chunks.append(last_chunk)
                break
            
            mel_chunks.append(mel[:, start_idx:start_idx + mel_step_size])
            i += 1
        
        return mel_chunks[:num_frames]
    
    def _face_detect(self, frames):
        """检测视频中的人脸"""
        from Wav2Lip.face_detection import FaceAlignment, LandmarksType
        
        # 人脸检测使用 CPU，因为 MPS 可能不支持
        detector_device = 'cpu'
        print(f"[Wav2Lip] 人脸检测使用设备: {detector_device}")
        
        detector = FaceAlignment(
            LandmarksType._2D,
            flip_input=False,
            device=detector_device
        )
        
        batch_size = self.face_det_batch_size
        predictions = []
        
        while True:
            try:
                for i in range(0, len(frames), batch_size):
                    batch_frames = frames[i:i + batch_size]
                    batch_np = np.array(batch_frames)
                    preds = detector.get_detections_for_batch(batch_np)
                    predictions.extend(preds)
                break
            except RuntimeError as e:
                if batch_size == 1:
                    raise RuntimeError(f'人脸检测失败: {e}')
                batch_size //= 2
                print(f'[Wav2Lip] 从 OOM 恢复; 新的批大小: {batch_size}')
        
        results = []
        pads = [0, 10, 0, 0]  # 下巴区域填充
        
        for rect, frame in zip(predictions, frames):
            if rect is None:
                # 如果检测不到人脸，使用整帧
                h, w = frame.shape[:2]
                results.append([0, 0, w, h])
            else:
                y1 = max(0, int(rect[1] - pads[0]))
                y2 = min(frame.shape[0], int(rect[3] + pads[1]))
                x1 = max(0, int(rect[0] - pads[2]))
                x2 = min(frame.shape[1], int(rect[2] + pads[3]))
                results.append([x1, y1, x2, y2])
        
        del detector
        return results
    
    def sync(self, video_path, audio_path, output_path, resize_factor=2):
        """
        执行唇同步
        
        Args:
            video_path: 输入视频路径
            audio_path: 输入音频路径（新配音）
            output_path: 输出视频路径
            resize_factor: 调整因子（2=半分辨率，加速处理）
        """
        print(f"\n[Wav2Lip] 开始唇同步...")
        print(f"  视频: {video_path}")
        print(f"  音频: {audio_path}")
        
        # 1. 读取视频帧
        print("  [1/5] 读取视频帧...")
        video_cap = cv2.VideoCapture(video_path)
        fps = video_cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(video_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # 计算前60秒的帧数
        max_frames = int(fps * 60)
        actual_frames = min(frame_count, max_frames)
        
        print(f"  视频信息: {fps}fps, {frame_count}帧 (处理前{actual_frames}帧)")
        
        frames = []
        for i in range(actual_frames):
            ret, frame = video_cap.read()
            if not ret:
                break
            if resize_factor > 1:
                frame = cv2.resize(
                    frame,
                    (frame.shape[1] // resize_factor, frame.shape[0] // resize_factor)
                )
            frames.append(frame)
        video_cap.release()
        
        if not frames:
            raise ValueError("无法读取视频帧")
        
        print(f"  读取了 {len(frames)} 帧")
        
        # 2. 生成梅尔频谱
        print("  [2/5] 生成梅尔频谱...")
        mel = self._load_audio(audio_path)
        
        # 3. 分割梅尔频谱
        print("  [3/5] 分割梅尔频谱...")
        mel_chunks = self._split_mel_to_chunks(mel, fps, len(frames))
        print(f"  梅尔块数: {len(mel_chunks)}")
        
        # 4. 人脸检测
        print("  [4/5] 检测人脸...")
        face_boxes = self._face_detect(frames)
        
        # 5. 生成唇同步帧
        print("  [5/5] 生成唇同步帧...")
        
        temp_output_dir = Path(".cache/wav2lip_output")
        temp_output_dir.mkdir(parents=True, exist_ok=True)
        
        temp_frames = []
        batch_size = self.wav2lip_batch_size
        
        for i in tqdm(range(0, len(frames), batch_size), desc="  处理中"):
            batch_frames = frames[i:i + batch_size]
            batch_mels = mel_chunks[i:i + batch_size]
            batch_boxes = face_boxes[i:i + batch_size]
            
            if not batch_frames:
                continue
            
            img_batch = []
            mel_batch = []
            
            for j, (frame, mel_chunk, box) in enumerate(zip(batch_frames, batch_mels, batch_boxes)):
                frame_idx = i + j
                if frame_idx >= len(frames):
                    break
                
                x1, y1, x2, y2 = box
                
                # 确保边界有效
                if x2 <= x1 or y2 <= y1:
                    h, w = frame.shape[:2]
                    x1, y1, x2, y2 = 0, 0, w, h
                
                # 裁剪并调整人脸
                face = frame[y1:y2, x1:x2]
                if face.size == 0:
                    h, w = frame.shape[:2]
                    face = frame[max(0, h//3):min(h*2//3, h), max(0, w//3):min(w*2//3, w)]
                
                try:
                    face = cv2.resize(face, (self.img_size, self.img_size))
                except:
                    face = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
                
                # 创建掩码版本
                face_masked = face.copy()
                face_masked[:, self.img_size//2:] = 0
                
                img_batch.append(face_masked)
                mel_batch.append(mel_chunk)
            
            if not img_batch:
                continue
            
            # 准备批次输入
            img_batch = np.array(img_batch)
            mel_batch = np.array(mel_batch)
            
            # 归一化
            img_batch = img_batch.astype(np.float32) / 255.0
            img_masked = img_batch.copy()
            img_masked[:, :, self.img_size//2:] = 0
            
            # 组合: (masked_face, face)
            combined = np.concatenate([img_masked, img_batch], axis=3)
            combined = combined.transpose((3, 0, 1, 2))  # (channels, batch, h, w)
            
            # 梅尔频谱 reshape
            mel_batch = mel_batch.reshape((len(mel_batch), mel_batch.shape[1], mel_batch.shape[2], 1))
            
            # 转换为 Tensor
            img_tensor = torch.FloatTensor(combined).to(self.device)
            mel_tensor = torch.FloatTensor(mel_batch).to(self.device)
            
            # 模型推理
            with torch.no_grad():
                output = self.model(img_tensor, mel_tensor)
                output = output.cpu().numpy()
            
            # 处理输出
            for j, out in enumerate(output):
                out = out.transpose((1, 2, 0))
                out = (out * 255).astype(np.uint8)
                out = cv2.resize(out, (x2 - x1, y2 - y1))
                
                # 合成到原帧
                frame_idx = i + j
                if frame_idx < len(frames):
                    result_frame = frames[frame_idx].copy()
                    result_frame[y1:y2, x1:x2] = out
                    temp_frames.append(result_frame)
        
        # 6. 生成输出视频
        print("  生成输出视频...")
        self._frames_to_video(temp_frames, fps, output_path, audio_path)
        
        # 清理临时文件
        import shutil
        if temp_output_dir.exists():
            shutil.rmtree(temp_output_dir)
        
        print(f"  [完成] 唇同步视频: {output_path}")
        return output_path
    
    def _frames_to_video(self, frames, fps, output_path, audio_path):
        """将帧列表合成为视频"""
        if not frames:
            raise ValueError("没有帧可处理")
        
        height, width = frames[0].shape[:2]
        
        # 创建临时视频文件
        temp_video = output_path.replace('.mp4', '_temp.mp4')
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(temp_video, fourcc, fps, (width, height))
        
        for frame in frames:
            out.write(frame)
        
        out.release()
        
        # 使用 FFmpeg 合并音频
        print("  合并音频...")
        
        # 检查音频文件
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")
        
        # 使用 ffmpeg 重新编码并添加音频
        cmd = [
            'ffmpeg', '-y',
            '-i', temp_video,
            '-i', audio_path,
            '-c:v', 'libx264', '-preset', 'fast', '-crf', '23',
            '-c:a', 'aac', '-b:a', '192k',
            '-map', '0:v:0', '-map', '1:a:0',
            '-shortest',
            output_path
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if result.returncode != 0:
                print(f"  FFmpeg 警告: {result.stderr[:200]}")
        except subprocess.TimeoutExpired:
            print("  FFmpeg 超时")
        
        # 清理临时文件
        if os.path.exists(temp_video):
            try:
                os.remove(temp_video)
            except:
                pass


def sync_lip_video(video_path, audio_path, output_path, checkpoint_path):
    """
    便捷函数：执行唇同步
    
    Args:
        video_path: 输入视频路径
        audio_path: 输入音频路径
        output_path: 输出视频路径
        checkpoint_path: Wav2Lip 模型检查点路径
    """
    processor = Wav2LipProcessor(
        checkpoint_path=checkpoint_path,
        face_det_batch_size=8,
        wav2lip_batch_size=64
    )
    
    return processor.sync(video_path, audio_path, output_path)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Wav2Lip 唇同步')
    parser.add_argument('--face', type=str, required=True, help='输入视频路径')
    parser.add_argument('--audio', type=str, required=True, help='输入音频路径')
    parser.add_argument('--outfile', type=str, required=True, help='输出视频路径')
    parser.add_argument('--checkpoint', type=str, 
                       default='05_lip_sync/models/wav2lip.pth',
                       help='模型检查点路径')
    
    args = parser.parse_args()
    
    sync_lip_video(args.face, args.audio, args.outfile, args.checkpoint)
