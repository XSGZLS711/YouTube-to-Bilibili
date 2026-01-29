#!/usr/bin/env python3
"""
设备检测和优化工具
自动检测硬件并优化配置
"""

import torch
import psutil
import platform


class DeviceManager:
    """设备管理器 - 检测和配置最佳设备"""
    
    def __init__(self):
        self.device = None
        self.device_name = None
        self.device_info = {}
        self._detect_device()
    
    def _detect_device(self):
        """自动检测最佳设备"""
        
        # 检测Apple Silicon GPU (MPS)
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
            self.device_name = "mps"
            self.device_info = self._get_mps_info()
            print(f"✓ 检测到Apple Silicon GPU (MPS)")
            print(f"  设备: {self.device_info.get('chip', 'Unknown')}")
            print(f"  内存: {self.device_info.get('memory', 'Unknown')}")
        
        # 检测NVIDIA GPU (CUDA)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
            self.device_name = "cuda"
            self.device_info = self._get_cuda_info()
            print(f"✓ 检测到NVIDIA GPU (CUDA)")
            print(f"  GPU: {self.device_info.get('name', 'Unknown')}")
            print(f"  显存: {self.device_info.get('memory', 'Unknown')}")
        
        # 回退到CPU
        else:
            self.device = torch.device("cpu")
            self.device_name = "cpu"
            self.device_info = self._get_cpu_info()
            print(f"✓ 使用CPU模式")
            print(f"  CPU: {self.device_info.get('model', 'Unknown')}")
            print(f"  核心数: {self.device_info.get('cores', 'Unknown')}")
        
        return self.device
    
    def _get_mps_info(self):
        """获取Apple Silicon MPS信息"""
        info = {
            'chip': platform.processor(),
            'memory': f"{psutil.virtual_memory().total // (1024**3)}GB",
            'platform': platform.platform()
        }
        
        # 尝试获取更详细的芯片信息
        try:
            import subprocess
            result = subprocess.run(
                ['sysctl', '-n', 'machdep.cpu.brand_string'],
                capture_output=True,
                text=True
            )
            if result.returncode == 0:
                info['chip'] = result.stdout.strip()
        except:
            pass
        
        return info
    
    def _get_cuda_info(self):
        """获取CUDA GPU信息"""
        info = {
            'name': torch.cuda.get_device_name(0),
            'memory': f"{torch.cuda.get_device_properties(0).total_memory // (1024**3)}GB",
            'count': torch.cuda.device_count()
        }
        return info
    
    def _get_cpu_info(self):
        """获取CPU信息"""
        info = {
            'model': platform.processor(),
            'cores': psutil.cpu_count(logical=False),
            'logical_cores': psutil.cpu_count(logical=True),
            'memory': f"{psutil.virtual_memory().total // (1024**3)}GB"
        }
        return info
    
    def get_device(self):
        """获取最佳设备"""
        return self.device
    
    def get_device_name(self):
        """获取设备名称"""
        return self.device_name
    
    def get_device_info(self):
        """获取设备详细信息"""
        return self.device_info
    
    def is_mps_available(self):
        """检查MPS是否可用"""
        return torch.backends.mps.is_available()
    
    def is_cuda_available(self):
        """检查CUDA是否可用"""
        return torch.cuda.is_available()
    
    def get_optimal_batch_size(self, base_size=16):
        """根据设备返回优化的batch size"""
        if self.device_name == "mps":
            # Apple Silicon优化
            total_memory = psutil.virtual_memory().total
            if total_memory >= 32 * 1024**3:
                return base_size * 2
            elif total_memory >= 16 * 1024**3:
                return base_size
            else:
                return base_size // 2
        
        elif self.device_name == "cuda":
            # CUDA根据显存优化
            gpu_memory = torch.cuda.get_device_properties(0).total_memory
            if gpu_memory >= 12 * 1024**3:
                return base_size * 2
            elif gpu_memory >= 8 * 1024**3:
                return base_size
            else:
                return base_size // 2
        
        else:
            # CPU使用较小的batch size
            return max(1, base_size // 4)
    
    def should_use_half_precision(self):
        """是否使用半精度"""
        if self.device_name == "mps":
            # MPS支持半精度
            return True
        elif self.device_name == "cuda":
            # CUDA通常支持半精度
            return True
        else:
            # CPU不支持半精度
            return False
    
    def get_memory_usage(self):
        """获取当前内存使用情况"""
        if self.device_name == "cuda":
            used = torch.cuda.memory_allocated(0) / 1024**3
            total = torch.cuda.get_device_properties(0).total_memory / 1024**3
            return {'used': f"{used:.2f}GB", 'total': f"{total:.2f}GB"}
        else:
            used = psutil.virtual_memory().used / 1024**3
            total = psutil.virtual_memory().total / 1024**3
            return {'used': f"{used:.2f}GB", 'total': f"{total:.2f}GB"}
    
    def print_device_summary(self):
        """打印设备摘要"""
        print("\n" + "="*60)
        print("设备配置摘要")
        print("="*60)
        print(f"设备类型: {self.device_name.upper()}")
        print(f"设备对象: {self.device}")
        print("\n设备信息:")
        for key, value in self.device_info.items():
            print(f"  {key}: {value}")
        print(f"\n优化设置:")
        print(f"  Batch Size: {self.get_optimal_batch_size()}")
        print(f"  Half Precision: {self.should_use_half_precision()}")
        print("="*60 + "\n")


def get_device():
    """便捷函数：获取最佳设备"""
    manager = DeviceManager()
    return manager.get_device()


def get_device_name():
    """便捷函数：获取设备名称"""
    manager = DeviceManager()
    return manager.get_device_name()


if __name__ == "__main__":
    manager = DeviceManager()
    manager.print_device_summary()
