#!/usr/bin/env python3
"""
日志工具
提供统一的日志接口
"""

import logging
import sys
from pathlib import Path
from datetime import datetime


class Logger:
    """日志管理器"""
    
    def __init__(self, name="YouTubeToBilibili", level="INFO", log_file=None):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(getattr(logging, level.upper()))
        
        # 清除现有的处理器
        self.logger.handlers.clear()
        
        # 格式化器
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        # 控制台处理器
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)
        
        # 文件处理器
        if log_file:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            
            file_handler = logging.FileHandler(str(log_path), encoding='utf-8')
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)
        
        self.logger.propagate = False
    
    def debug(self, message):
        self.logger.debug(message)
    
    def info(self, message):
        self.logger.info(message)
    
    def warning(self, message):
        self.logger.warning(message)
    
    def error(self, message):
        self.logger.error(message)
    
    def critical(self, message):
        self.logger.critical(message)
    
    def exception(self, message):
        self.logger.exception(message)
    
    def section(self, title):
        """打印节标题"""
        separator = "=" * 60
        self.logger.info(f"\n{separator}")
        self.logger.info(f"{title.center(60)}")
        self.logger.info(separator + "\n")
    
    def step(self, step_number, total_steps, description):
        """打印步骤信息"""
        self.logger.info(f"[{step_number}/{total_steps}] {description}")
    
    def progress(self, current, total, prefix="进度"):
        """打印进度"""
        percent = (current / total) * 100 if total > 0 else 0
        self.logger.info(f"{prefix}: {current}/{total} ({percent:.1f}%)")
    
    def success(self, message):
        """打印成功消息"""
        self.logger.info(f"✓ {message}")
    
    def failure(self, message):
        """打印失败消息"""
        self.logger.error(f"✗ {message}")
    
    def warning_msg(self, message):
        """打印警告消息"""
        self.logger.warning(f"⚠ {message}")


class ProgressLogger:
    """进度日志器 - 显示进度条"""
    
    def __init__(self, total, description="Processing", show_bar=True):
        self.total = total
        self.current = 0
        self.description = description
        self.show_bar = show_bar
        self.start_time = datetime.now()
    
    def update(self, increment=1, message=None):
        """更新进度"""
        self.current += increment
        
        if message:
            print(f"\r{message}", end="")
            sys.stdout.flush()
        
        if self.show_bar:
            self._print_progress()
    
    def set_current(self, value, message=None):
        """设置当前值"""
        self.current = value
        if message:
            print(f"\r{message}", end="")
            sys.stdout.flush()
        
        if self.show_bar:
            self._print_progress()
    
    def _print_progress(self):
        """打印进度条"""
        percent = min(100, (self.current / self.total) * 100) if self.total > 0 else 100
        bar_length = 50
        filled = int(bar_length * percent / 100)
        bar = '=' * filled + '-' * (bar_length - filled)
        
        elapsed = (datetime.now() - self.start_time).total_seconds()
        if self.current > 0 and elapsed > 0:
            remaining = (elapsed / self.current) * (self.total - self.current)
            time_str = f"剩余 {int(remaining)}s"
        else:
            time_str = ""
        
        print(f"\r{self.description}: [{bar}] {percent:.1f}% {time_str}", end="")
        sys.stdout.flush()
    
    def finish(self, message="完成"):
        """完成进度"""
        elapsed = (datetime.now() - self.start_time).total_seconds()
        print(f"\r{self.description}: {'=' * 50} 100.0% (耗时: {elapsed:.1f}s)")
        print(f"✓ {message}")
    
    def close(self):
        """关闭进度条"""
        if self.show_bar:
            print()


def setup_logger(name="YouTubeToBilibili", level="INFO", log_file=None):
    """设置全局日志器"""
    return Logger(name, level, log_file)


def get_logger():
    """获取全局日志器"""
    return logging.getLogger("YouTubeToBilibili")


if __name__ == "__main__":
    logger = Logger("TestLogger", "INFO", "test.log")
    
    logger.section("测试日志系统")
    logger.step(1, 5, "初始化配置")
    logger.success("配置加载完成")
    logger.warning_msg("这是一个警告")
    logger.error("这是一个错误")
    
    print("\n测试进度条:")
    progress = ProgressLogger(100, "处理", True)
    for i in range(101):
        progress.update()
        import time
        time.sleep(0.01)
    progress.finish()
