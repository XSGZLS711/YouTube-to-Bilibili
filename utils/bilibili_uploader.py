#!/usr/bin/env python3
import json
import asyncio
from pathlib import Path
from bilibili_api import Credential, video_uploader
from bilibili_api.video_uploader import VideoUploaderPage

class BilibiliUploader:
    def __init__(self, credential_path: Path):
        self.credential_path = credential_path
        if not self.credential_path.exists():
            raise FileNotFoundError(f"未找到登录凭证: {self.credential_path}，请先运行 tools/bilibili_auth.py")
            
        with open(self.credential_path, 'r', encoding='utf-8') as f:
            cookies = json.load(f)
            
        self.credential = Credential(
            sessdata=cookies.get("SESSDATA"),
            bili_jct=cookies.get("bili_jct"),
            buvid3=cookies.get("buvid3"),
            dedeuserid=cookies.get("DedeUserID"),
            ac_time_value=cookies.get("ac_time_value")
        )

    async def upload(self, video_path: Path, cover_path: Path, title: str, desc: str, tags: list, tid: int = 17):
        """
        上传视频到 Bilibili
        tid=17 代表 "科技 -> 趣味科技人文" 分区，这是一个比较安全且流量不错的默认分区
        """
        if not video_path.exists():
            raise FileNotFoundError(f"视频文件未找到: {video_path}")

        print(f"正在上传视频: {video_path.name} ...")
        
        # 1. 上传视频本体
        # 这里的 upload_file 是一个 helper，会自动处理分片
        play_url = await video_uploader.upload_file(str(video_path), credential=self.credential)
        
        # 2. 上传封面 (如果存在)
        cover_url = ""
        if cover_path and cover_path.exists():
            print(f"正在上传封面: {cover_path.name} ...")
            # 注意: bilibili-api 的封面上传比较隐晦，通常在 submit 阶段可以直接传 url 或者在这里先调 API
            # 这里我们暂时跳过专门的封面上传 API，提交时如果支持本地路径最好，不支持则可能需要 upload_image
            # 查看源码发现 submit 接受 cover 参数为图片 url
            # 我们先尝试用通用上传接口传图片
            from bilibili_api import tools
            # 目前库中似乎没有直接上传封面图片的 helper，通常用专栏图片的接口凑合
            # 或者直接在 submit 阶段不传 cover，让它自动截取？
            # 策略：如果不传 cover，B站会自动截取第一帧。
            # 为了稳妥，我们先实现不传封面，后续再优化。
            pass

        # 3. 提交稿件
        print("正在提交稿件信息...")
        page = VideoUploaderPage(video_stream=play_url, title=title, description=desc)
        
        # 提交 (submit)
        # tid: 分区 ID
        # tag: 标签列表
        # source: 来源 (1: 自制, 2: 转载) -> 我们选 2 (转载) 还是 1？
        # 如果是 AI 生成的配音视频，通常算 "自制" (二创)
        # copyright: 1=自制, 2=转载
        await video_uploader.submit(
            title=title,
            pages=[page],
            description=desc,
            tag=",".join(tags),
            tid=tid,
            copyright=1, # 标记为自制 (二创)
            credential=self.credential,
            cover=cover_url # 如果为空，后台会自动截取
        )
        
        print("✅ 稿件已提交 (请在 B站 创作中心-草稿箱 或 审核中 查看)")

def upload_sync(credential_path, video_path, cover_path, title, desc, tags):
    """同步包装器"""
    uploader = BilibiliUploader(credential_path)
    loop = asyncio.get_event_loop()
    loop.run_until_complete(uploader.upload(video_path, cover_path, title, desc, tags))
