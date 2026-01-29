import os

url = "https://www.youtube.com/watch?v=icxrUIGoEg8"

os.makedirs("video", exist_ok=True)

command = (
    'yt-dlp '
    '--extractor-args "youtube:player_client=android" '
    '-f "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/b" '
    '--merge-output-format mp4 '
    '-o "video/input.%(ext)s" '
    f'"{url}"'
)

print("开始下载视频...")
os.system(command)
print("下载完成")