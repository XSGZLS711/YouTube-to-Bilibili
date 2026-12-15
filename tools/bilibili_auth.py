#!/usr/bin/env python3
"""
Bilibili 扫码登录工具 (纯 API 实现版)
不依赖 bilibili-api-python 库的登录模块，直接调用 B站 接口，稳健可靠。
"""

import sys
import time
import json
import requests
import qrcode
from pathlib import Path

# 确保能找到项目根目录
sys.path.insert(0, str(Path(__file__).parent.parent))

CREDENTIAL_FILE = Path(__file__).parent.parent / "data" / "auth" / "bilibili_cookies.json"

def print_qrcode(url):
    """在终端打印二维码"""
    qr = qrcode.QRCode()
    qr.add_data(url)
    qr.make(fit=True)
    qr.print_ascii(invert=True)

def main():
    print("="*50)
    print("Bilibili 扫码登录 (纯净版)")
    print("="*50)
    
    session = requests.Session()
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.114 Safari/537.36"
    }
    
    # 1. 获取二维码 URL
    try:
        resp = session.get("https://passport.bilibili.com/x/passport-login/web/qrcode/generate", headers=headers)
        data = resp.json()['data']
        qr_url = data['url']
        qrcode_key = data['qrcode_key']
    except Exception as e:
        print(f"获取二维码失败: {e}")
        return

    print("正在生成二维码...")
    print_qrcode(qr_url)
    print("\n请使用 Bilibili 手机 App 扫描上方二维码")
    print("(如果终端无法扫描，请手动复制链接生成二维码: {})\n".format(qr_url))
    
    # 2. 轮询检测状态
    while True:
        try:
            check_resp = session.get(
                f"https://passport.bilibili.com/x/passport-login/web/qrcode/poll?qrcode_key={qrcode_key}", 
                headers=headers
            )
            check_data = check_resp.json()['data']
            code = check_data['code']
            
            if code == 0:
                print("\n✅ 登录成功！")
                # 获取 Cookie
                # 这里的 cookies 已经在 session 中了，可以直接提取
                # 但 B站 返回的 url 中也包含了一些信息 (虽然主要还是靠 Set-Cookie)
                
                # 提取关键 Cookie
                cookies_dict = session.cookies.get_dict()
                
                # 补充必要字段 (为了兼容 bilibili-api 库)
                # bilibili-api 需要: SESSDATA, bili_jct, buvid3, DedeUserID, ac_time_value
                
                final_cookies = {
                    "SESSDATA": cookies_dict.get("SESSDATA", ""),
                    "bili_jct": cookies_dict.get("bili_jct", ""),
                    "buvid3": cookies_dict.get("buvid3", ""),
                    "DedeUserID": cookies_dict.get("DedeUserID", ""),
                    "DedeUserID__ckMd5": cookies_dict.get("DedeUserID__ckMd5", ""),
                    "sid": cookies_dict.get("sid", ""),
                    # ac_time_value 通常不是必须的，或者可以设为空
                    "ac_time_value": "" 
                }
                
                # 保存
                CREDENTIAL_FILE.parent.mkdir(parents=True, exist_ok=True)
                with open(CREDENTIAL_FILE, "w", encoding="utf-8") as f:
                    json.dump(final_cookies, f, indent=4)
                    
                print(f"凭证已保存至: {CREDENTIAL_FILE}")
                print(f"用户ID: {final_cookies['DedeUserID']}")
                break
                
            elif code == 86101:
                # 未扫码
                sys.stdout.write(".")
                sys.stdout.flush()
            elif code == 86090:
                print("\n已扫码，请在手机上确认...")
            elif code == 86038:
                print("\n二维码已过期，请重新运行。")
                break
            else:
                print(f"\n未知状态: {code} - {check_data.get('message')}")
                
            time.sleep(2)
            
        except KeyboardInterrupt:
            print("\n取消登录。")
            break
        except Exception as e:
            print(f"\n轮询出错: {e}")
            time.sleep(2)

if __name__ == "__main__":
    main()
