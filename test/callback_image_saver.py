"""
回调图片接收器（测试用）

用途：接收 /AI/video/security/* 的回调，把 oriImg / resultImg 落成 jpg，便于直接看图。

启动：
    python test/callback_image_saver.py            # 默认 0.0.0.0:5001
    python test/callback_image_saver.py 5002       # 指定端口

产物：
    /tmp/cb_images/{timestamp}_{id}_status{告警码}_ori.jpg
    /tmp/cb_images/{timestamp}_{id}_status{告警码}_result.jpg
终端会打印每条回调的 id / 告警码 / 图片大小。
"""
import base64
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

OUT_DIR = os.environ.get("CB_IMAGE_DIR", "/tmp/cb_images")
os.makedirs(OUT_DIR, exist_ok=True)


def _save(name, b64):
    if not b64:
        return 0
    try:
        raw = base64.b64decode(b64)
    except Exception as e:
        print(f"[warn] 解码失败 {name}: {e}")
        return 0
    path = os.path.join(OUT_DIR, name)
    with open(path, "wb") as f:
        f.write(raw)
    return len(raw)


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        stamp = time.strftime("%Y%m%d_%H%M%S")

        try:
            data = json.loads(body)
        except Exception:
            print(f"[{stamp}] 非法 JSON，长度 {len(body)}", flush=True)
            data = {}

        task_id = data.get("id", "unknown")
        code = data.get("statusCode", "na")
        prefix = f"{stamp}_{task_id}_status{code}"

        ori_size = _save(f"{prefix}_ori.jpg", data.get("oriImg"))
        res_size = _save(f"{prefix}_result.jpg", data.get("resultImg"))

        print(json.dumps({
            "time": stamp,
            "id": task_id,
            "statusCode": code,
            "commonParam": data.get("commonParam"),
            "oriImg": f"{ori_size} bytes",
            "resultImg": f"{res_size} bytes",
            "dir": OUT_DIR,
        }, ensure_ascii=False), flush=True)

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"ok":1}')

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 5001
    print(f"回调图片接收器已启动: http://0.0.0.0:{port}  图片目录: {OUT_DIR}", flush=True)
    HTTPServer(("0.0.0.0", port), Handler).serve_forever()
