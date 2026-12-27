"""本地 Web 服务：无需安装 Flask，直接 python app.py。"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
from core import answer, DEFAULT_MODEL

ROOT = Path(__file__).resolve().parent


class Handler(BaseHTTPRequestHandler):
    def send_json(self, status, data):
        body = json.dumps(data, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == '/health':
            return self.send_json(200, {'server': 'ok', 'model': DEFAULT_MODEL})
        if self.path != '/':
            return self.send_json(404, {'error': '页面不存在'})
        content = (ROOT / 'web/index.html').read_bytes()
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self):
        if self.path != '/api/answer':
            return self.send_json(404, {'error': '接口不存在'})
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if size <= 0 or size > 30000:
                raise ValueError('请求大小不合法')
            data = json.loads(self.rfile.read(size))
            result = answer(data.get('task'), data.get('query'),
                            data.get('model') or DEFAULT_MODEL, bool(data.get('rag', True)))
            self.send_json(200, result)
        except (ValueError, TypeError, AttributeError) as exc:
            self.send_json(400, {'error': str(exc)})
        except RuntimeError as exc:
            self.send_json(503, {'error': str(exc)})


if __name__ == '__main__':
    print('CET 学习助手：http://127.0.0.1:8000')
    print('默认模型：', DEFAULT_MODEL)
    ThreadingHTTPServer(('127.0.0.1', 8000), Handler).serve_forever()
