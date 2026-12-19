"""CPU-only upload service. One job at a time, bound to loopback."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import traceback
import webbrowser

ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/'local_runs'
HOST='127.0.0.1'
PORT=8765
URL=f'http://{HOST}:{PORT}'
lock=threading.Lock()
status='准备就绪'


class Handler(BaseHTTPRequestHandler):
    def send(self, value, code=200, kind='application/json'):
        if not isinstance(value,bytes):
            value=json.dumps(value,ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type',kind+'; charset=utf-8')
        self.send_header('Content-Length',str(len(value)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('X-Frame-Options','DENY')
        self.end_headers()
        self.wfile.write(value)

    def valid(self):
        return self.headers.get('Host')==f'{HOST}:{PORT}'

    def do_GET(self):
        if not self.valid():return self.send({},403)
        if self.path=='/':
            return self.send((ROOT/'VideoSenti.html').read_bytes(),kind='text/html')
        if self.path=='/status':return self.send(dict(status=status))
        if self.path.startswith('/demo_videos/'):
            f=ROOT/'demo_videos'/self.path.split('/')[-1]
            if f.suffix=='.mp4' and f.is_file() and f.resolve().parent==ROOT/'demo_videos':
                import re
                total=f.stat().st_size
                rng=re.fullmatch(r'bytes=(\d+)-(\d*)',self.headers.get('Range',''))
                start=int(rng[1]) if rng else 0
                end=min(int(rng[2]),total-1) if rng and rng[2] else total-1
                if start>end:return self.send({},416)
                self.send_response(206 if rng else 200)
                self.send_header('Content-Type','video/mp4')
                self.send_header('Accept-Ranges','bytes')
                if rng:self.send_header('Content-Range',f'bytes {start}-{end}/{total}')
                self.send_header('Content-Length',str(end-start+1))
                self.end_headers()
                with f.open('rb') as source:
                    source.seek(start)
                    try:
                        while start<=end:
                            chunk=source.read(min(1024*1024,end-start+1))
                            if not chunk:break
                            self.wfile.write(chunk)
                            start+=len(chunk)
                    except ConnectionError:pass
                return
        self.send({},404)

    def do_POST(self):
        global status
        if (not self.valid() or self.headers.get('Origin')!=URL or self.path!='/analyze'
                or self.headers.get('X-VideoSenti')!='local'):
            return self.send({},403)
        length=self.headers.get('Content-Length','')
        if not length.isdigit() or not 0<int(length)<=1024**3:
            return self.send(dict(error='请选择不超过 1 GiB 的 MP4'),413)
        if not lock.acquire(False):
            return self.send(dict(error='另一个视频正在分析中'),409)
        try:
            folder=Path(tempfile.mkdtemp(prefix=time.strftime('clip_%Y%m%d_%H%M%S_'),dir=RUNS))
            started=time.monotonic()
            def progress(text):
                global status
                status=text
                with (folder/'run.log').open('a',encoding='utf8') as f:
                    print(round(time.monotonic()-started,2),text,file=f)
            progress('接收本地视频')
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                path=Path(tmp)/'clip.mp4'
                self.connection.settimeout(90)
                with path.open('xb') as out:
                    left=int(length)
                    while left:
                        chunk=self.rfile.read(min(left,1024**2))
                        if not chunk:raise ValueError('视频传输中断')
                        out.write(chunk)
                        left-=len(chunk)
                progress('正在加载特征模型')
                from local_features import extract
                extract(path,folder,progress)
            progress('使用 B 组权重定位情感片段')
            from local_predict import predict
            result=predict(folder)
            progress('已完成 · '+folder.name)
        except Exception as e:
            status='分析失败'
            traceback.print_exc()
            self.send(dict(error=str(e) if isinstance(e,ValueError) else '处理失败，请查看启动窗口的错误信息'),400)
        else:
            self.send(result)
        finally:
            lock.release()

    def log_message(self,*args):pass


if __name__=='__main__':
    RUNS.mkdir(exist_ok=True)
    with ThreadingHTTPServer((HOST,PORT),Handler) as server:
        print(URL,'CPU / Ctrl+C 停止',flush=True)
        if '--open' in sys.argv:webbrowser.open(URL)
        server.serve_forever()

