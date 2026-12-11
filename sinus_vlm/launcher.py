"""Start/reuse this project's local UI, with explicit local startup records."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib import request,error
from uuid import uuid4
import webbrowser

from .jobs import _pid_running,write_json


PROJECT_ROOT=Path(__file__).resolve().parents[1]


def _now():
    return datetime.now(timezone.utc).isoformat()


def _healthy(url):
    try:
        with request.urlopen(url+'/_stcore/health',timeout=.8) as response:
            return response.status==200 and response.read(128).strip()==b'ok'
    except (OSError,error.URLError,ValueError):
        return False


def _free_port(preferred):
    for port in range(preferred,min(65536,preferred+20)):
        try:
            with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as listener:
                listener.bind(('127.0.0.1',port))
            return port
        except OSError:
            continue
    raise RuntimeError('附近端口均被占用，请用 --port 8601 指定其他端口。')


def _open_browser(url):
    try:
        return bool(webbrowser.open(url,new=2))
    except (OSError,webbrowser.Error):
        return False


def code_version(root=PROJECT_ROOT):
    """Fingerprint of the program files: changes whenever the code is updated."""
    import hashlib
    digest=hashlib.sha256()
    files=[root/'app.py']+sorted((root/'sinus_vlm').rglob('*.py'))
    for path in files:
        try:
            info=path.stat()
        except OSError:
            continue
        digest.update(f'{path.relative_to(root)}:{info.st_size}:{info.st_mtime_ns}\n'.encode())
    return digest.hexdigest()[:16]


def _stop(pid):
    """Stop a running interface server (and its children). Returns when it is gone or after 8 s."""
    if not _pid_running(pid):
        return
    try:
        if sys.platform=='win32':
            subprocess.run(['taskkill','/PID',str(int(pid)),'/T','/F'],stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=10,
                           creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        else:
            import os,signal
            os.kill(int(pid),signal.SIGTERM)
    except (OSError,ValueError,subprocess.SubprocessError):
        return
    deadline=time.monotonic()+8
    while _pid_running(pid) and time.monotonic()<deadline:
        time.sleep(.2)


def start_interface(*,port=8501,open_browser=True,timeout=40,restart=False):
    if type(port) is not int or not 1024<=port<=65535:
        raise ValueError('端口必须在 1024–65535 之间。')
    root=PROJECT_ROOT.resolve()
    if not (root/'app.py').is_file():
        raise RuntimeError('找不到本地界面入口 app.py。')
    service_root=root/'results'/'ui_service'
    service_root.mkdir(parents=True,exist_ok=True)
    state_path=service_root/'instance.json'
    try:
        previous=json.loads(state_path.read_text(encoding='utf-8'))
    except (OSError,ValueError):
        previous={}
    version=code_version(root)
    alive=(previous.get('project_root')==str(root) and previous.get('status')=='ready'
           and _pid_running(previous.get('pid')) and _healthy(previous.get('url','')))
    replaced=False
    if alive and (restart or previous.get('code_version')!=version):
        # The running server still holds the OLD code in memory: stop it and start again.
        _stop(previous.get('pid'))
        alive=False;replaced=True
    if alive:
        previous['last_opened_utc']=_now()
        write_json(state_path,previous)
        if open_browser:
            previous['browser_opened']=_open_browser(previous['url'])
        return dict(previous,reused=True)
    selected_port=_free_port(port)
    url=f'http://127.0.0.1:{selected_port}'
    ident=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8]
    logs=service_root/ident;logs.mkdir()
    state=dict(schema_version=1,status='starting',project_root=str(root),url=url,port=selected_port,
        started_utc=_now(),pid=None,log_directory=str(logs),python=sys.executable,code_version=version,
        replaced_older_server=replaced)
    write_json(logs/'service.json',state)
    process=None
    try:
        with (logs/'server.log').open('ab') as stream:
            process=subprocess.Popen([sys.executable,'-m','streamlit','run',str(root/'app.py'),
                '--server.address','127.0.0.1','--server.port',str(selected_port),
                '--server.headless','true','--browser.gatherUsageStats','false'],
                cwd=str(root),stdin=subprocess.DEVNULL,stdout=stream,stderr=stream,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        state['pid']=process.pid
        write_json(state_path,state)
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            if process.poll() is not None:
                raise RuntimeError('界面服务未能启动，请检查启动日志。')
            if _healthy(url):
                state.update(status='ready',ready_utc=_now())
                write_json(logs/'service.json',state);write_json(state_path,state)
                if open_browser:
                    state['browser_opened']=_open_browser(url)
                return dict(state,reused=False)
            time.sleep(.25)
        raise RuntimeError('界面启动超时，请查看启动日志或使用其他端口重试。')
    except BaseException as failure:
        if process is not None and process.poll() is None:
            process.terminate()
        state.update(status='failed',failed_utc=_now(),error=dict(type=type(failure).__name__,message=str(failure)))
        write_json(logs/'service.json',state);write_json(state_path,state)
        raise RuntimeError(str(failure)+' 日志目录：'+str(logs)) from None


def main(argv=None):
    parser=argparse.ArgumentParser(description='启动本地上颌窦分割界面')
    parser.add_argument('--port',type=int,default=8501)
    parser.add_argument('--no-browser',action='store_true')
    parser.add_argument('--restart',action='store_true',help='stop the running interface and start it again')
    args=parser.parse_args(argv)
    try:
        state=start_interface(port=args.port,open_browser=not args.no_browser,restart=args.restart)
    except (OSError,ValueError,RuntimeError) as failure:
        parser.exit(1,str(failure)+'\n')
    print('本地界面：'+state['url'])
    print('启动日志：'+state['log_directory'])
    if state.get('replaced_older_server'):
        print('检测到代码已更新：已停止旧界面并启动新版本。')
    print('已复用正在运行的本项目界面。' if state['reused'] else '界面服务已就绪，可输入文字指令；模型和密钥从本地 JSON 读取。')
    if not args.no_browser and not state.get('browser_opened'):
        print('浏览器未自动打开，请手动打开上述地址。')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
