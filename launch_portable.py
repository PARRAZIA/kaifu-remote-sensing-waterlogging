"""Repair the bundled venv location before starting; no dependency installation."""
import os,sys,subprocess
from pathlib import Path

def configure(root):
    base=root/'.runtime/python'
    exe=root/'.venv/Scripts/python.exe'
    if not (base/'python.exe').is_file() or not exe.is_file():
        raise RuntimeError('Missing .runtime or .venv. Extract the complete program folder first.')
    cfg='\n'.join([f'home = {base}','include-system-site-packages = false',f'version = {sys.version.split()[0]}',f'executable = {base / "python.exe"}',''])
    (root/'.venv/pyvenv.cfg').write_text(cfg,encoding='utf-8')
    return exe

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    try:
        exe=configure(root)
        env=os.environ.copy();env['PYTHONUTF8']='1';env['TORCH_HOME']=str(root/'models/torch-cache')
        args=['-c','import rsapp.app,torch,rasterio,PySide6; print("PORTABLE_STARTUP_CHECK_OK")'] if '--check' in sys.argv else ['-m','rsapp.app']+sys.argv[1:]
        sys.exit(subprocess.call([str(exe),*args],cwd=root,env=env))
    except Exception as error:
        print(f'Startup failed: {error}',file=sys.stderr);sys.exit(1)
