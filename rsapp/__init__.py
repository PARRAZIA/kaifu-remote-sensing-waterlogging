"""遥感程序及本地GIS运行环境。"""
import importlib.util
import os
from pathlib import Path

# Windows上的其他GIS软件可能设置了不兼容的全局PROJ路径。
_spec=importlib.util.find_spec("rasterio")
if _spec and _spec.origin:
    _proj=Path(_spec.origin).parent/"proj_data"
    if (_proj/"proj.db").exists():
        os.environ["PROJ_DATA"]=str(_proj)
        os.environ["PROJ_LIB"]=str(_proj)
