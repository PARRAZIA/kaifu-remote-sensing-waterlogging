"""统一类别名称、颜色及项目资源位置。"""
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
NAMES={"AnnualCrop":"一年生作物","Forest":"森林","HerbaceousVegetation":"草本植被","Highway":"公路场景","Industrial":"工业区","Pasture":"牧场","PermanentCrop":"多年生作物","Residential":"居民区","River":"河流场景","SeaLake":"海洋或湖泊"}
COLORS=["#38a04c","#386ed2","#dba037","#a050aa","#f06e5a","#64b4be","#bebe46","#c85a78","#3cb4e6","#285a82"]
def class_name(name):
    return NAMES.get(name,name)
