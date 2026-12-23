import os
os.environ['QT_QPA_PLATFORM']='offscreen'
import rsapp,numpy as np
from rsapp.gis import density_hotspots
v=np.ones((10,10),bool);d=np.arange(100).reshape(10,10).astype(float)
h,m=density_hotspots(d,v,80)
assert np.sum(h>0)==20 and np.sum(h==2)==10
try:density_hotspots(np.zeros_like(d),v)
except ValueError:pass
else:raise AssertionError('empty density')
from PySide6.QtWidgets import QApplication
from rsapp.app import Window
from rsapp.gis_ui import GISDialog
app=QApplication([]);w=Window()
assert [a.text() for a in w.menuBar().actions()][:6]==['预处理','分类与提取','结果复核','统计图与评价','专题制图','热点与覆盖统计']
ui=GISDialog(w);assert ui.hotspot.currentData()==80 and '热点区' in ui.task.currentText()
assert ui.task.count()==2
assert [ui.task.itemData(i) for i in range(2)]==['kde','zonal']
assert '连接' not in w.layers
menu_actions=w.menuBar().actions()
menus=[a.menu() for a in menu_actions]
texts=[a.text() for menu in menus for a in menu.actions()]
assert not any('断裂' in t or '所点连接' in t for t in texts)
assert len(menus[5].actions())==2
ui.close();w.close()
print('PASS menu workflow order, hotspot controls, quantiles, empty data')
