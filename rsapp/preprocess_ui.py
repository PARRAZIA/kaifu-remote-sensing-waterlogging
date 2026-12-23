"""Dropdown based RGB preparation and georeferenced windowed export."""
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.enums import Resampling
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage,QPixmap
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QFormLayout,QComboBox,QLabel,QPushButton,QHBoxLayout,QFileDialog,QMessageBox)

MODES=[('百分位拉伸 2–98%（显示增强）','p2'),('百分位拉伸 1–99%','p1'),('最小—最大拉伸','minmax'),('保持8位原始值（不拉伸）','raw'),('Sentinel-2 DN 0–2750（训练匹配）','dn'),('Sentinel-2 反射率 0–0.275（训练匹配）','reflectance')]

def convert_rgb(data,valid,mode):
    if not valid.any(): raise ValueError('选择范围内没有有效像元')
    if mode=='raw' and data.dtype!=np.uint8:raise ValueError('保持原始值仅适用于8位影像；请为浮点或16位影像选择拉伸或训练匹配')
    out=np.zeros(data.shape,np.uint8)
    for i,band in enumerate(data):
        if mode=='raw':out[i]=band;continue
        if mode in ('dn','reflectance'):
            low,high=0,2750 if mode=='dn' else .275
            scaled=np.clip((band.astype(float)-low)/(high-low),0,1)*254+1
        else:
            vals=band[valid]
            low,high=np.percentile(vals,[2,98] if mode=='p2' else [1,99]) if mode in ('p2','p1') else (vals.min(),vals.max())
            scaled=np.clip((band.astype(float)-low)/max(float(high-low),1e-12),0,1)*255
        out[i]=np.nan_to_num(scaled,nan=0,posinf=255,neginf=0).astype(np.uint8)
    out[:,~valid]=0
    return np.moveaxis(out,0,-1)

def prepare(path,bands,mode,rect=None,preview=False):
    with rasterio.open(path) as src:
        window=Window(*rect) if rect else Window(0,0,src.width,src.height)
        if window.col_off<0 or window.row_off<0 or window.width<1 or window.height<1 or window.col_off+window.width>src.width or window.row_off+window.height>src.height:raise ValueError('裁剪范围超出原始影像')
        kw=dict(window=window)
        if preview:
            scale=min(1,520/max(window.width,window.height));kw['out_shape']=(3,max(1,int(window.height*scale)),max(1,int(window.width*scale)))
            kw['resampling']=Resampling.nearest
        data=src.read(bands,**kw);valid=np.all(src.read_masks(bands,**kw)>0,axis=0)&np.all(np.isfinite(data),axis=0)
        p=src.profile.copy();p.update(width=int(window.width),height=int(window.height),transform=src.window_transform(window))
    return convert_rgb(data,valid,mode),valid,p

def save_prepared(source,target,bands,mode,rect=None):
    if Path(source).resolve()==Path(target).resolve():raise ValueError('请另存为新文件，不能覆盖原影像')
    rgb,valid,p=prepare(source,bands,mode,rect)
    p.update(driver='GTiff',count=3,dtype='uint8',nodata=None,compress='deflate')
    with rasterio.open(target,'w',**p) as dst:
        dst.write(np.moveaxis(rgb,-1,0));dst.write_mask(valid.astype('uint8')*255)
        dst.update_tags(SOURCE=str(source),SOURCE_BANDS=','.join(map(str,bands)),SCALING=mode,CROP=str(rect or 'full'),STRETCH_SCOPE='selected output window')
        for i,name in enumerate(('Red','Green','Blue'),1):dst.set_band_description(i,name)
    return str(target)

class PreprocessDialog(QDialog):
    def __init__(self,owner):
        super().__init__(owner);self.owner=owner;self.path=owner.image_path
        self.setWindowTitle('影像预处理 · 波段、拉伸与裁剪');self.resize(780,780)
        layout=QVBoxLayout(self);self.info=QLabel();self.info.setWordWrap(True);layout.addWidget(self.info)
        self.form=QFormLayout();layout.addLayout(self.form)
        self.preset=QComboBox();self.form.addRow('波段组合',self.preset)
        self.channels=[]
        for name in ('红通道 R','绿通道 G','蓝通道 B'):
            combo=QComboBox();self.channels.append(combo);self.form.addRow(name,combo)
        self.stretch=QComboBox()
        for label,key in MODES:self.stretch.addItem(label,key)
        self.form.addRow('像元显示转换',self.stretch)
        self.crop=QComboBox();self.form.addRow('裁剪范围',self.crop)
        self.summary=QLabel();self.summary.setWordWrap(True);layout.addWidget(self.summary)
        self.preview=QLabel('点击“更新预览”查看效果');self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter);self.preview.setMinimumHeight(270);layout.addWidget(self.preview,1)
        note=QLabel('预览为抽样近似；导出保留选定范围原始像元分辨率。显示拉伸不保证分类更准确。训练匹配仅适用于对应Sentinel-2数据尺度。');note.setWordWrap(True);layout.addWidget(note)
        bar=QHBoxLayout();layout.addLayout(bar)
        change=QPushButton('更换源影像…');change.clicked.connect(self.choose_source);bar.addWidget(change)
        view=QPushButton('更新预览');view.clicked.connect(self.update_preview);bar.addWidget(view)
        save=QPushButton('另存为RGB GeoTIFF…');save.clicked.connect(self.export);bar.addWidget(save)
        self.preset.currentIndexChanged.connect(self.apply_preset)
        self.crop.currentIndexChanged.connect(self.update_summary)
        self.load_metadata()

    def load_metadata(self):
        with rasterio.open(self.path) as src:
            if src.count<3:raise ValueError('需要至少3个波段的影像')
            self.width,self.height=src.width,src.height
            descriptions=src.descriptions;dtype=src.dtypes[0]
            self.info.setText(f'{Path(self.path).name}\n{src.width} × {src.height}像元 · {src.count}波段 · {dtype} · {src.crs or "无坐标系"}')
            self.preset.blockSignals(True);self.preset.clear()
            self.preset.addItem('前三波段 RGB (1,2,3)',(1,2,3))
            if src.count>=4:self.preset.addItem('按B1…顺序的真彩色 (3,2,1)',(3,2,1))
            if src.count>=4:self.preset.addItem('按B1…顺序的近红外假彩色 (4,3,2)',(4,3,2))
            if src.count>=6:
                self.preset.addItem('六波段 B2/B3/B4/B8/B11/B12：真彩色 (3,2,1)',(3,2,1))
                self.preset.addItem('六波段 B2/B3/B4/B8/B11/B12：植被假彩色 (4,3,2)',(4,3,2))
                self.preset.addItem('六波段 B2/B3/B4/B8/B11/B12：短波红外 (6,5,4)',(6,5,4))
            self.preset.addItem('自选波段（从下方列表选择）',None)
            for channel in self.channels:
                channel.clear()
                for i,desc in enumerate(descriptions,1):channel.addItem(f'波段 {i}'+(f' · {desc}' if desc else ''),i)
            self.preset.blockSignals(False)
            self.stretch.setCurrentIndex(3 if dtype=='uint8' else 0)
            self.crop.clear();self.crop.addItem('整幅影像',None)
            if Path(self.path).resolve()==Path(self.owner.image_path).resolve() and self.owner.roi:
                self.crop.addItem('使用当前鼠标框选范围',tuple(self.owner.roi))
            for size in (256,512,1024,2048):
                if size<=min(src.width,src.height):self.crop.addItem(f'中心裁剪 {size} × {size}',((src.width-size)//2,(src.height-size)//2,size,size))
            hw,hh=max(1,src.width//2),max(1,src.height//2)
            for name,x,y in [('左上',0,0),('右上',src.width-hw,0),('左下',0,src.height-hh),('右下',src.width-hw,src.height-hh)]:self.crop.addItem(f'{name}四分之一区域',(x,y,hw,hh))
        self.apply_preset();self.update_summary()

    def apply_preset(self):
        bands=self.preset.currentData()
        for i,channel in enumerate(self.channels):
            channel.setEnabled(bands is None)
            if bands:channel.setCurrentIndex(bands[i]-1)

    def update_summary(self):
        rect=self.crop.currentData()
        if rect:self.summary.setText(f'导出范围：起点({rect[0]}, {rect[1]})，宽{rect[2]} × 高{rect[3]}像元')
        else:self.summary.setText('导出整幅影像；需要任意范围时，先在主界面鼠标框选，再打开预处理。')

    def choose_source(self):
        path,_=QFileDialog.getOpenFileName(self,'选择预处理源影像','','GeoTIFF (*.tif *.tiff)')
        if path:
            old=self.path;self.path=path
            try:self.load_metadata();self.preview.clear()
            except Exception as error:self.path=old;self.load_metadata();QMessageBox.warning(self,'提示',str(error))

    def parameters(self):return tuple(c.currentData() for c in self.channels),self.stretch.currentData(),self.crop.currentData()

    def update_preview(self):
        try:
            rgb,_,_=prepare(self.path,*self.parameters(),preview=True)
            rgb=np.ascontiguousarray(rgb);img=QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],QImage.Format.Format_RGB888).copy()
            self.preview.setPixmap(QPixmap.fromImage(img).scaled(700,340,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation))
        except Exception as error:QMessageBox.warning(self,'预览失败',str(error))

    def export(self):
        target,_=QFileDialog.getSaveFileName(self,'另存预处理RGB影像',str(Path(self.path).with_name(Path(self.path).stem+'_RGB.tif')),'GeoTIFF (*.tif)')
        if not target:return
        source=self.path;bands,mode,rect=self.parameters()
        if Path(target).resolve()==Path(source).resolve():return QMessageBox.warning(self,'提示','请另存为新文件，不能覆盖源影像')
        self.accept()
        def operation(progress):
            progress(10);path=save_prepared(source,target,bands,mode,rect);progress(100);return path
        self.owner.start(operation,lambda path:QMessageBox.information(self.owner,'预处理完成',f'已保存：{path}\n原始像元分辨率与空间参考已保留。可通过“打开影像”加载结果。'))
