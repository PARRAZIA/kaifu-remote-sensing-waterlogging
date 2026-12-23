from pathlib import Path
from PySide6.QtWidgets import QDialog,QVBoxLayout,QFormLayout,QLabel,QComboBox,QPushButton,QFileDialog,QMessageBox
from rsapp.clip import load_faces,clip_raster
from rsapp.presentation import ROOT

class ClipDialog(QDialog):
    def __init__(self,owner):
        super().__init__(owner);self.owner=owner;self.source=owner.image_path
        original=ROOT/'demo/sentinel2_sample.tif'
        if not original.exists():original=Path.home()/'Downloads/Changsha_S2_Median-0000000000-0000013568.tif'
        if original.exists():self.source=str(original)
        self.vector='';self.features=[]
        self.setWindowTitle('按行政区 / 矢量面裁剪');self.resize(720,430)
        layout=QVBoxLayout(self);form=QFormLayout();layout.addLayout(form)
        self.source_label=QLabel();self.source_label.setWordWrap(True);form.addRow('源影像',self.source_label)
        a=QPushButton('更换源TIFF…');a.clicked.connect(self.choose_source);form.addRow(a)
        self.vector_label=QLabel();self.vector_label.setWordWrap(True);form.addRow('边界文件',self.vector_label)
        b=QPushButton('选择GeoJSON面文件…');b.clicked.connect(self.choose_vector);form.addRow(b)
        self.face=QComboBox();form.addRow('行政区 / 面要素',self.face)
        self.rule=QComboBox();self.rule.addItem('像元中心落在面内（推荐）',False);self.rule.addItem('与边界相交的像元也保留',True);form.addRow('边界像元规则',self.rule)
        self.note=QLabel('保留全部波段、原始数据类型、像元分辨率与坐标系；面外设为无效。仅输出行政区与现有影像交集，不会补齐未覆盖地区。');self.note.setWordWrap(True);layout.addWidget(self.note)
        self.warning=QLabel();self.warning.setWordWrap(True);layout.addWidget(self.warning)
        save=QPushButton('选择输出文件并裁剪');save.clicked.connect(self.execute);layout.addWidget(save)
        self.source_label.setText(self.source or '请选择源影像')
        default=ROOT/'data/boundaries/changsha_local_wgs84.geojson'
        if default.exists():self.set_vector(str(default))

    def choose_source(self):
        path,_=QFileDialog.getOpenFileName(self,'选择要裁剪的原始影像',self.source,'GeoTIFF (*.tif *.tiff)')
        if path:self.source=path;self.source_label.setText(path)

    def choose_vector(self):
        path,_=QFileDialog.getOpenFileName(self,'选择行政区面','','GeoJSON (*.geojson *.json)')
        if path:
            try:self.set_vector(path)
            except Exception as error:QMessageBox.warning(self,'面文件读取失败',str(error))

    def set_vector(self,path):
        features,crs,note=load_faces(path);self.features=features;self.vector_crs=crs;self.vector=path;self.vector_label.setText(path);self.face.clear();self.face.addItem('所有面合并裁剪',-1)
        for i,f in enumerate(features):
            props=f.get('properties',{});name=next((props[k] for k in ('name','NAME','名称','市名','县名') if props.get(k)),f'面 {i+1}')
            self.face.addItem(str(name)+(f" ({props['adcode']})" if 'adcode' in props else ''),i)
        if len(features)==1:self.face.setCurrentIndex(1)
        self.warning.setText(f'边界坐标系：{crs}\n'+('本地长沙边界注明：GCJ-02近似反算，仅用于教学叠加，非测绘级边界。' if note else '请确认边界坐标系和影像一致的地理位置。'))

    def execute(self):
        if not self.source or not self.features:return QMessageBox.warning(self,'提示','请选择源影像与矢量面')
        target,_=QFileDialog.getSaveFileName(self,'保存行政区裁剪结果',str(ROOT/'changsha_admin_clip.tif'),'GeoTIFF (*.tif)')
        if not target:return
        if Path(target).resolve()==Path(self.source).resolve():return QMessageBox.warning(self,'提示','不能覆盖源影像')
        index=self.face.currentData();features=self.features if index==-1 else [self.features[index]]
        source=self.source;crs=self.vector_crs;rule=self.rule.currentData()
        self.accept()
        def done(result):QMessageBox.information(self.owner,'裁剪完成',f"{result['path']}\n{result['width']}×{result['height']}像元，{result['bands']}波段\n有效像元：{result['valid_pixels']:,}。通过打开影像或预处理加载。")
        self.owner.start(lambda progress:clip_raster(source,target,features,crs,rule,progress),done)
