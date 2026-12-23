"""Desktop workflow for existing-data waterlogging screening and saved screenshots."""
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (QCheckBox,QComboBox,QDialog,QFileDialog,QFormLayout,
    QHBoxLayout,QLabel,QListWidget,QMessageBox,QProgressBar,QPushButton,QScrollArea,
    QTextBrowser,QVBoxLayout,QWidget)

from rsapp.waterlogging import Options, sample_inputs


class ResultsDialog(QDialog):
    def __init__(self, result, parent=None):
        super().__init__(parent)
        self.result=result;self.folder=Path(result['folder']);self.screenshot_paths=[]
        self.setWindowTitle('城市内涝敏感区识别与分级管控 · 成果浏览')
        self.resize(1220,910)
        self.setStyleSheet('QDialog,QWidget {background:white;color:black;} QListWidget::item:selected {background:#dcebf1;color:black;}')
        layout=QVBoxLayout(self)
        m=result['metadata']
        title=QLabel(f"分析完成｜有效区 {m['effective_area_km2']:.3f} km²｜重点候选 {m['candidate_area_km2']:.3f} km²\n{self.folder}")
        title.setWordWrap(True);layout.addWidget(title)
        body=QHBoxLayout();layout.addLayout(body,1)
        self.pages=QListWidget();self.pages.setFixedWidth(250);body.addWidget(self.pages)
        self.paths=sorted((self.folder/'步骤成果图').glob('*.png'))
        for p in self.paths:self.pages.addItem(p.stem)
        scroll=QScrollArea();scroll.setWidgetResizable(True)
        self.image=QLabel();self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        scroll.setWidget(self.image);body.addWidget(scroll,1)
        self.pages.currentRowChanged.connect(self.show_page)
        controls=QHBoxLayout();layout.addLayout(controls)
        self.capture_status=QLabel('成果图已保存；正在保存各步骤界面截图…');controls.addWidget(self.capture_status,1)
        button=QPushButton('查看报告与建议');button.clicked.connect(self.show_report);controls.addWidget(button)
        if result.get('final_dir') or (self.folder/'最终展示成果').is_dir():
            button=QPushButton('打开精简成果');button.clicked.connect(
                lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(str(result.get('final_dir',self.folder/'最终展示成果')))))
            controls.addWidget(button)
        button=QPushButton('打开成果目录');button.clicked.connect(lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.folder))));controls.addWidget(button)
        self.pages.setCurrentRow(0)
        self.capture_index=0;self.capture_running=True
        self.capture_started=False

    def showEvent(self,event):
        super().showEvent(event)
        if not self.capture_started:
            self.capture_started=True
            QTimer.singleShot(250,self.capture_next)

    def show_page(self,index):
        if 0<=index<len(self.paths):
            pix=QPixmap(str(self.paths[index]))
            ratio=self.devicePixelRatioF()
            pix=pix.scaled(int(890*ratio),int(690*ratio),Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation)
            pix.setDevicePixelRatio(ratio)
            self.image.setPixmap(pix)

    def capture_next(self):
        if self.capture_index>=len(self.paths):
            import json
            self.capture_running=False
            self.pages.setCurrentRow(min(7,len(self.paths)-1))
            self.capture_status.setText(f'已保存 {len(self.paths)} 张成果图和 {len(self.screenshot_paths)} 张步骤界面截图')
            (self.folder/'界面截图'/'截图清单.json').write_text(json.dumps(dict(
                result_images=[str(p) for p in self.paths],window_screenshots=self.screenshot_paths,
                capture_method='PySide6 QWidget.grab of visible result dialog pages'),ensure_ascii=False,indent=2),encoding='utf-8')
            return
        self.pages.setCurrentRow(self.capture_index)
        self.capture_status.setText(f'正在保存步骤界面截图 {self.capture_index+1}/{len(self.paths)}')
        QTimer.singleShot(100,self.save_capture)

    def save_capture(self):
        shotdir=self.folder/'界面截图';shotdir.mkdir(exist_ok=True)
        path=shotdir/(self.paths[self.capture_index].stem+'_界面截图.png')
        if self.grab().save(str(path)):self.screenshot_paths.append(str(path))
        self.capture_index+=1
        QTimer.singleShot(50,self.capture_next)

    def show_report(self):
        dialog=QDialog(self);dialog.setWindowTitle('分析报告与管控建议');dialog.resize(900,760)
        layout=QVBoxLayout(dialog);view=QTextBrowser()
        view.setMarkdown((self.folder/'分析报告与管控建议.md').read_text(encoding='utf-8'))
        layout.addWidget(view);dialog.exec()

    def reject(self):
        if self.capture_running:
            self.capture_status.setText('正在自动保存步骤界面截图，请稍候…');return
        super().reject()


class WaterloggingDialog(QDialog):
    def __init__(self, owner):
        super().__init__(owner);self.owner=owner;self.worker=None
        self.setWindowTitle('城市内涝敏感区识别与分级管控')
        self.resize(900,810)
        self.setStyleSheet('QDialog,QWidget {background:white;color:black;} QComboBox {padding:5px;}')
        layout=QVBoxLayout(self)
        help=QLabel('使用已有DEM、分类、水体掩膜与研究区边界 → 双路径低地识别 → 敏感程度分级 → 管控建议。\n自动保存每步成果图、界面截图、专题图、统计表和矢量。当前模块分析静态空间条件。')
        help.setWordWrap(True);layout.addWidget(help)
        form=QFormLayout();layout.addLayout(form)
        self.source=QComboBox();self.source.addItem('已完成的开福区成果（推荐）','saved')
        if owner.labels is not None:self.source.addItem('使用主窗口当前分类与已提取水体','current')
        form.addRow('分类 / 水体来源',self.source)
        self.inputs=sample_inputs();self.labels={}
        for key,title in [('dem','DEM（建议含周边地形）'),('classification','分类栅格'),('water','水体掩膜（0背景、1水体）'),('boundary','研究区边界（WGS84面）'),('classes_json','分类类别表JSON')]:
            widget=QWidget();row=QHBoxLayout(widget);row.setContentsMargins(0,0,0,0)
            label=QLabel();label.setWordWrap(True);row.addWidget(label,1);self.labels[key]=label
            button=QPushButton('选择…');button.clicked.connect(lambda checked=False,k=key:self.choose(k));row.addWidget(button)
            form.addRow(title,widget)
        self.parameters={}
        choices=[
          ('tpi_limit','局部相对高程阈值',[('TPI＜0.5米（推荐）',.5),('TPI＜0米（对照原F500）',0.),('TPI＜1米（较宽松）',1.)]),
          ('slope_limit','低缓坡度阈值',[('≤2°（推荐）',2.),('≤3°',3.),('≤5°',5.)]),
          ('water_distance','滨水距离',[('≤500米（推荐）',500.),('≤300米',300.),('≤250米',250.)]),
          ('water_min_area','距离参照水体',[('主要水体：连通面积≥0.225 km²',225000.),('连通面积≥0.045 km²',45000.),('全部有效预测水体',0.)]),
          ('tpi_window','TPI邻域边长',[('约600米（推荐）',600.),('约300米',300.),('约1000米',1000.)]),
          ('min_patch_pixels','最小候选斑块',[('4个分析像元（推荐）',4),('9个分析像元',9),('保留全部候选',1)]),
          ('grid_size','分区统计网格',[('500米（推荐）',500.),('250米',250.),('1000米',1000.)])]
        for key,title,items in choices:
            combo=QComboBox()
            for name,value in items:combo.addItem(name,value)
            self.parameters[key]=combo;form.addRow(title,combo)
        self.note=QLabel('分析网格为30米。建设覆盖使用居民区/工业区场景代理；不推算实际人口或积水深度。\n默认TPI＜0.5米；原F500脚本实际使用TPI＜0米，可在下拉菜单中选择对照，原有成果不被覆盖。')
        self.note.setWordWrap(True);layout.addWidget(self.note)
        self.progress=QProgressBar();layout.addWidget(self.progress)
        self.status=QLabel('请核对输入资料和参数');self.status.setWordWrap(True);layout.addWidget(self.status)
        self.run=QPushButton('选择输出目录并运行（自动保存全部步骤）');self.run.clicked.connect(self.execute);layout.addWidget(self.run)
        self.source.currentIndexChanged.connect(self.refresh)
        self.refresh()

    def refresh(self):
        for k,label in self.labels.items():
            p=Path(self.inputs[k]);label.setText(str(p));label.setToolTip(str(p))
            label.setStyleSheet('color:black;' if p.is_file() else 'color:#ae3e32;')
        if self.source.currentData()=='current':
            self.labels['classification'].setText('将使用主窗口当前分类（运行时保存输入快照）')
            self.labels['water'].setText('将使用主窗口已提取的河流水体掩膜')
            self.labels['classes_json'].setText('将使用主窗口类别表')

    def choose(self,key):
        filters='GeoTIFF (*.tif *.tiff)' if key in ('dem','classification','water') else 'JSON (*.geojson *.json)'
        path,_=QFileDialog.getOpenFileName(self,'选择输入文件',str(Path(self.inputs[key]).parent),filters)
        if path:self.inputs[key]=path;self.refresh()

    def prepare_inputs(self,folder):
        inputs=self.inputs.copy()
        if self.source.currentData()=='current':
            import numpy as np
            import rasterio
            owner=self.owner;owner.remember_linear()
            mask=owner.linear_layers.get('rivers')
            if owner.labels is None or mask is None:raise ValueError('请先完成主窗口的分类和河流水体提取')
            snapshots=Path(folder)/'输入快照';snapshots.mkdir(parents=True,exist_ok=True)
            p=owner.profile.copy();p.update(driver='GTiff',count=1,dtype='uint16',nodata=65535,compress='deflate')
            inputs['classes']=list(owner.classes)
            for key,a in [('classification',owner.labels),('water',np.asarray(mask,dtype=np.uint8))]:
                path=snapshots/(key+'.tif')
                with rasterio.open(path,'w',**p) as dst:dst.write(np.where(owner.valid,a,65535).astype('uint16'),1)
                inputs[key]=str(path)
        return inputs

    def execute(self):
        if self.worker and self.worker.isRunning():return
        parent=QFileDialog.getExistingDirectory(self,'选择输出父目录（将新建独立成果文件夹）')
        if not parent:return
        folder=Path(parent)/('内涝敏感区分级管控_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        try:
            inputs=self.prepare_inputs(folder)
            options=Options(**{k:widget.currentData() for k,widget in self.parameters.items()})
        except Exception as exc:
            QMessageBox.warning(self,'输入检查',str(exc));return
        self.grab().save(str(self._parameter_shot(folder)))
        from rsapp.app import Worker
        from rsapp.waterlogging import run_screening
        self.worker=Worker(lambda progress:run_screening(inputs,folder,options,progress))
        self.run.setEnabled(False);self.source.setEnabled(False)
        self.status.setText('正在计算并保存成果图，请等待…')
        self.worker.progress.connect(self.progress.setValue)
        self.worker.failed.connect(lambda message:(self.status.setText('分析失败：'+message),QMessageBox.warning(self,'分析失败',message)))
        self.worker.done.connect(self.show_results)
        self.worker.finished.connect(lambda:(self.run.setEnabled(True),self.source.setEnabled(True)))
        self.worker.start()

    @staticmethod
    def _parameter_shot(folder):
        path=Path(folder)/'界面截图';path.mkdir(parents=True,exist_ok=True)
        return path/'00_输入参数界面.png'

    def show_results(self,result):
        import json
        (Path(result['folder'])/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        self.status.setText('分析完成：'+result['folder'])
        self.results=ResultsDialog(result,self);self.results.exec()

    def reject(self):
        if self.worker and self.worker.isRunning():
            QMessageBox.information(self,'正在分析','正在保存成果，请等待分析完成后关闭');return
        super().reject()
