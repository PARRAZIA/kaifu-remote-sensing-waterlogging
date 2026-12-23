"""Parameter and result dialogs for GIS tools, computation runs on a worker thread."""
from pathlib import Path
from datetime import datetime
from PySide6.QtCore import Qt,QUrl
from PySide6.QtGui import QPixmap,QDesktopServices
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QFormLayout,QComboBox,QSpinBox,QLineEdit,QPushButton,QLabel,QFileDialog,QMessageBox,QCheckBox,QProgressBar,QScrollArea,QWidget)

TASKS=[('热点区分析（密度高值区）','kde'),('分区地表覆盖统计','zonal')]

class GISDialog(QDialog):
    def __init__(self,owner,task='kde'):
        super().__init__(owner);self.owner=owner;self.worker=None
        self.setWindowTitle('热点与覆盖统计');self.resize(650,680)
        layout=QVBoxLayout(self)
        help=QLabel('分类结果 → 地理空间分析 → 地图、统计表与参数记录\n所有距离与面积统一在局地UTM网格计算；分析不会修改当前成果。')
        help.setWordWrap(True);layout.addWidget(help)
        self.form=QFormLayout();layout.addLayout(self.form)
        self.task=QComboBox()
        for label,key in TASKS:self.task.addItem(label,key)
        self.task.setCurrentIndex(next(i for i,(_,k) in enumerate(TASKS) if k==task));self.form.addRow('分析功能',self.task)
        self.category=QComboBox()
        for i,name in enumerate(owner.classes,1):
            from rsapp.presentation import class_name
            self.category.addItem(class_name(name),i)
        if 'Residential' in owner.classes:self.category.setCurrentIndex(owner.classes.index('Residential'))
        self.add('category','目标类别',self.category)
        self.bandwidth=QSpinBox();self.bandwidth.setRange(10,50000);self.bandwidth.setValue(500);self.bandwidth.setSuffix(' m (σ)');self.add('bandwidth','高斯核带宽',self.bandwidth)
        self.hotspot=QComboBox()
        for label,value in [('高值前20%（推荐）',80),('高值前10%（更集中）',90),('高值前30%（更宽泛）',70)]:self.hotspot.addItem(label,value)
        self.add('hotspot','热点区划分',self.hotspot)
        self.minimum=QSpinBox();self.minimum.setRange(1,1000000);self.minimum.setValue(4);self.add('minimum','斑块最小像元数',self.minimum)
        self.cell=QSpinBox();self.cell.setRange(50,100000);self.cell.setValue(1000);self.cell.setSuffix(' m');self.add('cell','统计网格边长',self.cell)
        self.target=QComboBox();self.target.addItem('道路掩膜','roads');self.target.addItem('河流水体掩膜','rivers');self.add('target','距离参照目标',self.target)
        self.edges=QLineEdit('100,300,500');self.add('edges','环带外边界（米）',self.edges)
        self.points=QLineEdit();self.points.setPlaceholderText('留空：从居民区等目标类别生成斑块中心');self.add_path('points','可选点CSV',self.points,'CSV (*.csv)')
        self.weight=QLineEdit();self.weight.setPlaceholderText('留空每点权重1；人口分析请填人口列名');self.add('weight','人口权重字段',self.weight)
        self.zones=QLineEdit();self.zones.setPlaceholderText('留空：生成规则网格');self.add_path('zones','可选分区GeoJSON',self.zones,'GeoJSON (*.geojson *.json)')
        self.second=QLineEdit();self.add_path('second','第二期分类栅格',self.second,'GeoTIFF (*.tif *.tiff)')
        self.confirm=QCheckBox('确认两期类别编号含义一致，且为可比较时期的分类成果');self.add('confirm','类别体系确认',self.confirm)
        self.roi=QCheckBox('使用当前框选范围（未勾选则分析全图）');self.roi.setEnabled(owner.roi is not None);self.roi.setChecked(owner.roi is not None);layout.addWidget(self.roi)
        self.note=QLabel();self.note.setWordWrap(True);layout.addWidget(self.note)
        self.progress=QProgressBar();layout.addWidget(self.progress)
        self.run=QPushButton('选择输出目录并开始分析');self.run.clicked.connect(self.execute);layout.addWidget(self.run)
        self.task.currentIndexChanged.connect(self.update_fields);self.update_fields()

    def add(self,key,label,widget):
        self.form.addRow(label,widget)
        if not hasattr(self,'fields'):self.fields={}
        self.fields[key]=widget

    def add_path(self,key,label,edit,filter):
        from PySide6.QtWidgets import QHBoxLayout
        group=QWidget();bar=QHBoxLayout(group);bar.setContentsMargins(0,0,0,0);bar.addWidget(edit)
        button=QPushButton('浏览…');bar.addWidget(button)
        def choose():
            path,_=QFileDialog.getOpenFileName(self,label,'',filter)
            if path:edit.setText(path)
        button.clicked.connect(choose);self.add(key,label,group)

    def update_fields(self):
        kind=self.task.currentData()
        visible=dict(kde=['category','bandwidth','hotspot','minimum','points','weight'],zonal=['cell','zones'],buffer=['target','edges'],roads=['cell'],patches=['category','minimum'],change=['second','confirm'])[kind]
        for key,widget in self.fields.items():self.form.setRowVisible(widget,key in visible)
        self.note.setText(dict(kde='按有效范围内正密度像元分位数划分热点/核心热点；不是Gi*显著性检验。同值会使实际占比偏离设定。CSV格式：longitude,latitude,population（WGS84经纬度）。未提供人口权重时仅表示聚落/事件点集聚。带宽越大越平滑；研究区边缘不做密度补偿。',zonal='分区GeoJSON采用WGS84，且多边形不重叠；分类统计单列未知类别，不对类别编码求平均。',buffer='按掩膜像元中心至目标像元中心的最近距离划分不重叠环带，排除目标自身；不是距河流中心线或精确河岸的距离。',roads='基于提取道路的骨架中心线统计长度。分母为网格内有效研究区面积；候选道路应先人工复核。',patches='采用8邻域连通；斑块数量和面积对分类网格、阈值及错分敏感。',change='第二期自动最近邻重投影到当前分析网格，仅统计两期共同有效且非未知的像元；不能自动确认类别语义。')[kind])

    def execute(self):
        from rsapp.app import Worker
        from rsapp.gis import run_analysis
        if self.worker and self.worker.isRunning():return
        owner=self.owner;kind=self.task.currentData()
        if owner.rgb is None:return QMessageBox.warning(self,'提示','请先打开影像')
        if kind not in ('kde','roads') or (kind=='kde' and not self.points.text().strip()):
            if owner.labels is None:return QMessageBox.warning(self,'提示','该分析需要分类结果')
        if kind=='change' and (not self.confirm.isChecked() or not self.second.text().strip()):return QMessageBox.warning(self,'提示','请选择第二期分类并确认类别体系')
        if self.weight.text().strip() and kind=='kde' and not self.points.text().strip():return QMessageBox.warning(self,'提示','人口权重需要点CSV，不能由分类推算人口')
        try:
            options=dict(hotspot_percentile=self.hotspot.currentData(),input_image=owner.image_path,model_source=getattr(owner,'model_source','unknown'),class_id=self.category.currentData() or 1,bandwidth=self.bandwidth.value(),min_pixels=self.minimum.value(),cell=self.cell.value(),target=self.target.currentData(),edges=[float(x.strip()) for x in self.edges.text().split(',')],points_path=self.points.text().strip(),weight_field=self.weight.text().strip(),zones_path=self.zones.text().strip(),second_path=self.second.text().strip())
        except ValueError:return QMessageBox.warning(self,'提示','环带请输入英文逗号分隔的数字')
        folder=QFileDialog.getExistingDirectory(self,'选择GIS分析输出父目录')
        if not folder:return
        folder=Path(folder)/(kind+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        owner.remember_linear()
        labels=None if owner.labels is None else owner.labels.copy();valid=owner.valid.copy();profile=owner.profile.copy();layers={k:m.copy() for k,m in owner.linear_layers.items()};classes=list(owner.classes);roi=owner.roi if self.roi.isChecked() else None
        self.worker=Worker(lambda progress:run_analysis(kind,labels,valid,profile,layers,classes,folder,options,roi,progress))
        self.run.setEnabled(False);self.task.setEnabled(False)
        self.worker.progress.connect(self.progress.setValue)
        self.worker.failed.connect(lambda error:QMessageBox.warning(self,'分析失败',error))
        self.worker.done.connect(self.show_result)
        self.worker.finished.connect(lambda:(self.run.setEnabled(True),self.task.setEnabled(True)))
        self.worker.start()

    def show_result(self,result):
        dialog=QDialog(self);dialog.setWindowTitle(result['title']);dialog.resize(1050,850)
        layout=QVBoxLayout(dialog)
        label=QLabel(f"分析完成：{result['rows']}条统计记录\n{result['folder']}");label.setWordWrap(True);layout.addWidget(label)
        scroll=QScrollArea();scroll.setWidgetResizable(True);body=QWidget();items=QVBoxLayout(body)
        for filename in ('hotspots.png','map.png','chart.png'):
            path=Path(result['folder'])/filename
            if path.exists():
                image=QLabel();image.setPixmap(QPixmap(str(path)).scaledToWidth(960,Qt.TransformationMode.SmoothTransformation));items.addWidget(image)
        scroll.setWidget(body);layout.addWidget(scroll,1)
        button=QPushButton('打开结果目录（GeoTIFF、CSV、PNG、PDF、参数）');button.clicked.connect(lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(result['folder'])));layout.addWidget(button)
        dialog.exec()

    def reject(self):
        if self.worker and self.worker.isRunning():
            QMessageBox.information(self,'正在分析','请等待任务完成后关闭窗口');return
        super().reject()
