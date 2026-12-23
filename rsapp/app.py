import sys
import json
import csv
from pathlib import Path
import numpy as np
from PySide6.QtCore import QThread, Signal, Qt, QProcess, QTimer
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import (QApplication,QMainWindow,QFileDialog,QLabel,QPushButton,
    QWidget,QVBoxLayout,QHBoxLayout,QComboBox,QTableWidget,QTableWidgetItem,QMessageBox,QProgressBar,
    QCheckBox,QSlider,QInputDialog,QPlainTextEdit,QDialog,QFormLayout,QSpinBox,QScrollArea,QHeaderView,QTextBrowser)
from rsapp.core import read_image,load_classifier,classify,write_raster,segment,propose_connections
from rsapp.canvas import Canvas
from rsapp.presentation import ROOT, COLORS, class_name
from rsapp.analysis import evaluate, vectorize, statistics

class Worker(QThread):
    done=Signal(object)
    failed=Signal(str)
    progress=Signal(int)
    def __init__(self,operation):
        super().__init__()
        self.operation=operation
    def run(self):
        try:
            self.done.emit(self.operation(self.progress.emit))
        except Exception as error:
            self.failed.emit(str(error))

class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("遥感智能识别与复核 · 原图对照")
        self.resize(1350,900)
        self.rgb=None
        self.labels=None
        self.rows=[]
        self.classes=[]
        self.undo=[]
        self.worker=None
        self.image_path=""
        self.buttons=[]
        self.segmentation_mask_undo=[]
        self.edit_mask=False
        self.region_start=None
        self.reference_report=None
        self.linear_layers={}
        self.active_target=None
        self.roi=None
        self.bands=(1,2,3)
        self.stretch=False
        self.last_directory=str(Path.cwd())
        base=QWidget()
        self.setCentralWidget(base)
        layout=QVBoxLayout(base)
        quick=QHBoxLayout()
        layout.addLayout(quick)
        for title,method in [("打开影像",self.open_image),("预处理",self.preprocess),("框选统计",self.select_region),("全图统计",self.full_statistics),("专题制图",self.thematic_dialog),("热点区",lambda:self.gis_dialog("kde")),("导出成果",self.export)]:
            button=QPushButton(title)
            button.clicked.connect(method)
            quick.addWidget(button)
            self.buttons.append(button)
        quick.addStretch()
        bar=QHBoxLayout()
        layout.addLayout(bar)
        for title,actions in [
            ("预处理",[("打开影像",self.open_image),("打开项目",self.load_project),("波段、拉伸与裁剪",self.preprocess),("按行政区 / 矢量面裁剪",self.clip_dialog),("Sentinel-2训练匹配RGB",self.matched_rgb)]),
            ("分类与提取",[("运行地物分类",self.run_classify),("运行水体分割",self.run_segment),("提取道路候选",self.extract_roads),("提取河流水体",self.extract_rivers),("多光谱水体辅助提取",self.extract_spectral),("导入掩膜",self.import_mask),("批量分类",self.batch_classify)]),
            ("结果复核",[("清理掩膜",self.clean_mask),("修改类别",self.correct),("撤销类别",self.restore),("编辑掩膜",self.toggle_edit),("撤销掩膜",self.undo_mask)]),
            ("统计图与评价",[("框选范围与统计",self.select_region),("清除框选范围",self.clear_region),("全图分类统计图",self.full_statistics),("当前范围分类统计图",self.statistics_chart),("参考标注评价",self.evaluate_result)]),
            ("专题制图",[("地物分类专题制图",self.thematic_dialog)]),
            ("热点与覆盖统计",[("热点区分析",lambda:self.gis_dialog("kde")),("分区地表覆盖统计",lambda:self.gis_dialog("zonal"))]),
            ("保存与导出",[("保存项目",self.save_project),("导出综合成果",self.export),("导出道路河流线与栅格",self.export_linear)]),
            ("模型与训练",[("训练模型",self.train_dialog)]),
            ("内涝分级管控",[("城市内涝敏感区识别与分级管控",self.waterlogging_dialog)]),
            ("帮助",[("完整使用手册",self.show_help)])]:
            menu=self.menuBar().addMenu(title)
            for text,method in actions:
                action=menu.addAction(text)
                action.triggered.connect(method)
                self.buttons.append(action)
        bar.addWidget(QLabel("分类模型"))
        self.classifier_selector=QComboBox()
        self.classifier_selector.addItems(["MobileNetV3-Small · 本地训练","ResNet18 · 公开EuroSAT微调","融合 · MobileNet + ResNet18","自选分类权重…"])
        bar.addWidget(self.classifier_selector,1)
        classify_button=QPushButton("运行分类")
        classify_button.clicked.connect(self.run_classify)
        self.buttons.append(classify_button)
        bar.addWidget(classify_button)
        bar.addWidget(QLabel("分类窗口"))
        self.tile_selector=QComboBox()
        self.tile_selector.addItems(["64","4","8","16","32"])
        bar.addWidget(self.tile_selector)
        bar.addWidget(QLabel("分割模型"))
        self.segment_selector=QComboBox()
        self.segment_selector.addItem("轻量U-Net · 水体")
        self.segment_selector.addItem("UNet++ · 六波段Sentinel-2预训练")
        self.segment_selector.addItem("自选分割模型…")
        bar.addWidget(self.segment_selector,1)
        segment_button=QPushButton("运行分割")
        segment_button.clicked.connect(self.run_segment)
        self.buttons.append(segment_button)
        bar.addWidget(segment_button)
        self.view=Canvas()
        self.view.clicked.connect(self.canvas_click)
        self.view.moved.connect(self.show_coordinate)
        self.view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.view.setMinimumHeight(300)
        panels=QHBoxLayout()
        original_layout=QVBoxLayout()
        result_layout=QVBoxLayout()
        original_layout.addWidget(QLabel("原始影像 · 滚轮缩放，拖动平移"))
        result_layout.addWidget(QLabel("识别结果 · 点选图块查看解释"))
        self.original_view=Canvas()
        self.original_view.regionSelected.connect(self.region_statistics)
        self.view.regionSelected.connect(self.region_statistics)
        original_layout.addWidget(self.original_view)
        result_layout.addWidget(self.view)
        panels.addLayout(original_layout)
        panels.addLayout(result_layout)
        layout.addLayout(panels,2)
        self.description=QLabel("打开一幅连续影像，选择地表分类或水体分割。分类采用64像素上下文，细网格也保留上下文。")
        self.description.setWordWrap(True)
        layout.addWidget(self.description)
        self.legend=QLabel()
        self.legend.setWordWrap(True)
        layout.addWidget(self.legend)
        demo_buttons=QHBoxLayout()
        for title,method in [("分类样本演示",lambda:self.load_project(str(ROOT/"demo/classification_project.json"))),
                             ("水体分割演示",self.water_demo)]:
            button=QPushButton(title)
            button.clicked.connect(method)
            self.buttons.append(button)
            demo_buttons.addWidget(button)
        layout.addLayout(demo_buttons)
        controls=QHBoxLayout()
        layout.insertLayout(3,controls)
        self.layers={}
        for name in ("分类","分割","困难区域"):
            checkbox=QCheckBox(name)
            checkbox.setChecked(name!="困难区域")
            checkbox.toggled.connect(self.redraw)
            self.layers[name]=checkbox
            controls.addWidget(checkbox)
        self.opacity=QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(0,100)
        self.opacity.setValue(45)
        self.opacity.valueChanged.connect(self.redraw)
        controls.addWidget(QLabel("叠加透明度"))
        controls.addWidget(self.opacity)
        fit_button=QPushButton("适应窗口")
        fit_button.clicked.connect(lambda:(self.view.fit_image(),self.original_view.fit_image()))
        controls.addWidget(fit_button)
        self.choice=QComboBox()
        layout.addWidget(self.choice)
        self.table=QTableWidget(0,5)
        self.table.setHorizontalHeaderLabels(["x","y","类别","模型分数","第二候选"])
        self.table.setMaximumHeight(190)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setAlternatingRowColors(True)
        table_toggle=QCheckBox("显示图块明细（点选影像查看对应类别）")
        table_toggle.setChecked(True)
        table_toggle.toggled.connect(self.table.setVisible)
        layout.addWidget(table_toggle)
        layout.addWidget(self.table,1)
        self.status=QLabel("就绪")
        self.progress=QProgressBar()
        layout.addWidget(self.status)
        layout.addWidget(self.progress)
        self.setStyleSheet("""
            QPushButton {
                padding: 7px;
                border: 1px solid #bdbdbd;
                border-radius: 4px;
            }
            QPushButton:hover { background: #f2f2f2; }
            QHeaderView::section {
                background: white;
                border: 1px solid #ddd;
                padding: 4px;
            }
            QGraphicsView { background: white; border: 1px solid #ddd; }
        """)

    def show_help(self):
        dialog=QDialog(self)
        dialog.setWindowTitle("软件完整使用手册")
        dialog.resize(1000,850)
        layout=QVBoxLayout(dialog)
        browser=QTextBrowser()
        browser.setMarkdown((ROOT/"docs/软件完整使用手册.md").read_text(encoding="utf-8-sig"))
        layout.addWidget(browser)
        dialog.exec()

    def gis_dialog(self,task="kde"):
        from rsapp.gis_ui import GISDialog
        GISDialog(self,task).exec()

    def waterlogging_dialog(self):
        from rsapp.waterlogging_ui import WaterloggingDialog
        WaterloggingDialog(self).exec()

    def water_demo(self):
        path=ROOT/"demo/water_image.tif"
        if not path.exists():
            return self.error("缺少水体演示影像")
        self.rgb,self.valid,self.profile=read_image(path)
        self.image_path=str(path)
        self.linear_layers={}
        self.active_target=None
        self.roi=None
        self.labels=None
        self.rows=[]
        self.classes=[]
        self.reference_report=None
        self.undo=[]
        self.segmentation_mask_undo=[]
        for name in ("segmentation_mask","candidates"):
            if hasattr(self,name):
                delattr(self,name)
        self.redraw()
        self.layers["分类"].setChecked(False)
        self.description.setText("水体演示：来自未参与训练的独立测试影像。在分割模型下拉框选择内置水体模型，点击“运行分割”；参考掩膜在 demo/water_reference.tif。")

    def error(self,message):
        QMessageBox.warning(self,"提示",str(message))

    def statistics_chart(self):
        if self.labels is None or not self.classes:
            return self.error("请先完成地表分类，或打开含分类结果的项目")
        from rsapp.charts import build_statistics_figure,save_statistics
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg,NavigationToolbar2QT
        try:
            figure,_=build_statistics_figure(self.rgb,self.valid,self.labels,self.classes,{},self.profile,self.roi)
            dialog=QDialog(self)
            dialog.setWindowTitle("分类统计图 · 空间分布与类别占比")
            dialog.resize(1100,880)
            layout=QVBoxLayout(dialog)
            canvas=FigureCanvasQTAgg(figure)
            layout.addWidget(NavigationToolbar2QT(canvas,dialog))
            canvas.setMinimumSize(960,1000)
            scroll=QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(canvas)
            layout.addWidget(scroll,1)
            save=QPushButton("导出 PNG、PDF 和统计数据")
            layout.addWidget(save)
            def export_chart():
                folder=QFileDialog.getExistingDirectory(dialog,"保存分类统计图")
                if folder:
                    save_statistics(folder,self.rgb,self.valid,self.labels,self.classes,{},self.profile,self.roi)
                    QMessageBox.information(dialog,"导出完成",str(folder))
            save.clicked.connect(export_chart)
            dialog.exec()
        except Exception as error:
            self.error(error)

    def thematic_dialog(self):
        if self.labels is None or not self.classes:
            return self.error("请先完成分类")
        from rsapp.thematic import thematic_figure,save_thematic
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg,NavigationToolbar2QT
        title,ok=QInputDialog.getText(self,"专题图标题","标题",text="地物分类专题图")
        if not ok:
            return
        try:
            figure=thematic_figure(self.labels,self.valid,self.profile,self.classes,title)
            dialog=QDialog(self)
            dialog.resize(900,850)
            dialog.setWindowTitle("地物分类专题制图")
            layout=QVBoxLayout(dialog)
            canvas=FigureCanvasQTAgg(figure)
            layout.addWidget(NavigationToolbar2QT(canvas,dialog))
            layout.addWidget(canvas,1)
            button=QPushButton("导出PNG、JPG、PDF（300 dpi）")
            layout.addWidget(button)
            def save():
                folder=QFileDialog.getExistingDirectory(dialog,"保存专题图")
                if folder:
                    save_thematic(folder,self.labels,self.valid,self.profile,self.classes,title)
                    QMessageBox.information(dialog,"已导出",folder)
            button.clicked.connect(save)
            dialog.exec()
        except Exception as error:
            self.error(error)

    def show_coordinate(self,x,y):
        if self.rgb is None:
            return
        east,north=self.profile["transform"]*(x+.5,y+.5)
        self.status.setText(f"像素 ({x}, {y}) · 坐标 ({east:.3f}, {north:.3f}) · {self.profile.get('crs') or '无空间参考'} · 滚轮缩放，拖动平移")

    def matched_rgb(self):
        if self.rgb is None:
            return self.error("先打开当前研究区影像，作为裁剪范围")
        source,_=QFileDialog.getOpenFileName(self,"选择包含B4、B3、B2名称的原始Sentinel-2影像","","GeoTIFF (*.tif *.tiff)")
        if not source:
            return
        target,_=QFileDialog.getSaveFileName(self,"保存训练匹配RGB影像","sentinel_matched_RGB.tif","GeoTIFF (*.tif)")
        if not target:
            return
        def operation(progress):
            import rasterio
            from rsapp.spectral import matched_sentinel_rgb
            rgb,valid=matched_sentinel_rgb(source,self.profile,self.valid)
            info=self.profile.copy()
            info.update(driver="GTiff",dtype="uint8",count=3,nodata=0)
            with rasterio.open(target,"w",**info) as destination:
                destination.write(np.moveaxis(rgb,-1,0))
                destination.write_mask(valid.astype(np.uint8)*255)
                destination.update_tags(RGB="B4,B3,B2",SCALING="DN 0..2750 to 1..255; reflectance 0..0.275")
            return target
        self.start(operation,lambda path:QMessageBox.information(self,"预处理完成",f"已保存 {path}。请打开该文件再分类。"))

    def clip_dialog(self):
        from rsapp.clip_ui import ClipDialog
        ClipDialog(self).exec()

    def preprocess(self):
        if not self.image_path:
            return self.error("请先打开影像")
        from rsapp.preprocess_ui import PreprocessDialog
        try:
            PreprocessDialog(self).exec()
        except Exception as error:
            self.error(error)

    def clean_mask(self):
        if not hasattr(self,"segmentation_mask"):
            return self.error("请先分割或导入掩膜")
        threshold,ok=QInputDialog.getInt(self,"掩膜清理","去除小于该像素数的斑块，填充小孔",32,1,100000)
        if ok:
            from skimage.morphology import remove_small_objects,remove_small_holes
            self.segmentation_mask_undo.append((self.segmentation_mask.copy(),getattr(self,"candidates",None)))
            self.segmentation_mask=remove_small_holes(remove_small_objects(self.segmentation_mask,min_size=threshold),area_threshold=threshold)&self.valid
            if hasattr(self,"candidates"):
                del self.candidates
            self.redraw()

    def import_mask(self):
        if self.rgb is None:
            return self.error("请先打开影像")
        path,_=QFileDialog.getOpenFileName(self,"导入同网格0/1或0/255掩膜","","GeoTIFF (*.tif *.tiff)")
        if path:
            try:
                import rasterio
                with rasterio.open(path) as source:
                    if source.shape!=self.valid.shape or source.crs!=self.profile.get("crs") or not source.transform.almost_equals(self.profile["transform"]):
                        raise ValueError("掩膜网格与原图不匹配")
                    mask=source.read(1)>0
                self.segmentation_mask=mask & self.valid
                if hasattr(self,"candidates"):
                    del self.candidates
                self.segmentation_mask_undo=[]
                self.redraw()
            except Exception as error:
                self.error(error)

    def batch_classify(self):
        files,_=QFileDialog.getOpenFileNames(self,"选择批处理影像","","GeoTIFF (*.tif *.tiff)")
        if not files:
            return
        weight,_=QFileDialog.getOpenFileName(self,"分类模型",str(ROOT/"models/classifier/best.pt"),"PyTorch (*.pt)")
        folder=QFileDialog.getExistingDirectory(self,"批处理输出目录")
        if not weight or not folder:
            return
        tile_size=int(self.tile_selector.currentText())
        def operation(progress):
            model,classes=load_classifier(weight)
            results=[]
            for index,path in enumerate(files):
                try:
                    rgb,valid,profile=read_image(path,self.bands,self.stretch)
                    labels,rows=classify(rgb,valid,model,tile_size=tile_size)
                    target=Path(folder)/f"{index+1:03d}_{Path(path).stem}"
                    from rsapp.reporting import export_results
                    export_results(target,rgb,profile,labels,rows,classes,None,None,None,valid)
                    results.append(dict(image=path,status="success"))
                except Exception as error:
                    results.append(dict(image=path,status="failed",error=str(error)))
                progress(int((index+1)*100/len(files)))
            (Path(folder)/"batch_log.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
            return results
        self.start(operation,lambda results:self.status.setText(f"批处理完成：成功 {sum(r['status']=='success' for r in results)}/{len(results)}，日志已保存"))

    def train_dialog(self):
        dialog=QDialog(self)
        dialog.setWindowTitle("模型训练与日志")
        dialog.resize(750,500)
        layout=QVBoxLayout(dialog)
        kind=QComboBox()
        kind.addItems(["EuroSAT分类（缓存预训练特征）","道路/水体二分类分割（同名PNG）"])
        layout.addWidget(kind)
        epochs=QSpinBox()
        epochs.setRange(1,200)
        epochs.setValue(20)
        layout.addWidget(QLabel("训练轮数"))
        layout.addWidget(epochs)
        log=QPlainTextEdit()
        log.setReadOnly(True)
        layout.addWidget(log)
        start=QPushButton("选择数据并开始")
        layout.addWidget(start)
        process=QProcess(dialog)
        def begin():
            directory=QFileDialog.getExistingDirectory(dialog,"选择分类类别根目录或分割images目录")
            if not directory:
                return
            if kind.currentIndex()==0:
                arguments=["-u","-m","rsapp.train_cached","--data",directory,"--epochs",str(epochs.value())]
            else:
                masks=QFileDialog.getExistingDirectory(dialog,"选择分割masks目录")
                if not masks:
                    return
                arguments=["-u","-m","rsapp.train_segment","--images",directory,"--masks",masks,"--epochs",str(epochs.value())]
            start.setEnabled(False)
            process.start(sys.executable,arguments)
        process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        process.readyReadStandardOutput.connect(lambda:log.appendPlainText(bytes(process.readAllStandardOutput()).decode("utf-8",errors="replace")))
        process.finished.connect(lambda code,status:(start.setEnabled(True),log.appendPlainText(f"退出代码 {code}")))
        process.errorOccurred.connect(lambda error:(start.setEnabled(True),log.appendPlainText(process.errorString())))
        start.clicked.connect(begin)
        dialog.finished.connect(lambda:process.kill() if process.state()!=QProcess.ProcessState.NotRunning else None)
        dialog.exec()

    def open_image(self):
        path,_=QFileDialog.getOpenFileName(self,"打开RGB影像","","GeoTIFF (*.tif *.tiff)")
        if path:
            try:
                rgb,valid,profile=read_image(path,self.bands,self.stretch)
                self.rgb,self.valid,self.profile=rgb,valid,profile
                self.image_path=path
                self.linear_layers={}
                self.active_target=None
                self.roi=None
                for attribute in ("segmentation_mask","candidates"):
                    if hasattr(self,attribute):
                        delattr(self,attribute)
                self.labels=None
                self.rows=[]
                self.undo=[]
                self.classes=[]
                self.segmentation_mask_undo=[]
                self.region_start=None
                self.edit_mask=False
                self.view.drawing=False
                self.reference_report=None
                self.table.setRowCount(0)
                self.redraw()
            except Exception as error:
                self.error(error)

    def redraw(self):
        if self.rgb is None:
            return
        image=self.rgb.copy()
        alpha=self.opacity.value()/100
        if self.labels is not None and self.layers["分类"].isChecked():
            palette=np.array([[0,0,0],[56,160,76],[56,110,210],[219,160,55],
                [160,80,170],[240,110,90],[100,180,190],[190,190,70],
                [200,90,120],[60,180,230],[40,90,130]],dtype=np.uint8)
            selected=self.labels>0
            image[selected]=((1-alpha)*image[selected]+alpha*palette[self.labels[selected]]).astype(np.uint8)
        if hasattr(self,"segmentation_mask") and self.layers["分割"].isChecked():
            image[self.segmentation_mask]=(image[self.segmentation_mask]*(1-alpha)+np.array([30,180,230])*alpha).astype(np.uint8)
        if self.layers["困难区域"].isChecked() and self.rows:
            for row in sorted(self.rows,key=lambda r:r["score"])[:max(1,int(len(self.rows)*.1))]:
                x,y=row["x"],row["y"]
                w,h=row.get("width",64),row.get("height",64)
                image[y:y+h,x:x+1]=[255,205,0]
                image[y:y+1,x:x+w]=[255,205,0]
                image[y+h-1:y+h,x:x+w]=[255,205,0]
                image[y:y+h,x+w-1:x+w]=[255,205,0]
        self.original_view.display(self.rgb)
        self.view.display(image)
        self.legend.setText("　".join(f'<span style="color:{COLORS[i]};font-size:18px">■</span> {class_name(name)}' for i,name in enumerate(self.classes))
                           + ('　<span style="color:#19c9ff">■</span> '+('道路前景' if self.active_target=='roads' else '水体前景') if hasattr(self,"segmentation_mask") else "")
)
        self.choice.clear()
        self.choice.addItems([class_name(name) for name in self.classes])
        ordered=sorted(self.rows,key=lambda row:row["score"])
        self.rows=ordered
        self.table.setRowCount(len(ordered))
        for index,row in enumerate(ordered):
            values=[row["x"],row["y"],class_name(self.classes[row["label"]-1]),
                    f'{row["score"]:.1%}',class_name(self.classes[row["second_label"]-1])]
            for column,value in enumerate(values):
                self.table.setItem(index,column,QTableWidgetItem(str(value)))
        self.status.setText(f"图块 {len(self.rows)}；表格按模型分数升序排列")

    def start(self,operation,finish):
        self.view.setEnabled(False)
        self.choice.setEnabled(False)
        for button in self.buttons:
            button.setEnabled(False)
        self.status.setText("正在处理，请等待进度完成")
        self.worker=Worker(operation)
        self.progress.setValue(0)
        self.worker.progress.connect(self.progress.setValue)
        self.worker.done.connect(finish)
        self.worker.failed.connect(self.error)
        self.worker.finished.connect(lambda:[button.setEnabled(True) for button in self.buttons])
        self.worker.finished.connect(lambda:(self.view.setEnabled(True),self.choice.setEnabled(True)))
        self.worker.start()

    def run_classify(self):
        if self.rgb is None:
            return self.error("请先打开影像")
        choice=self.classifier_selector.currentIndex()
        if choice<3:
            path=str(ROOT/"models/classifier/best.pt")
        else:
            path,_=QFileDialog.getOpenFileName(self,"选择分类权重",str(ROOT/"models/classifier/best.pt"),"PyTorch (*.pt)")
        if path:
            tile_size=int(self.tile_selector.currentText())
            def operation(progress):
                if choice==1:
                    from rsapp.pretrained import load_resnet
                    model,classes=load_resnet()
                elif choice==2:
                    from rsapp.pretrained import load_ensemble
                    model,classes=load_ensemble(path)
                else:
                    model,classes=load_classifier(path)
                labels,rows=classify(self.rgb,self.valid,model,progress,tile_size=tile_size)
                return labels,rows,classes
            def finish(result):
                self.labels,self.rows,self.classes=result
                self.model_source=["mobilenet","resnet18","ensemble","custom"][choice]
                self.layers["分类"].setChecked(True)
                self.layers["分割"].setChecked(False)
                self.description.setText(f"分类完成：每块{tile_size}×{tile_size}像素。模型输入始终保留64×64像素上下文，细网格结果仍需参考标注验证。")
                self.reference_report=None
                self.undo=[]
                self.redraw()
            self.start(operation,finish)

    def run_segment(self):
        if self.rgb is None:
            return self.error("请先打开影像")
        if self.segment_selector.currentIndex()==0:
            path,tile_size=ROOT/"models/segmenter.ts",128
            if not path.is_file():
                return self.error(f"内置水体权重不存在：{path}")
        elif self.segment_selector.currentIndex()==1:
            path,_=QFileDialog.getOpenFileName(self,"选择含B2/B3/B4/B8/B11/B12的原始影像","","GeoTIFF (*.tif *.tiff)")
            if not path:
                return
            from rsapp.pretrained import pretrained_water
            self.start(lambda progress:pretrained_water(path,self.profile,self.valid,progress)[0],
                       lambda mask:self.install_linear("rivers",mask))
            return
        else:
            path,_=QFileDialog.getOpenFileName(self,"选择二分类TorchScript分割模型","","TorchScript (*.pt *.ts)")
            tile_size=256
        if path:
            def finish(mask):
                self.remember_linear()
                self.active_target=None
                self.segmentation_mask=mask
                self.reference_report=None

                if hasattr(self,'candidates'):
                    del self.candidates
                self.segmentation_mask_undo=[]
                self.redraw()
                self.status.setText(f"分割完成，前景像素 {mask.sum()}。导出时保存掩膜")
            self.layers["分类"].setChecked(False)
            self.layers["分割"].setChecked(True)
            self.description.setText("正在逐像素分割水体。蓝色覆盖代表预测水体，白色背景对应原图；可调整叠加透明度。")
            self.start(lambda progress:segment(self.rgb,self.valid,path,tile_size=tile_size,progress=progress),finish)

    def correct(self):
        index=self.table.currentRow()
        if index<0 or self.labels is None:
            return
        row=self.rows[index]
        self.reference_report=None
        row.setdefault("predicted_label",row["label"])
        self.undo.append((index,row["label"]))
        row["label"]=self.choice.currentIndex()+1
        row["corrected"]=row["label"]!=row["predicted_label"]
        x,y=row["x"],row["y"]
        self.labels[y:y+row.get("height",64),x:x+row.get("width",64)]=row["label"]
        self.redraw()

    def restore(self):
        if self.undo:
            self.reference_report=None
            index,label=self.undo.pop()
            row=self.rows[index]
            row["label"]=label
            row["corrected"]=label!=row.get("predicted_label",label)
            x,y=row["x"],row["y"]
            self.labels[y:y+row.get("height",64),x:x+row.get("width",64)]=label
            self.redraw()

    def save_project(self):
        self.remember_linear()
        if self.rgb is None:
            return
        path,_=QFileDialog.getSaveFileName(self,"保存项目","","JSON (*.json)")
        if path:
            import os
            try:
                saved_image=os.path.relpath(self.image_path,Path(path).resolve().parent)
            except ValueError:
                saved_image=self.image_path
            Path(path).write_text(json.dumps(dict(image=saved_image,classes=self.classes,rows=self.rows,
                segmentation_mask=self.segmentation_mask.tolist() if hasattr(self,"segmentation_mask") else None,
                candidates=self.candidates.tolist() if hasattr(self,"candidates") else None,
                bands=self.bands,stretch=self.stretch,reference_report=self.reference_report,model_source=getattr(self,"model_source","unknown"),
                linear_layers={key:value.tolist() for key,value in self.linear_layers.items()},active_target=self.active_target),
                                                ensure_ascii=False,indent=2),encoding="utf-8")

    def load_project(self,path=None):
        if not isinstance(path,str):
            path,_=QFileDialog.getOpenFileName(self,"打开项目","","JSON (*.json)")
        if path:
            try:
                data=json.loads(Path(path).read_text(encoding="utf-8"))
                bands=tuple(data.get("bands",[1,2,3]))
                stretch=data.get("stretch",False)
                image_path=Path(data["image"])
                candidates=[Path(path).resolve().parent/image_path,ROOT/image_path,ROOT/"demo"/image_path.name]
                if not image_path.is_absolute() or not image_path.is_file():
                    image_path=next((p for p in candidates if p.is_file()),candidates[-1])
                rgb,valid,profile=read_image(image_path,bands,stretch)
                self.bands,self.stretch=bands,stretch
                self.rgb,self.valid,self.profile=rgb,valid,profile
                self.image_path=str(image_path)
                self.linear_layers={}
                self.active_target=None
                self.roi=None
                for attribute in ("segmentation_mask","candidates"):
                    if hasattr(self,attribute):
                        delattr(self,attribute)
                self.classes=data["classes"]
                self.rows=data["rows"]
                for key in ("segmentation_mask","candidates"):
                    if data.get(key) is not None:
                        array=np.asarray(data[key],dtype=bool)
                        if array.shape!=valid.shape:
                            raise ValueError("项目掩膜尺寸不匹配")
                        setattr(self,key,array)
                self.labels=np.zeros(valid.shape,np.uint8)
                for row in self.rows:
                    x,y=row["x"],row["y"]
                    self.labels[y:y+row.get("height",64),x:x+row.get("width",64)]=row["label"]
                self.labels[~self.valid]=0
                self.undo=[]
                self.segmentation_mask_undo=[]
                self.reference_report=data.get("reference_report")
                self.linear_layers={key:np.asarray(value,dtype=bool) for key,value in data.get("linear_layers",{}).items()}
                if any(value.shape!=valid.shape for value in self.linear_layers.values()):
                    raise ValueError("道路或河流图层尺寸不匹配")
                self.active_target=data.get("active_target")
                self.model_source=data.get("model_source","unknown")
                model_index={"resnet18":1,"resnet18_matched":1,"ensemble":2}.get(self.model_source,0)
                self.classifier_selector.setCurrentIndex(model_index)
                if self.rows:
                    self.tile_selector.setCurrentText(str(self.rows[0].get("width",64)))
                if self.active_target:
                    self.layers["分类"].setChecked(False)
                    self.layers["分割"].setChecked(True)
                self.redraw()
                self.description.setText("已加载项目。当前分类演示是60张独立测试样本的拼图，每行是一种参考地类，图块来自不同地点。颜色表示预测类别。请选择水体分割演示查看连续场景的像素级结果。" if image_path.name=="eurosat_test_mosaic.tif" else "项目已加载，可对照左右原图与结果。")
            except Exception as error:
                self.error(error)

    def export(self):
        if self.rgb is None or (self.labels is None and not hasattr(self,"segmentation_mask")):
            return self.error("请先分类或分割")
        folder=QFileDialog.getExistingDirectory(self,"导出目录")
        if not folder:
            return
        def operation(progress):
            from rsapp.reporting import export_results
            return export_results(folder,self.rgb,self.profile,self.labels,self.rows,self.classes,
                getattr(self,"segmentation_mask",None),None,
                self.reference_report,self.valid)
        self.start(operation,lambda folder:self.status.setText(f"成果已导出至 {folder}"))

    def toggle_edit(self):
        self.edit_mask=not self.edit_mask
        self.view.drawing=self.edit_mask
        self.view.selecting=False
        self.original_view.selecting=False
        self.status.setText("掩膜编辑：左键添加、右键擦除，半径5像素" if self.edit_mask else "掩膜编辑关闭")

    def select_region(self):
        if self.rgb is None:
            return self.error("请先打开影像")
        self.edit_mask=False
        self.view.drawing=False
        self.view.selecting=True
        self.original_view.selecting=True
        self.status.setText("在左侧或右侧影像按住鼠标拖动框选，松开完成，Esc取消")

    def clear_region(self):
        self.roi=None
        for canvas in (self.view,self.original_view):
            canvas.selecting=False
            if canvas.selection_item is not None:
                canvas.scene_model.removeItem(canvas.selection_item)
                canvas.selection_item=None
        self.status.setText("已清除范围，下次提取处理整幅影像")

    def region_statistics(self,x,y,width,height):
        self.roi=(x,y,width,height)
        self.view.selecting=False
        self.original_view.selecting=False
        self.status.setText(f"已框选 ({x}, {y})，{width}×{height}像素；统计图仅分析该范围")
        if self.labels is not None and self.classes:
            self.statistics_chart()
        else:
            self.status.setText("范围已选择，可在该范围提取；分类后点击分类统计图查看占比")

    def full_statistics(self):
        self.clear_region()
        self.statistics_chart()

    def remember_linear(self):
        if self.active_target and hasattr(self,"segmentation_mask"):
            self.linear_layers[self.active_target]=self.segmentation_mask.copy()

    def install_linear(self,kind,mask):
        self.remember_linear()
        self.active_target=kind
        if self.roi is not None:
            x,y,width,height=self.roi
            selected=np.zeros(self.valid.shape,bool)
            selected[y:y+height,x:x+width]=True
            mask=mask & selected
        self.segmentation_mask=mask
        self.linear_layers[kind]=mask.copy()
        self.segmentation_mask_undo=[]
        self.reference_report=None
        if hasattr(self,"candidates"):
            del self.candidates
        self.layers["分类"].setChecked(False)
        self.layers["分割"].setChecked(True)
        self.redraw()
        self.description.setText(("道路候选来自多尺度线状增强，会把屋顶、田埂等线状地物误提取，需人工复核。" if kind=="roads" else "河流水系由水体分割得到，也可能包含湖泊、池塘。可编辑掩膜去除非目标水体。")+" 当前目标可导出中心线与栅格。")

    def extract_roads(self):
        if self.rgb is None:
            return self.error("请先打开高分辨率RGB影像")
        method,ok=QInputDialog.getItem(self,"道路提取","选择提取方法",["方案04：UI＋方向＋低纹理","多尺度线状候选（需人工确认）","自选道路分割模型","路网参考辅助提取（需WGS84线数据）"],0,False)
        if not ok:
            return
        if method.startswith("方案04"):
            path,_=QFileDialog.getOpenFileName(self,"选择B8、B12多光谱影像",
                str(ROOT/"runs/kaifu_20261008_20261207/kaifu_sixband.tif"),"GeoTIFF (*.tif *.tiff)")
            if not path:
                return
            from rsapp.linear import road_scheme_04
            self.start(lambda progress:road_scheme_04(self.rgb,self.valid,self.profile,path,
                        self.linear_layers.get("rivers")),
                       lambda mask:self.install_linear("roads",mask))
        elif method.startswith("路网"):
            path,_=QFileDialog.getOpenFileName(self,"选择WGS84道路参考线",
                str(ROOT/"data/official/开福区_OSM道路参考.geojson"),"GeoJSON (*.geojson *.json)")
            if not path:
                return
            from rsapp.linear import guided_roads
            def completed(mask):
                self.install_linear("roads",mask)
                self.description.setText("路网参考辅助成果：在参考线周边15米内按影像亮度、颜色与植被特征筛选。"
                    "参考线来自 "+path+"。请核查参考路网的时效和完整性；可导出中心线与栅格。")
            self.start(lambda progress:guided_roads(self.rgb,self.valid,self.profile,path)[0],completed)
        elif method.startswith("自选"):
            path,_=QFileDialog.getOpenFileName(self,"选择道路TorchScript权重","","TorchScript (*.ts *.pt)")
            if not path:
                return
            self.start(lambda progress:segment(self.rgb,self.valid,path,progress=progress),
                       lambda mask:self.install_linear("roads",mask))
        else:
            from rsapp.linear import road_candidates
            self.start(lambda progress:road_candidates(self.rgb,self.valid),
                       lambda mask:self.install_linear("roads",mask))

    def extract_rivers(self):
        if self.rgb is None:
            return self.error("请先打开影像")
        self.start(lambda progress:segment(self.rgb,self.valid,ROOT/"models/segmenter.ts",tile_size=128,progress=progress),
                   lambda mask:self.install_linear("rivers",mask))

    def extract_spectral(self):
        if self.rgb is None:
            return self.error("请先打开当前研究区影像")
        path,_=QFileDialog.getOpenFileName(self,"选择含B3、B8、B11的原始多光谱影像","","GeoTIFF (*.tif *.tiff)")
        if not path:
            return
        from rsapp.spectral import spectral_water
        def operation(progress):
            mask,_,_=spectral_water(path,self.profile,self.valid)
            return mask
        self.start(operation,lambda mask:self.install_linear("rivers",mask))

    def export_linear(self):
        self.remember_linear()
        if not self.linear_layers:
            return self.error("请先在道路与河流菜单中提取目标")
        folder=QFileDialog.getExistingDirectory(self,"导出道路和河流中心线与栅格")
        if not folder:
            return
        layers={name:mask.copy() for name,mask in self.linear_layers.items()}
        def operation(progress):
            from rsapp.linear import export_lines
            for name,mask in layers.items():
                write_raster(Path(folder)/f"{name}_mask.tif",np.where(self.valid,mask,255),self.profile,nodata=255)
                export_lines(Path(folder)/f"{name}_centerlines.geojson",mask,self.profile,name)
            return folder
        self.start(operation,lambda folder:self.status.setText(f"已导出二值栅格和中心线至 {folder}；无投影影像的线保留为像素坐标JSON"))

    def canvas_click(self,x,y,button):
        self.last_point=(x,y)
        if self.region_start is not None:
            if self.region_start=="waiting":
                self.region_start=(x,y)
            else:
                x0,y0=self.region_start
                self.region_statistics(min(x0,x),min(y0,y),abs(x-x0)+1,abs(y-y0)+1)
                self.region_start=None
            return
        if self.edit_mask and hasattr(self,"segmentation_mask"):
            self.segmentation_mask_undo.append((self.segmentation_mask.copy(),getattr(self,"candidates",None)))
            yy,xx=np.ogrid[:self.segmentation_mask.shape[0],:self.segmentation_mask.shape[1]]
            selected=((xx-x)**2+(yy-y)**2<=25)&self.valid
            self.segmentation_mask[selected]=bool(button)
            self.reference_report=None
            self.redraw()
        else:
            for index,row in enumerate(self.rows):
                if row["x"]<=x<row["x"]+row.get("width",64) and row["y"]<=y<row["y"]+row.get("height",64):
                    self.description.setText(f"图块左上角 ({row['x']}, {row['y']}) · 当前类别 {class_name(self.classes[row['label']-1])} · 原模型首选 {class_name(self.classes[row.get('predicted_label',row['label'])-1])}，分数 {row['score']:.1%} · 第二候选 {class_name(self.classes[row['second_label']-1])}，分数 {row['second_score']:.1%}。覆盖{row.get('width',64)}×{row.get('height',64)}像素。")
                    self.table.selectRow(index)
                    self.table.scrollToItem(self.table.item(index,0))
                    break

    def undo_mask(self):
        if self.segmentation_mask_undo:
            self.reference_report=None
            self.segmentation_mask,candidates=self.segmentation_mask_undo.pop()
            if candidates is not None:
                self.candidates=candidates
            self.redraw()

    def evaluate_result(self):
        if self.labels is None and not hasattr(self,"segmentation_mask"):
            return self.error("请先分类或分割")
        choices=[]
        if self.rows:
            choices.append("分类（参考编号1至类别数）")
        if hasattr(self,"segmentation_mask"):
            choices.append("分割（0为背景，非0为前景）")
        kind,ok=QInputDialog.getItem(self,"评价任务","选择参考标注类型",choices,0,False)
        if not ok:
            return
        path,_=QFileDialog.getOpenFileName(self,"同网格参考栅格","","GeoTIFF (*.tif *.tiff)")
        if path:
            try:
                if kind.startswith("分类"):
                    report=evaluate(path,self.labels,self.profile,self.classes)
                else:
                    from rsapp.analysis import evaluate_binary
                    report=evaluate_binary(path,self.segmentation_mask,self.profile,self.valid)
                self.reference_report=report
                target,_=QFileDialog.getSaveFileName(self,"保存评价报告","evaluation.json","JSON (*.json)")
                if target:
                    Path(target).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
                QMessageBox.information(self,"评价结果",json.dumps(report,ensure_ascii=False,indent=2))
            except Exception as error:
                self.error(error)

    def closeEvent(self,event):
        if self.worker and self.worker.isRunning():
            self.error("任务运行中，请完成后关闭")
            event.ignore()
        else:
            event.accept()

def main():
    import os
    os.chdir(ROOT)
    import torch
    torch.set_num_threads(4)
    app=QApplication(sys.argv)
    app.setStyle("Fusion")
    palette=app.palette()
    for role in (QPalette.ColorRole.Window,QPalette.ColorRole.Base,
                 QPalette.ColorRole.AlternateBase,QPalette.ColorRole.Button,
                 QPalette.ColorRole.ToolTipBase):
        palette.setColor(role,QColor("white"))
    for role in (QPalette.ColorRole.WindowText,QPalette.ColorRole.Text,
                 QPalette.ColorRole.ButtonText,QPalette.ColorRole.ToolTipText,
                 QPalette.ColorRole.HighlightedText,QPalette.ColorRole.PlaceholderText):
        palette.setColor(role,QColor("black"))
    palette.setColor(QPalette.ColorRole.Highlight,QColor("#dcebf9"))
    for role in (QPalette.ColorRole.WindowText,QPalette.ColorRole.Text,QPalette.ColorRole.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled,role,QColor("#666666"))
    app.setPalette(palette)
    window=Window()
    window.show()
    demo=Path(sys.argv[sys.argv.index("--project")+1]) if "--project" in sys.argv else ROOT/"demo/classification_project.json"
    if demo.exists():
        QTimer.singleShot(100,lambda:window.load_project(str(demo)))
    sys.exit(app.exec())

if __name__=="__main__":
    main()





