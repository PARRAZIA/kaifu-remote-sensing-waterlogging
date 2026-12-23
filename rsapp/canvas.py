"""可缩放、平移、定位和绘制的影像画布。"""
import numpy as np
from PySide6.QtCore import Signal,Qt,QRectF
from PySide6.QtGui import QImage,QPixmap,QPainter,QPen,QColor
from PySide6.QtWidgets import QGraphicsView,QGraphicsScene

class Canvas(QGraphicsView):
    clicked=Signal(int,int,int)
    moved=Signal(int,int)
    regionSelected=Signal(int,int,int,int)
    def __init__(self):
        super().__init__()
        self.scene_model=QGraphicsScene(self)
        self.setScene(self.scene_model)
        self.item=None
        self.image_shape=None
        self.drawing=False
        self.selecting=False
        self.selection_start=None
        self.selection_item=None
        self.setMouseTracking(True)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setMinimumHeight(300)
    def display(self,rgb):
        rgb=np.ascontiguousarray(rgb)
        image=QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],QImage.Format.Format_RGB888).copy()
        reset=self.image_shape!=rgb.shape
        self.image_shape=rgb.shape
        if self.item is None:
            self.item=self.scene_model.addPixmap(QPixmap.fromImage(image))
        else:
            self.item.setPixmap(QPixmap.fromImage(image))
        self.scene_model.setSceneRect(0,0,rgb.shape[1],rgb.shape[0])
        if reset:
            self.fit_image()
    def fit_image(self):
        self.fitInView(self.scene_model.sceneRect(),Qt.AspectRatioMode.KeepAspectRatio)
    def wheelEvent(self,event):
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        factor=1.2 if event.angleDelta().y()>0 else 1/1.2
        self.scale(factor,factor)
    def image_point(self,event):
        point=self.mapToScene(event.position().toPoint())
        x,y=int(point.x()),int(point.y())
        if self.image_shape is not None and 0<=x<self.image_shape[1] and 0<=y<self.image_shape[0]:
            return x,y
    def mousePressEvent(self,event):
        point=self.image_point(event)
        if self.selecting and point is not None and event.button()==Qt.MouseButton.LeftButton:
            self.selection_start=point
            if self.selection_item is not None:
                self.scene_model.removeItem(self.selection_item)
            pen=QPen(QColor("#e85b00"),2)
            pen.setCosmetic(True)
            self.selection_item=self.scene_model.addRect(QRectF(*point,0,0),pen)
            return
        if point is not None:
            self.clicked.emit(*point,1 if event.button()==Qt.MouseButton.LeftButton else 0)
        if not self.drawing:
            super().mousePressEvent(event)
    def mouseMoveEvent(self,event):
        point=self.image_point(event)
        if self.selecting:
            if point is not None and self.selection_start is not None:
                x,y=self.selection_start
                self.selection_item.setRect(QRectF(x,y,point[0]-x,point[1]-y).normalized())
            return
        if point is not None:
            self.moved.emit(*point)
            if self.drawing and event.buttons():
                self.clicked.emit(*point,1 if event.buttons() & Qt.MouseButton.LeftButton else 0)
        if not self.drawing:
            super().mouseMoveEvent(event)


    def mouseReleaseEvent(self,event):
        if self.selecting:
            point=self.image_point(event)
            if self.selection_start is not None and point is not None:
                x,y=self.selection_start
                if abs(point[0]-x)>=2 and abs(point[1]-y)>=2:
                    self.regionSelected.emit(min(x,point[0]),min(y,point[1]),abs(point[0]-x)+1,abs(point[1]-y)+1)
            self.selection_start=None
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self,event):
        if event.key()==Qt.Key.Key_Escape:
            self.selecting=False
            self.selection_start=None
            return
        super().keyPressEvent(event)
