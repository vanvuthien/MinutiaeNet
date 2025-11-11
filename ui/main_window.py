"""Qt based viewer that showcases artefacts produced by :func:`analyze_image`."""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from .analyzer import AnalysisResult, MissingWeightsError, analyze_image

LOGGER = logging.getLogger(__name__)


@dataclass
class OverlayState:
    show_mask: bool = True
    show_orientation: bool = True
    show_minutiae: bool = True


class AnalysisViewer(QtWidgets.QGraphicsView):
    """Composite widget that stacks image artefacts in a :class:`QGraphicsScene`."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self._scene = QtWidgets.QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHints(
            QtGui.QPainter.Antialiasing
            | QtGui.QPainter.SmoothPixmapTransform
            | QtGui.QPainter.TextAntialiasing
        )
        self._image_item = QtWidgets.QGraphicsPixmapItem()
        self._mask_item = QtWidgets.QGraphicsPixmapItem()
        self._mask_item.setOpacity(0.35)
        self._orientation_item = QtWidgets.QGraphicsPixmapItem()
        self._orientation_item.setOpacity(0.6)
        self._minutiae_item = QtWidgets.QGraphicsPathItem()
        pen = QtGui.QPen(QtGui.QColor(255, 0, 0))
        pen.setWidthF(1.4)
        self._minutiae_item.setPen(pen)

        for item in (
            self._image_item,
            self._mask_item,
            self._orientation_item,
            self._minutiae_item,
        ):
            self._scene.addItem(item)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:  # noqa: N802 (Qt signature)
        super().resizeEvent(event)
        self.fitInView(self._scene.sceneRect(), QtCore.Qt.KeepAspectRatio)

    def set_analysis(self, result: AnalysisResult, state: OverlayState) -> None:
        self._set_image(result.image)
        self._set_mask(result.mask, state.show_mask)
        self._set_orientation(result.orientation, state.show_orientation)
        self._set_minutiae(result.minutiae, state.show_minutiae)
        self.fitInView(self._scene.sceneRect(), QtCore.Qt.KeepAspectRatio)

    def clear(self) -> None:
        self._image_item.setPixmap(QtGui.QPixmap())
        self._mask_item.setPixmap(QtGui.QPixmap())
        self._orientation_item.setPixmap(QtGui.QPixmap())
        self._minutiae_item.setPath(QtGui.QPainterPath())

    def _set_image(self, image_array: np.ndarray) -> None:
        pixmap = QtGui.QPixmap.fromImage(_grayscale_to_qimage(image_array))
        self._image_item.setPixmap(pixmap)
        self._scene.setSceneRect(pixmap.rect())

    def _set_mask(self, mask_array, visible: bool) -> None:
        if not visible:
            self._mask_item.setPixmap(QtGui.QPixmap())
            return
        mask_qimage = _grayscale_to_qimage(mask_array * 255)
        pixmap = QtGui.QPixmap.fromImage(mask_qimage)
        tinted = QtGui.QPixmap(pixmap.size())
        tinted.fill(QtCore.Qt.transparent)
        painter = QtGui.QPainter(tinted)
        painter.setCompositionMode(QtGui.QPainter.CompositionMode_Source)
        painter.drawPixmap(0, 0, pixmap)
        painter.setCompositionMode(QtGui.QPainter.CompositionMode_SourceIn)
        painter.fillRect(tinted.rect(), QtGui.QColor(0, 255, 0, 160))
        painter.end()
        self._mask_item.setPixmap(tinted)

    def _set_orientation(self, orientation_array, visible: bool) -> None:
        if not visible:
            self._orientation_item.setPixmap(QtGui.QPixmap())
            return
        heatmap = _orientation_to_qimage(orientation_array)
        self._orientation_item.setPixmap(QtGui.QPixmap.fromImage(heatmap))

    def _set_minutiae(self, minutiae, visible: bool) -> None:
        if not visible or not minutiae:
            self._minutiae_item.setPath(QtGui.QPainterPath())
            return
        path = QtGui.QPainterPath()
        for minutia in minutiae:
            center = QtCore.QPointF(minutia.x, minutia.y)
            path.addEllipse(center, 3.0, 3.0)
            length = 12.0
            dx = math.cos(minutia.orientation) * length
            dy = math.sin(minutia.orientation) * length
            path.moveTo(center)
            path.lineTo(center + QtCore.QPointF(dx, dy))
        self._minutiae_item.setPath(path)


def _grayscale_to_qimage(array: np.ndarray) -> QtGui.QImage:
    if array.ndim != 2:
        raise ValueError("Expected 2-D array, got {}".format(array.shape))
    arr = np.ascontiguousarray(array)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    height, width = arr.shape
    qimage = QtGui.QImage(
        arr.data,
        width,
        height,
        arr.strides[0],
        QtGui.QImage.Format_Grayscale8,
    )
    return qimage.copy()


def _orientation_to_qimage(orientation: np.ndarray) -> QtGui.QImage:
    normalized = np.clip(orientation / math.pi, 0.0, 1.0)
    height, width = normalized.shape
    image = QtGui.QImage(width, height, QtGui.QImage.Format_RGBA8888)
    painter = QtGui.QPainter(image)
    for y in range(height):
        for x in range(width):
            hue = normalized[y, x]
            color = QtGui.QColor.fromHsvF(float(hue), 1.0, 1.0, 0.65)
            painter.setPen(color)
            painter.drawPoint(x, y)
    painter.end()
    return image


class MainWindow(QtWidgets.QMainWindow):
    """Top level window that wires up toolbar, viewer and logging widgets."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("MinutiaeNet demo")
        self._viewer = AnalysisViewer(self)
        self._log_widget = QtWidgets.QPlainTextEdit(self)
        self._log_widget.setReadOnly(True)
        central = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(central)
        layout.addWidget(self._viewer, stretch=10)
        layout.addWidget(self._log_widget, stretch=3)
        self.setCentralWidget(central)

        self._overlay_state = OverlayState()
        self._last_result: Optional[AnalysisResult] = None
        self._image_path: Optional[str] = None
        self._weights_dir: Optional[str] = self._detect_weights()

        self._create_toolbar()

        self._logger_handler = _QtLogHandler(self._log_widget)
        logging.getLogger().addHandler(self._logger_handler)
        logging.getLogger().setLevel(logging.INFO)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        logging.getLogger().removeHandler(self._logger_handler)
        super().closeEvent(event)

    def _create_toolbar(self) -> None:
        toolbar = self.addToolBar("Tools")
        toolbar.setMovable(False)

        open_action = QtWidgets.QAction("Mở ảnh", self)
        open_action.triggered.connect(self._open_image)
        toolbar.addAction(open_action)

        analyze_action = QtWidgets.QAction("Phân tích", self)
        analyze_action.triggered.connect(self._run_analysis)
        toolbar.addAction(analyze_action)

        toolbar.addSeparator()

        self._mask_action = QtWidgets.QAction("Mask", self, checkable=True, checked=True)
        self._mask_action.toggled.connect(self._update_overlays)
        toolbar.addAction(self._mask_action)

        self._orientation_action = QtWidgets.QAction("Orientation", self, checkable=True, checked=True)
        self._orientation_action.toggled.connect(self._update_overlays)
        toolbar.addAction(self._orientation_action)

        self._minutiae_action = QtWidgets.QAction("Minutiae", self, checkable=True, checked=True)
        self._minutiae_action.toggled.connect(self._update_overlays)
        toolbar.addAction(self._minutiae_action)

    def _open_image(self) -> None:
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Chọn ảnh vân tay",
            str(QtCore.QDir.homePath()),
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)",
        )
        if file_path:
            self._image_path = file_path
            self.statusBar().showMessage(f"Đã chọn ảnh: {file_path}")
            LOGGER.info("Image selected: %s", file_path)
            self._viewer.clear()

    def _update_overlays(self) -> None:
        self._overlay_state.show_mask = self._mask_action.isChecked()
        self._overlay_state.show_orientation = self._orientation_action.isChecked()
        self._overlay_state.show_minutiae = self._minutiae_action.isChecked()
        if self._last_result:
            self._viewer.set_analysis(self._last_result, self._overlay_state)

    def _run_analysis(self) -> None:
        if not self._image_path:
            QtWidgets.QMessageBox.warning(self, "Thiếu ảnh", "Vui lòng chọn ảnh trước khi phân tích")
            return

        progress = QtWidgets.QProgressDialog("Đang phân tích...", None, 0, 0, self)
        progress.setWindowModality(QtCore.Qt.ApplicationModal)
        progress.setMinimumDuration(0)
        progress.show()
        QtWidgets.QApplication.processEvents()

        try:
            result = analyze_image(self._image_path, self._weights_dir)
        except MissingWeightsError as exc:
            LOGGER.error("Thiếu trọng số: %s", exc)
            QtWidgets.QMessageBox.critical(self, "Thiếu trọng số", str(exc))
            return
        except Exception as exc:  # broad catch to surface to the UI
            LOGGER.exception("Không thể phân tích ảnh: %s", exc)
            QtWidgets.QMessageBox.critical(self, "Lỗi", str(exc))
            return
        finally:
            progress.close()

        self._last_result = result
        self._viewer.set_analysis(result, self._overlay_state)
        self.statusBar().showMessage("Hoàn thành phân tích", 5000)

    def _detect_weights(self) -> Optional[str]:
        models_dir = Path("Models")
        if not models_dir.exists():
            LOGGER.warning("Thư mục Models không tồn tại, dùng chế độ suy luận rút gọn")
            return None
        candidates = list(models_dir.glob("*.h5"))
        if not candidates:
            LOGGER.warning("Không tìm thấy tệp trọng số *.h5 trong Models, dùng chế độ suy luận rút gọn")
            return None
        LOGGER.info("Đã phát hiện %d tệp trọng số trong %s", len(candidates), models_dir)
        return str(models_dir)


class _QtLogHandler(logging.Handler):
    """Simple logging handler that appends messages to a :class:`QPlainTextEdit`."""

    def __init__(self, widget: QtWidgets.QPlainTextEdit) -> None:
        super().__init__()
        self._widget = widget

    def emit(self, record: logging.LogRecord) -> None:
        msg = self.format(record)
        QtCore.QMetaObject.invokeMethod(
            self._widget,
            "appendPlainText",
            QtCore.Qt.QueuedConnection,
            QtCore.Q_ARG(str, msg),
        )


def run() -> None:
    import sys

    app = QtWidgets.QApplication(sys.argv)
    window = MainWindow()
    window.resize(960, 720)
    window.show()
    sys.exit(app.exec_())
