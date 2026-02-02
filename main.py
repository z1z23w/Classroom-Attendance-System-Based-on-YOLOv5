import sys
import os
import logging
import cv2
import torch
import numpy as np
from datetime import datetime
from pathlib import Path
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt6.QtGui import QImage, QPixmap, QIcon, QAction
from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QFileDialog,
    QComboBox,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QMessageBox,
    QMenuBar,
)
from models.common import DetectMultiBackend
from utils.dataloaders import LoadImages
from utils.general import non_max_suppression, scale_boxes
from utils.plots import Annotator, colors
import psutil
import csv
from utils.general import scale_boxes
from utils.augmentations import letterbox


# 添加 YOLOv5 路径到 Python 路径
sys.path.append(r"D:\yolov5-master")

# 初始化日志系统
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler("system.log"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

# 设备设置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
half = device.type != "cpu"  # 半精度仅适用于 GPU


class DetectionThread(QThread):
    update_signal = pyqtSignal(object, int)  # 帧数据，人数
    finished_signal = pyqtSignal()
    error_signal = pyqtSignal(str)

    def __init__(self, model, source_type, source_path=None):
        super().__init__()
        self.model = model
        self.source_type = source_type
        self.source_path = source_path
        self.running = True
        self.valid_ext = [".jpg", ".jpeg", ".png", ".bmp", ".mp4", ".avi"]

    def _open_camera_with_resolution(self, index=0):
        """按候选分辨率依次尝试打开摄像头，优先 4K；失败则降级"""
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]  # Windows 常用
        # (宽, 高, FPS) 候选列表：USB 4K -> 2K -> 1080p -> 720p
        candidates = [(3840, 2160, 30), (2560, 1440, 30), (1920, 1080, 30), (1280, 720, 30)]

        for be in backends:
            cap = cv2.VideoCapture(index, be)
            if not cap.isOpened():
                cap.release()
                continue

            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))

            for w, h, fps in candidates:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
                cap.set(cv2.CAP_PROP_FPS, fps)

                ok, _ = cap.read()  # 先读一帧让设置生效
                aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                afps = cap.get(cv2.CAP_PROP_FPS)

                # 容忍少量偏差（某些驱动会返回接近值）
                if ok and abs(aw - w) <= 16 and abs(ah - h) <= 16:
                    print(f"[Camera] backend={be}, set {w}x{h}@{fps}, actual={aw}x{ah}@{afps:.1f}")
                    return cap

            # 分辨率没命中也可用，但提示实际值
            print(
                f"[Camera] backend={be}, fallback actual={int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}@{cap.get(cv2.CAP_PROP_FPS):.1f}")
            return cap

        raise IOError("未找到可用摄像头（尝试了索引0与 DSHOW/MSMF/ANY 后端）")

    def validate_source(self):
        """验证输入源有效性"""
        try:
            if self.source_type == "image":
                ...
            elif self.source_type == "video":
                ...
            elif self.source_type == "camera":
                # 改为用带分辨率设置的打开方式
                cap = self._open_camera_with_resolution(index=0)
                return cap
        except Exception as e:
            self.error_signal.emit(str(e))
            self.running = False

    def validate_source(self):
        """验证输入源有效性"""
        try:
            if self.source_type == "image":
                if not Path(self.source_path).exists():
                    raise FileNotFoundError(f"文件不存在: {self.source_path}")

                ext = Path(self.source_path).suffix.lower()
                if ext not in self.valid_ext[:4]:
                    raise ValueError(f"不支持的图片格式: {ext}")

                img = cv2.imread(self.source_path)
                if img is None:
                    raise ValueError("OpenCV无法解码该图片")

                h, w = img.shape[:2]
                if h * w > 4000 * 4000:
                    logger.warning("图片尺寸过大，自动缩放至1920x1080")
                    return cv2.resize(img, (1920, 1080))
                return img

            elif self.source_type == "video":
                if not Path(self.source_path).exists():
                    raise FileNotFoundError(f"视频文件不存在: {self.source_path}")

                ext = Path(self.source_path).suffix.lower()
                if ext not in self.valid_ext[4:]:
                    raise ValueError(f"不支持的视频格式: {ext}")

                cap = cv2.VideoCapture(self.source_path)
                if not cap.isOpened():
                    raise IOError("无法打开视频文件")
                return cap

            elif self.source_type == "camera":
                cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    raise IOError("无法打开摄像头")
                return cap

        except Exception as e:
            self.error_signal.emit(str(e))
            self.running = False

    def run(self):
        """主检测循环"""
        source = None
        try:
            source = self.validate_source()
            if source is None:
                return

            if self.source_type == "image":
                self.process_frame(source)
                self.finished_signal.emit()
                return

            while self.running:
                ret, frame = source.read()
                if not ret:
                    break
                self.process_frame(frame)

            self.finished_signal.emit()

        except Exception as e:
            self.error_signal.emit(f"运行时错误: {str(e)}")
            logger.error(f"检测线程崩溃: {str(e)}", exc_info=True)
        finally:
            # 确保资源被释放
            if source is not None:
                if hasattr(source, "release"):
                    source.release()
            cv2.destroyAllWindows()

    def process_frame(self, frame):
        """
        直接用传入帧进行 YOLOv5 预处理、推理与可视化。
        依赖：numpy as np, torch, letterbox, non_max_suppression, scale_boxes, Annotator, colors
        成员：self.model, self.device, self.update_signal(vis, person_count), self.error_signal(msg), self.running
        """
        try:
            if frame is None:
                raise ValueError("收到空帧（frame is None）")

            im0 = frame  # 原始 BGR 帧，HxWx3

            # ---- 计算 stride（兼容 int/list/tuple/tensor）----
            s = getattr(self.model, "stride", 32)
            if isinstance(s, (list, tuple)):
                stride = int(max(s))
            elif hasattr(s, "max"):  # torch.Tensor 等
                try:
                    stride = int(s.max().item())
                except Exception:
                    stride = int(s.max())
            else:
                stride = int(s)

            # ---- 预处理：letterbox + 格式变换 ----
            imgsz = (640, 640)
            im = letterbox(im0, imgsz, stride=stride, auto=getattr(self.model, "pt", True))[0]
            im = im[:, :, ::-1].transpose(2, 0, 1)  # BGR->RGB, HWC->CHW
            im = np.ascontiguousarray(im)

            device = getattr(self, "device", torch.device("cpu"))
            im = torch.from_numpy(im).to(device)

            # half 精度（仅在 CUDA 下使用）
            half = getattr(self, "half", (device.type == "cuda"))
            im = im.half() if (half and device.type == "cuda") else im.float()
            im /= 255.0
            if im.ndim == 3:
                im = im.unsqueeze(0)

            # ---- 推理 ----
            with torch.no_grad():
                pred_raw = self.model(im, augment=False, visualize=False)

            # ---- NMS ----
            pred = non_max_suppression(pred_raw, conf_thres=0.25, iou_thres=0.45, classes=None, max_det=1000)

            # ---- 可视化与统计 ----
            names = getattr(self.model, "names", {})
            if isinstance(names, list):
                names = {i: n for i, n in enumerate(names)}

            annotator = Annotator(im0.copy(), line_width=2, example=str(list(names.values())[:5]))
            person_count = 0

            for det in pred:
                if det is not None and len(det):
                    # 将预测框从模型输入尺度映射回原图尺度
                    det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], im0.shape).round()
                    for *xyxy, conf, cls in det.cpu().numpy():
                        cls = int(cls)
                        label = f"{names.get(cls, cls)} {conf:.2f}"
                        annotator.box_label(xyxy, label, color=colors(cls, True))
                        if cls == 0:  # COCO 中 0 为 person
                            person_count += 1

            vis = annotator.result()  # BGR 帧（已绘制）
            self.update_signal.emit(vis, person_count)

        except Exception as e:
            self.error_signal.emit(str(e))
            self.running = False

class AttendanceSystem(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("智能教室人数统计考勤系统")
        self.setGeometry(100, 100, 1280, 720)

        # 初始化模型
        self.init_model()
        self.init_ui()
        self.init_menu()

        # 状态跟踪
        self.attendance_data = []
        self.start_time = None
        self.detection_thread = None

    def init_model(self):
        """初始化YOLOv5模型"""
        try:
            # 显存优化配置
            torch.cuda.empty_cache()
            torch.backends.cudnn.benchmark = True
            # 模型路径
            model_path = r"best.pt"
            if not Path(model_path).exists():
                raise FileNotFoundError(f"模型文件不存在: {model_path}")

            self.model = DetectMultiBackend(model_path, device=device, dnn=False, data=None, fp16=half)
            self.model.eval()
            logger.info("模型加载成功")

        except Exception as e:
            logger.critical(f"模型初始化失败: {str(e)}")
            QMessageBox.critical(self, "致命错误", f"无法加载模型: {str(e)}")
            sys.exit(1)

    def init_ui(self):
        """初始化用户界面"""
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QHBoxLayout(main_widget)

        # 视频显示区域
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("background: #2C3E50;")
        layout.addWidget(self.video_label, 70)

        # 控制面板
        control_panel = QVBoxLayout()

        # 输入源选择
        self.source_combo = QComboBox()
        self.source_combo.addItems(["摄像头", "视频文件", "图片"])

        # 功能按钮
        self.btn_select = QPushButton(QIcon("folder.png"), "选择文件")
        self.btn_start = QPushButton(QIcon("start.png"), "开始检测")
        self.btn_stop = QPushButton(QIcon("stop.png"), "停止检测")
        self.btn_export = QPushButton(QIcon("export.png"), "导出报表")

        # 状态显示
        self.count_label = QLabel("当前人数：0")
        self.mem_label = QLabel("显存使用：0MB / 0MB")
        self.log_table = QTableWidget(5, 3)
        self.init_log_table()

        # 布局控制面板
        control_panel.addWidget(QLabel("输入源:"))
        control_panel.addWidget(self.source_combo)
        control_panel.addWidget(self.btn_select)
        control_panel.addSpacing(15)
        control_panel.addWidget(self.count_label)
        control_panel.addWidget(self.mem_label)
        control_panel.addSpacing(15)
        control_panel.addWidget(self.btn_start)
        control_panel.addWidget(self.btn_stop)
        control_panel.addWidget(self.btn_export)
        control_panel.addWidget(QLabel("检测日志:"))
        control_panel.addWidget(self.log_table)

        layout.addLayout(control_panel, 30)

        # 信号连接
        self.btn_select.clicked.connect(self.select_file)
        self.btn_start.clicked.connect(self.start_detection)
        self.btn_stop.clicked.connect(self.stop_detection)
        self.btn_export.clicked.connect(self.export_report)

        # 状态栏
        self.status_bar = self.statusBar()
        self.status_bar.showMessage("就绪")

        # 定时更新资源使用
        self.resource_timer = QTimer()
        self.resource_timer.timeout.connect(self.update_resource_usage)
        self.resource_timer.start(1000)

    def init_menu(self):
        """初始化菜单栏"""
        menu_bar = QMenuBar()
        file_menu = menu_bar.addMenu("文件")

        # 1) 退出检测（仅停止线程，不关闭窗口）
        exit_detect_action = QAction("退出检测", self)
        exit_detect_action.triggered.connect(self.stop_detection)
        file_menu.addAction(exit_detect_action)

        # 2) 退出程序（真的关闭应用）
        exit_app_action = QAction("退出程序", self)
        exit_app_action.triggered.connect(self.close)
        file_menu.addAction(exit_app_action)

        self.setMenuBar(menu_bar)

    def init_log_table(self):
        """初始化日志表格"""
        self.log_table.setHorizontalHeaderLabels(["时间", "人数", "状态"])
        self.log_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.log_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.log_table.setStyleSheet("font: 10pt;")

    def select_file(self):
        """选择输入文件"""
        source_type = self.source_combo.currentText()
        try:
            if source_type == "视频文件":
                path, _ = QFileDialog.getOpenFileName(
                    self, "选择视频", "", "视频文件 (*.mp4 *.avi)"
                )
            elif source_type == "图片":
                path, _ = QFileDialog.getOpenFileName(
                    self, "选择图片", "", "图片文件 (*.jpg *.png)"
                )
            else:
                return

            if path:
                self.source_path = path
                self.status_bar.showMessage(f"已选择：{Path(path).name}")

        except Exception as e:
            QMessageBox.critical(self, "错误", f"文件选择失败: {str(e)}")

    def start_detection(self):
        """启动检测线程"""
        if self.detection_thread and self.detection_thread.isRunning():
            return

        try:
            source_type = self.source_combo.currentText()
            source_map = {"摄像头": "camera", "视频文件": "video", "图片": "image"}

            self.detection_thread = DetectionThread(
                model=self.model,
                source_type=source_map[source_type],
                source_path=getattr(self, "source_path", None),
            )

            self.detection_thread.update_signal.connect(self.update_display)
            self.detection_thread.finished_signal.connect(self.detection_finished)
            self.detection_thread.error_signal.connect(self.handle_error)

            self.start_time = datetime.now()
            self.btn_start.setEnabled(False)
            self.btn_stop.setEnabled(True)
            self.detection_thread.start()

            logger.info(f"开始检测：{source_type}")

        except Exception as e:
            self.handle_error(f"启动失败: {str(e)}")

    def update_display(self, frame, count):
        """更新显示画面"""
        try:
            # 转换颜色空间
            rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_image.shape
            bytes_per_line = ch * w
            qt_img = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)

            self.video_label.setPixmap(
                QPixmap.fromImage(qt_img).scaled(
                    self.video_label.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )

            # 更新人数显示
            self.count_label.setText(f"当前人数：{count}")
            self.record_attendance(count)

        except Exception as e:
            logger.error(f"显示更新失败: {str(e)}")

    def record_attendance(self, count):
        """记录考勤数据"""
        timestamp = datetime.now()
        self.attendance_data.append({"timestamp": timestamp, "count": count})

        # 更新日志表格
        row_pos = self.log_table.rowCount()
        self.log_table.insertRow(row_pos)
        self.log_table.setItem(row_pos, 0, QTableWidgetItem(timestamp.strftime("%H:%M:%S")))
        self.log_table.setItem(row_pos, 1, QTableWidgetItem(str(count)))
        self.log_table.setItem(row_pos, 2, QTableWidgetItem("正常"))
        self.log_table.scrollToBottom()

    def update_resource_usage(self):
        """更新资源使用状态"""
        try:
            # GPU显存
            if torch.cuda.is_available():
                gpu = torch.cuda.get_device_properties(0)
                total_mem = gpu.total_memory / 1024 ** 2
                used_mem = torch.cuda.memory_allocated() / 1024 ** 2
                self.mem_label.setText(f"显存：{used_mem:.1f}MB / {total_mem:.1f}MB")
            else:
                self.mem_label.setText("显存：0MB / 0MB")

            # 系统内存
            mem = psutil.virtual_memory()
            self.status_bar.showMessage(
                f"系统内存使用：{mem.percent}% | CPU使用率：{psutil.cpu_percent()}%"
            )

        except Exception as e:
            logger.warning(f"资源监控失败: {str(e)}")

    def detection_finished(self):
        """检测完成处理"""
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        # self.resource_timer.stop()  # ← 建议移除，让状态栏继续更新
        self.status_bar.showMessage("检测已完成")
        logger.info("检测已完成")

    def handle_error(self, msg):
        """错误处理"""
        QMessageBox.critical(self, "错误", msg)
        self.stop_detection()
        logger.error(msg)

    def stop_detection(self):
        """停止检测"""
        if self.detection_thread and self.detection_thread.isRunning():
            # 正确设置运行标志为 False，而不是调用不存在的 stop() 方法
            self.detection_thread.running = False

            # 等待线程安全退出
            self.detection_thread.wait(3000)  # 最多等待3秒

            # 如果线程还在运行，强制终止
            if self.detection_thread.isRunning():
                self.detection_thread.terminate()
                self.detection_thread.wait()

            torch.cuda.empty_cache()
            logger.info("检测已停止")

            # 重置按钮状态
            self.btn_start.setEnabled(True)
            self.btn_stop.setEnabled(False)
            self.status_bar.showMessage("检测已停止")

    def export_report(self):
        """导出考勤报表"""
        try:
            path, _ = QFileDialog.getSaveFileName(
                self, "导出报表", "", "CSV文件 (*.csv)"
            )

            if not path:
                return

            with open(path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["时间戳", "人数"])
                for entry in self.attendance_data:
                    writer.writerow([entry["timestamp"].isoformat(), entry["count"]])

            QMessageBox.information(self, "成功", f"报表已导出到：{path}")
            logger.info(f"报表已导出：{path}")

        except Exception as e:
            QMessageBox.critical(self, "错误", f"导出失败：{str(e)}")
            logger.error(f"报表导出失败：{str(e)}")

    def closeEvent(self, event):
        """窗口关闭事件"""
        try:
            self.stop_detection()
            # 确保所有资源清理完成
            QApplication.processEvents()
            event.accept()
            logger.info("应用程序正常退出")
        except Exception as e:
            logger.error(f"关闭应用程序时出错: {str(e)}")
            event.accept()  # 无论如何都接受关闭事件


if __name__ == "__main__":
    # Windows平台优化
    if os.name == "nt":
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("AttendanceSystem")
        ctypes.windll.kernel32.SetPriorityClass(
            ctypes.windll.kernel32.GetCurrentProcess(), 0x00008000
        )

    # 创建应用实例
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    window = AttendanceSystem()
    window.show()

    sys.exit(app.exec())



