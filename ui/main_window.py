from __future__ import annotations

import os
import queue
import time
from datetime import datetime
from multiprocessing import shared_memory

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QLineEdit,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ui.stage import StagesPanel
from ui.twins_scan import TwinsScanPanel
from ui.measure_panel import MeasurePanel


class MainWindow(QMainWindow):
    def __init__(
        self,
        frame_queue,
        control_queue,
        initial_mode: str = "forge",
        shared_frame_name: str = "",
        shared_frame_shape: tuple[int, int] = (0, 0),
    ):
        super().__init__()
        self.frame_queue = frame_queue
        self.control_queue = control_queue
        self.current_mode = initial_mode
        self.shared_frame_shape = tuple(shared_frame_shape)
        self.shared_frame_handle = None
        self.shared_frame = None
        if shared_frame_name and len(self.shared_frame_shape) == 2:
            self.shared_frame_handle = shared_memory.SharedMemory(name=shared_frame_name)
            self.shared_frame = np.ndarray(self.shared_frame_shape, dtype=np.uint16, buffer=self.shared_frame_handle.buf)

        self.setWindowTitle("SWIR Hyperspectral Acquisition")
        self.resize(1280, 820)

        self.background_frame = None     # background used for subtraction
        self._background_raw = None      # as captured (before hot-pixel fix)
        self.use_bg_subtraction = False
        # Extra hot pixels found in the background (on top of the camera's
        # factory defect table), corrected in every frame when enabled.
        self.use_hot_correction = False
        self._hot_corrector = None
        self._bg_capture_remaining = 0   # frames left to average into background
        self._bg_accum = None            # accumulator during capture
        self.bg_average_frames = 16      # frames averaged for a background
        self.latest_frame = None
        # Single-frame (snap) acquisition used by the scans: request counter and
        # the last answer from the camera worker, as (snap_id, frame or None).
        self._snap_counter = 0
        self._snap_result = None
        self.latest_status = {}        # most recent camera status (for metadata)
        self._pixel_max = None         # camera's max count (format + ADC depth)
        self.last_display_frame = None
        self._display_levels = (0.0, 16383.0)
        self.profile_pixel = None  # (row, col) for X/Y profiles; None = center
        self.save_dir = r"C:\temp"
        self._hw_roi_active = False   # camera cropped to a hardware ROI
        self.save_filename = "filename"
        self.auto_scale_display = False
        self.frame_count = 0
        self.analysis_frame_counter = 0
        self.last_fps_update = time.time()

        self._build_ui()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_from_worker)
        self.timer.start(8)   # ~120 Hz display poll to match the camera rate

    def _build_ui(self) -> None:
        pg.setConfigOptions(imageAxisOrder="row-major")

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)

        # Controls (left) and viewer (right) live in a draggable splitter so the
        # settings column can be widened when a panel's rows don't fit -- rather
        # than being clipped by a fixed width with no way to scroll sideways.
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter)

        self.stages_panel = StagesPanel()

        controls_tabs = QTabWidget()
        controls_tabs.setMinimumWidth(320)
        controls_tabs.addTab(self._make_tab([
            self._build_camera_group(),
            self._build_processing_group(),
            self._build_save_group(),
        ]), "Camera")
        self.twins_scan_panel = TwinsScanPanel(
            self.stages_panel.twins_ctl,
            frame_source=lambda: self.latest_frame,
            roi_provider=self.get_roi_bounds,
            snap_source=self.snap_frame,
            snap_mode=self.set_snap_mode,
            save_dir=os.path.join(self.save_dir, "twins"))
        controls_tabs.addTab(
            self._make_tab([self.stages_panel.twins_group, self.twins_scan_panel]),
            "TWINS")
        self.measure_panel = MeasurePanel(
            self.stages_panel,
            frame_source=lambda: self.latest_frame,
            roi_provider=self.get_roi_bounds,
            snap_source=self.snap_frame,
            snap_mode=self.set_snap_mode,
            roi_show=self.set_roi_visible,
            bg_provider=lambda: (self.background_frame, self.use_bg_subtraction),
            # Save Measurement files into the SAME folder set in the camera Save group.
            save_dir_provider=lambda: self.save_dir_edit.text().strip() or self.save_dir,
            meta_provider=self._measurement_metadata,
            save_dir=self.save_dir)
        controls_tabs.addTab(self._make_tab([self.measure_panel]), "Measure")
        splitter.addWidget(controls_tabs)

        viewer_container = QWidget()
        viewer_column = QVBoxLayout(viewer_container)
        viewer_column.setContentsMargins(0, 0, 0, 0)
        splitter.addWidget(viewer_container)

        # Keep the viewer as the part that grows/shrinks with the window; give the
        # controls a comfortable default width but let the user drag either way.
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([360, 1000])

        title = QLabel("Camera Viewer")
        title.setStyleSheet("font-size: 20px; font-weight: 600;")
        viewer_column.addWidget(title)

        self.status_label = QLabel("Waiting for camera worker...")
        self.status_label.setWordWrap(True)
        viewer_column.addWidget(self.status_label)

        # ROI selector lives on the live view: tick to show the cyan box, drag
        # it over the region of interest; measurements (TWINS / hyperspectral)
        # read and save these bounds.
        roi_row = QHBoxLayout()
        self.roi_checkbox = QCheckBox("Show measurement ROI (drag the box on the image)")
        self.roi_checkbox.toggled.connect(self.set_roi_visible)
        self.btn_apply_roi = QPushButton("Apply ROI to camera")
        self.btn_apply_roi.setToolTip(
            "Crop the camera readout to the box (Width/Height/OffsetX/OffsetY) so "
            "only the ROI is captured and transmitted — faster scans. The live "
            "view then shows only the ROI; use 'Full frame' to widen it again.")
        self.btn_apply_roi.clicked.connect(self.on_apply_roi)
        self.btn_full_frame = QPushButton("Full frame")
        self.btn_full_frame.setToolTip("Restore full-frame camera readout.")
        self.btn_full_frame.clicked.connect(self.on_full_frame)
        self.roi_bounds_label = QLabel("ROI: full frame")
        self.roi_bounds_label.setStyleSheet("color:#888;")
        roi_row.addWidget(self.roi_checkbox)
        roi_row.addWidget(self.btn_apply_roi)
        roi_row.addWidget(self.btn_full_frame)
        roi_row.addWidget(self.roi_bounds_label)
        roi_row.addStretch()
        viewer_column.addLayout(roi_row)

        self.export_panel = QWidget()
        export_layout = QVBoxLayout(self.export_panel)
        export_layout.setContentsMargins(0, 0, 0, 0)
        export_layout.setSpacing(10)
        viewer_column.addWidget(self.export_panel, 1)

        # Temperature readout — sits just above the intensity (color) bar,
        # right-aligned. Updates every 5 min, or on demand via the Poll button.
        temp_row = QHBoxLayout()
        temp_row.addStretch()
        self.temp_value_label = QLabel("FPGA/Board: -- °C")
        self.temp_value_label.setStyleSheet("font-weight: 600; font-size: 13px;")
        temp_row.addWidget(self.temp_value_label)
        self.btn_poll_temp = QPushButton("Poll")
        self.btn_poll_temp.setFixedWidth(50)
        self.btn_poll_temp.setToolTip("Read the camera temperature now")
        self.btn_poll_temp.clicked.connect(
            lambda: self.control_queue.put({"type": "read_temp"}))
        temp_row.addWidget(self.btn_poll_temp)
        temp_row.addSpacing(26)   # nudge over the colorbar
        export_layout.addLayout(temp_row, 0)

        self.viewer_widget = pg.GraphicsLayoutWidget()
        export_layout.addWidget(self.viewer_widget, 5)

        self.image_plot = self.viewer_widget.addPlot(row=0, col=0)
        self.image_plot.setAspectLocked(True)
        # Images are row-major with row 0 at the TOP; pyqtgraph's y-axis points
        # up by default (row 0 at bottom = upside-down). Invert Y so the display
        # matches sensor orientation (watermark upright, clicks map correctly).
        self.image_plot.invertY(True)
        self.image_plot.hideAxis("left")
        self.image_plot.hideAxis("bottom")
        self.image_plot.setMenuEnabled(False)
        self.image_item = pg.ImageItem()
        self.image_item.setAutoDownsample(True)
        self.image_plot.addItem(self.image_item)

        # Crosshair marking the pixel whose row/column drive the profile plots.
        cross_pen = pg.mkPen("#39ff14", width=1)
        self.v_line = pg.InfiniteLine(angle=90, movable=False, pen=cross_pen)
        self.h_line = pg.InfiniteLine(angle=0, movable=False, pen=cross_pen)
        self.image_plot.addItem(self.v_line, ignoreBounds=True)
        self.image_plot.addItem(self.h_line, ignoreBounds=True)

        # Draggable rectangular ROI for measurements (TWINS scan / hyperspectral).
        # Hidden until "Show ROI" is enabled; bounds read via get_roi_bounds().
        self.roi = pg.RectROI([260, 200], [120, 120],
                              pen=pg.mkPen("c", width=2))
        self.roi.addScaleHandle([1, 1], [0, 0])
        self.roi.addScaleHandle([0, 0], [1, 1])
        self.image_plot.addItem(self.roi)
        self.roi.setVisible(False)
        self.roi.sigRegionChanged.connect(self._update_roi_label)

        # Click the image to choose the profile pixel.
        self.viewer_widget.scene().sigMouseClicked.connect(self.on_image_clicked)

        self.color_map = self._make_color_map("inferno")
        self.color_bar = pg.ColorBarItem(
            values=(0.0, 16383.0),  # 14-bit default; overridden by display range
            colorMap=self.color_map,
            interactive=False,
            width=18,
        )
        self.color_bar.setLabel("right", "Counts")
        self.color_bar.setImageItem(self.image_item, insert_in=self.image_plot)

        plots = QHBoxLayout()
        export_layout.addLayout(plots, 1)

        self.x_profile_plot = pg.PlotWidget(title="Horizontal Profile")
        self._style_profile_plot(self.x_profile_plot)
        self.x_profile_curve = self.x_profile_plot.plot(pen=pg.mkPen("#d9485f", width=2))
        self.x_profile_plot.setMinimumHeight(210)
        self.x_profile_plot.setMaximumHeight(230)
        plots.addWidget(self.x_profile_plot, 1)

        self.y_profile_plot = pg.PlotWidget(title="Vertical Profile")
        self._style_profile_plot(self.y_profile_plot)
        self.y_profile_curve = self.y_profile_plot.plot(pen=pg.mkPen("#1c7ed6", width=2))
        self.y_profile_plot.setMinimumHeight(210)
        self.y_profile_plot.setMaximumHeight(230)
        plots.addWidget(self.y_profile_plot, 1)

        self.fps_label = QLabel("FPS: 0.0")
        self.statusBar().addPermanentWidget(self.fps_label)
        self.apply_color_map(self.color_map_combo.currentText())

    def _make_tab(self, groups: list[QWidget]) -> QScrollArea:
        """Stack the given group widgets vertically inside a scrollable tab."""
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(12)
        for widget in groups:
            layout.addWidget(widget)
        layout.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        # Show a horizontal scrollbar only when the content is wider than the
        # column, so nothing is ever clipped out of reach.
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setWidget(container)
        return scroll

    def _build_camera_group(self) -> QGroupBox:
        group = QGroupBox("Camera")
        layout = QVBoxLayout(group)

        # Camera controls
        connect_button = QPushButton("Connect / Reconnect")
        connect_button.clicked.connect(self.connect_selected_mode)
        disconnect_button = QPushButton("Disconnect")
        disconnect_button.setToolTip(
            "Stop the stream and release the camera, staying offline (no "
            "auto-reconnect). Use this if the image splits / shows wrong pixels "
            "(GigE stream desync), then click Connect / Reconnect to recover.")
        disconnect_button.clicked.connect(self.disconnect_camera)
        start_button = QPushButton("Start")
        start_button.clicked.connect(lambda: self.control_queue.put({"type": "start"}))
        pause_button = QPushButton("Pause")
        pause_button.clicked.connect(lambda: self.control_queue.put({"type": "pause"}))
        conn_row = QHBoxLayout()
        conn_row.addWidget(connect_button)
        conn_row.addWidget(disconnect_button)
        run_row = QHBoxLayout()
        run_row.addWidget(start_button)
        run_row.addWidget(pause_button)
        layout.addLayout(conn_row)
        layout.addLayout(run_row)

        self.backend_label = QLabel("Backend: unknown")
        self.mode_label = QLabel("Requested mode: -")
        self.resolution_label = QLabel("Resolution: -")
        self.serial_label = QLabel("Serial: -")
        self.average_label = QLabel("Averaging: 1")
        self.exposure_status_label = QLabel("Exposure: - ms")
        for _w in (self.backend_label, self.mode_label, self.resolution_label,
                   self.serial_label, self.average_label, self.exposure_status_label):
            layout.addWidget(_w)

        # Connection mode: Forge SWIR (Spinnaker/PySpin) or Mock (synthetic frames).
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["forge", "mock"])
        self.mode_combo.setCurrentText(self.current_mode)
        layout.addWidget(QLabel("Connection mode"))
        layout.addWidget(self.mode_combo)

        # Integration time: type the exact value in the spin box. Range defaults
        # to 1 µs .. 1 s and is replaced with the camera's real limits once it
        # connects (see _apply_exposure_limits). The backend also clamps to what
        # the camera accepts.
        self.INT_MIN_MS, self.INT_MAX_MS = 0.001, 1000.0
        self.integration_spin = QDoubleSpinBox()
        self.integration_spin.setDecimals(3)
        self.integration_spin.setRange(self.INT_MIN_MS, self.INT_MAX_MS)
        self.integration_spin.setSingleStep(0.05)
        self.integration_spin.setSuffix(" ms")
        # Only emit valueChanged when editing is finished (Enter / focus-out), not
        # on every keystroke -- otherwise partial numbers get sent to the camera and
        # its snapped read-back overwrites the box mid-typing.
        self.integration_spin.setKeyboardTracking(False)
        self.integration_spin.valueChanged.connect(self.on_integration_spin_changed)
        layout.addWidget(QLabel("Integration time"))
        layout.addWidget(self.integration_spin)
        self._set_integration_value(0.3, emit=False)

        # Averaging: the backend averages N frames before sending to the GUI.
        self.average_spin = QSpinBox()
        self.average_spin.setRange(1, 256)
        self.average_spin.setValue(1)
        self.average_spin.valueChanged.connect(self.on_average_changed)
        layout.addWidget(QLabel("Averaging"))
        layout.addWidget(self.average_spin)

        # -- Forge SWIR GenICam options (applied through Spinnaker) -----------
        layout.addWidget(QLabel("— Forge SWIR options —"))
        self.opt_combos = {}
        for label, node, options in (
            ("Auto exposure", "ExposureAuto", ["Off", "Once", "Continuous"]),
            ("Pixel format", "PixelFormat", ["Mono16", "Mono12p", "Mono8"]),
            ("ADC bit depth", "AdcBitDepth", ["Bit12", "Bit10", "Bit8"]),
        ):
            row = QHBoxLayout()
            row.addWidget(QLabel(label))
            cb = QComboBox()
            cb.addItems(options)
            cb.currentTextChanged.connect(
                lambda val, n=node: self.control_queue.put(
                    {"type": "set_option", "name": n, "value": val}))
            row.addWidget(cb)
            layout.addLayout(row)
            self.opt_combos[node] = cb

        # Gain: manual only (no auto). Either OFF (minimum gain) or ON at the dB
        # level set here; GainAuto is forced Off so Gain is writable.
        gain_row = QHBoxLayout()
        self.gain_check = QCheckBox("Gain")
        self.gain_check.setToolTip(
            "Manual sensor gain (no auto). Unchecked = minimum gain (off); "
            "checked = the dB level set here. GainAuto is always Off.")
        self.gain_spin = QDoubleSpinBox()
        self.gain_spin.setRange(0.0, 48.0)
        self.gain_spin.setDecimals(2)
        self.gain_spin.setSingleStep(0.5)
        self.gain_spin.setSuffix(" dB")
        self.gain_spin.setValue(0.0)
        self.gain_spin.setEnabled(False)      # editable only when gain is on
        self.gain_check.toggled.connect(self.on_gain_toggled)
        self.gain_spin.valueChanged.connect(self.on_gain_value_changed)
        gain_row.addWidget(self.gain_check)
        gain_row.addWidget(self.gain_spin)
        layout.addLayout(gain_row)

        # Image orientation: the camera's own mirror flags (ReverseX/ReverseY).
        rev_row = QHBoxLayout()
        rev_row.addWidget(QLabel("Flip"))
        self.reverse_x_check = QCheckBox("Reverse X")
        self.reverse_x_check.setToolTip("Mirror the image horizontally (camera ReverseX).")
        self.reverse_x_check.toggled.connect(
            lambda v: self.control_queue.put(
                {"type": "set_option", "name": "ReverseX", "value": bool(v)}))
        self.reverse_y_check = QCheckBox("Reverse Y")
        self.reverse_y_check.setToolTip("Mirror the image vertically (camera ReverseY).")
        self.reverse_y_check.toggled.connect(
            lambda v: self.control_queue.put(
                {"type": "set_option", "name": "ReverseY", "value": bool(v)}))
        rev_row.addWidget(self.reverse_x_check)
        rev_row.addWidget(self.reverse_y_check)
        rev_row.addStretch()
        layout.addLayout(rev_row)

        # Software binning: NxN, horizontal and vertical are kept equal (camera supports independent H/V binning, but we choose to keep it square).
        bin_row = QHBoxLayout()
        bin_row.addWidget(QLabel("Software binning"))
        self.binning_combo = QComboBox()
        # NxN binning; H and V are kept equal. The choices are populated from what
        # the camera reports it supports (see _apply_status).
        self.binning_combo.addItem("1")
        self.binning_combo.setToolTip(
            "Binning, N×N. Sets BinningSelector=All and "
            "BinningHorizontal=BinningVertical=N. Reduces resolution, raises "
            "sensitivity and frame rate. The choices are what the camera supports.")
        self.binning_combo.currentTextChanged.connect(self.on_binning_changed)
        bin_row.addWidget(self.binning_combo)
        layout.addLayout(bin_row)

        # Frame rate is READ-ONLY: the camera's resulting achievable rate at the
        # current exposure/ROI/binning (AcquisitionResultingFrameRate), updated
        # from status. It is not user-settable (the camera free-runs at this rate).
        # The Acquisition Frame Rate can be manually controlled with AcquisitionFrameRateEnable 
        # and AcquisitionFrameRate to specify a frame rate. 
        fr_row = QHBoxLayout()
        fr_row.addWidget(QLabel("Frame rate (Hz)"))
        self.framerate_value = QLabel("--")
        self.framerate_value.setStyleSheet("font-weight:600;")
        self.framerate_value.setToolTip(
            "Resulting frame rate the camera can deliver at the current exposure, "
            "ROI and binning (read-only; AcquisitionResultingFrameRate).")
        fr_row.addWidget(self.framerate_value)
        fr_row.addStretch()
        layout.addLayout(fr_row)

        return group

    def _build_processing_group(self) -> QGroupBox:
        group = QGroupBox("Processing")
        layout = QVBoxLayout(group)

        # --- Background removal: capture a reference (e.g. lens capped / beam
        #     blocked), then subtract it from the live image ---
        bg_row = QHBoxLayout()
        self.btn_capture_bg = QPushButton("Capture background")
        self.btn_capture_bg.clicked.connect(self.capture_background)
        self.btn_clear_bg = QPushButton("Clear")
        self.btn_clear_bg.clicked.connect(self.clear_background)
        bg_row.addWidget(self.btn_capture_bg)
        bg_row.addWidget(self.btn_clear_bg)
        layout.addLayout(bg_row)

        self.bg_checkbox = QCheckBox("Subtract background")
        self.bg_checkbox.toggled.connect(self.on_bg_toggled)
        layout.addWidget(self.bg_checkbox)

        # Extra hot pixels from the captured background (the camera's factory
        # defect table is always corrected on board; this adds the ones still
        # visible). Hot = above the local 5x5 median by > k robust sigma.
        hot_row = QHBoxLayout()
        self.hot_checkbox = QCheckBox("Use background for hot pixel correction")
        self.hot_checkbox.setToolTip(
            "Find additional hot pixels in the captured background (pixels far above "
            "their 5x5 neighbourhood median) and replace them in every frame with the "
            "mean of their neighbours. The camera's factory defect map is always "
            "corrected on board; this adds to it.")
        self.hot_checkbox.toggled.connect(self.on_hot_toggled)
        self.hot_k_spin = QDoubleSpinBox()
        self.hot_k_spin.setDecimals(1)
        self.hot_k_spin.setRange(2.0, 100.0)
        self.hot_k_spin.setSingleStep(0.5)
        self.hot_k_spin.setValue(6.0)
        self.hot_k_spin.setPrefix("> ")
        self.hot_k_spin.setSuffix(" σ")
        self.hot_k_spin.setKeyboardTracking(False)
        self.hot_k_spin.setToolTip("Detection threshold: residual above the local "
                                   "median, in robust standard deviations.")
        self.hot_k_spin.valueChanged.connect(self.on_hot_k_changed)
        hot_row.addWidget(self.hot_checkbox)
        hot_row.addWidget(self.hot_k_spin)
        layout.addLayout(hot_row)
        self.hot_status_label = QLabel("Extra hot pixels: off")
        layout.addWidget(self.hot_status_label)

        self.bg_status_label = QLabel("Background: none")
        layout.addWidget(self.bg_status_label)

        self.color_map_combo = QComboBox()
        self.color_map_combo.addItems(
            ["inferno", "viridis", "magma", "turbo", "coolwarm", "grey"])
        self.color_map_combo.currentTextChanged.connect(self.apply_color_map)
        layout.addWidget(QLabel("Color map"))
        layout.addWidget(self.color_map_combo)

        self.auto_scale_checkbox = QCheckBox("Auto colorbar (scale to frame)")
        self.auto_scale_checkbox.setChecked(self.auto_scale_display)
        self.auto_scale_checkbox.toggled.connect(self.on_auto_scale_toggled)
        layout.addWidget(self.auto_scale_checkbox)

        # With background subtraction, floor the colorbar at 0 so zero is the
        # bottom of the bar (instead of a symmetric ±range with zero in the
        # middle). Uncheck for the symmetric diverging view.
        self.zero_floor_display = True
        self.zero_floor_checkbox = QCheckBox("Colorbar starts at 0 (subtraction)")
        self.zero_floor_checkbox.setChecked(self.zero_floor_display)
        self.zero_floor_checkbox.toggled.connect(self.on_zero_floor_toggled)
        layout.addWidget(self.zero_floor_checkbox)

        # Fixed display range (used when Auto colorbar is OFF)
        layout.addWidget(QLabel("Fixed colorbar range (counts)"))
        range_row = QHBoxLayout()
        self.display_min_spin = QDoubleSpinBox()
        self.display_min_spin.setDecimals(0)
        self.display_min_spin.setRange(-65535, 65535)   # negative floor allowed (subtraction)
        self.display_min_spin.setValue(0)
        self.display_min_spin.setPrefix("Min ")
        self.display_max_spin = QDoubleSpinBox()
        self.display_max_spin.setDecimals(0)
        self.display_max_spin.setRange(1, 65535)
        self.display_max_spin.setValue(16383)
        self.display_max_spin.setPrefix("Max ")
        self.display_min_spin.valueChanged.connect(self.on_display_range_changed)
        self.display_max_spin.valueChanged.connect(self.on_display_range_changed)
        range_row.addWidget(self.display_min_spin)
        range_row.addWidget(self.display_max_spin)
        layout.addLayout(range_row)
        # initial enabled state matches auto toggle (auto starts off -> manual on)
        self.display_min_spin.setEnabled(not self.auto_scale_display)
        self.display_max_spin.setEnabled(not self.auto_scale_display)

        return group

    def _build_save_group(self) -> QGroupBox:
        group = QGroupBox("Save Image")
        layout = QVBoxLayout(group)

        layout.addWidget(QLabel("Folder"))
        dir_row = QHBoxLayout()
        self.save_dir_edit = QLineEdit(self.save_dir)
        browse = QPushButton("Browse")
        browse.clicked.connect(self.browse_save_dir)
        dir_row.addWidget(self.save_dir_edit)
        dir_row.addWidget(browse)
        layout.addLayout(dir_row)

        layout.addWidget(QLabel("Filename"))
        self.filename_edit = QLineEdit(self.save_filename)
        layout.addWidget(self.filename_edit)

        self.btn_save_image = QPushButton("Save image")
        self.btn_save_image.clicked.connect(self.save_image)
        self.btn_save_image.setMinimumHeight(34)
        layout.addWidget(self.btn_save_image)

        self.save_status_label = QLabel("Saved as: <date>.<filename>")
        self.save_status_label.setWordWrap(True)
        layout.addWidget(self.save_status_label)

        return group

    def browse_save_dir(self) -> None:
        start = self.save_dir_edit.text().strip() or self.save_dir
        chosen = QFileDialog.getExistingDirectory(self, "Select save folder", start)
        if chosen:
            self.save_dir_edit.setText(chosen)

    def save_image(self) -> None:
        if self.latest_frame is None:
            QMessageBox.information(self, "No data", "No frame to save yet.")
            return
        save_dir = self.save_dir_edit.text().strip() or self.save_dir
        fname = self.filename_edit.text().strip() or self.save_filename
        try:
            os.makedirs(save_dir, exist_ok=True)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Folder error", f"Cannot create folder:\n{save_dir}\n{e}")
            return

        # Final name = <date>.<filename>  (date = YYYYMMDD_HHMMSS to avoid clashes)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = f"{stamp}.{fname}"
        raw = self.latest_frame
        if raw.dtype != np.uint16:
            raw16 = np.clip(raw, 0, 65535).astype(np.uint16)
        else:
            raw16 = raw
        saved = []

        # 16-bit TIFF (lossless raw data)
        try:
            import tifffile
            tiff_path = os.path.join(save_dir, base + ".tiff")
            tifffile.imwrite(tiff_path, raw16)
            saved.append(os.path.basename(tiff_path))
        except Exception as e:  # noqa: BLE001
            print(f"[save] TIFF failed: {e}")

        # # Raw NumPy (for analysis)
        # try:
        #     np.save(os.path.join(save_dir, base + ".npy"), raw)
        #     saved.append(base + ".npy")
        # except Exception as e:  # noqa: BLE001
        #     print(f"[save] npy failed: {e}")

        # Colormapped PNG matching the current display (levels + colormap)
        try:
            disp = self.last_display_frame if self.last_display_frame is not None else raw
            lo, hi = self._display_levels
            lut = self.color_map.getLookupTable(0.0, 1.0, 256)
            argb, alpha = pg.makeARGB(np.asarray(disp), lut=lut, levels=(lo, hi))
            qimg = pg.makeQImage(argb, alpha, transpose=False)
            png_path = os.path.join(save_dir, base + ".png")
            qimg.save(png_path)
            saved.append(base + ".png")
        except Exception as e:  # noqa: BLE001
            print(f"[save] PNG failed: {e}")

        if saved:
            msg = f"Saved {base}.* to {save_dir}"
            self.save_status_label.setText(msg)
            self.statusBar().showMessage(msg, 4000)
        else:
            self.save_status_label.setText("Save FAILED (see console)")

    def _apply_exposure_limits(self, lo_ms, hi_ms) -> None:
        """Adopt the camera's hardware exposure range for the spin box. No-op
        unless it actually changed (avoids reformatting the widget every frame)."""
        try:
            lo = float(lo_ms)
            hi = float(hi_ms)
        except (TypeError, ValueError):
            return
        if not (lo > 0 and hi > lo):
            return
        if abs(lo - self.INT_MIN_MS) < 1e-9 and abs(hi - self.INT_MAX_MS) < 1e-9:
            return
        self.INT_MIN_MS, self.INT_MAX_MS = lo, hi
        self.integration_spin.blockSignals(True)
        self.integration_spin.setRange(lo, hi)
        self.integration_spin.blockSignals(False)

    def _apply_binning_options(self, options, current) -> None:
        """Fill the binning drop-down with the camera's supported factors and
        select the applied one. Rebuilds the item list only when it changes, and
        never emits a set_binning while syncing."""
        try:
            opts = sorted({int(o) for o in (options or [])})
        except (TypeError, ValueError):
            opts = []
        if not opts:
            opts = [1]
        labels = [str(o) for o in opts]
        existing = [self.binning_combo.itemText(i)
                    for i in range(self.binning_combo.count())]
        self.binning_combo.blockSignals(True)
        if labels != existing:
            self.binning_combo.clear()
            self.binning_combo.addItems(labels)
        target = str(int(current))
        if target in labels and self.binning_combo.currentText() != target:
            self.binning_combo.setCurrentText(target)
        self.binning_combo.blockSignals(False)

    def on_gain_toggled(self, checked: bool) -> None:
        self.gain_spin.setEnabled(checked)
        # GainAuto stays Off either way; ON applies the dB level, OFF drops to the
        # camera's minimum gain (Gain=0 is clamped up to the node's min).
        self.control_queue.put({"type": "set_option", "name": "GainAuto", "value": "Off"})
        value = float(self.gain_spin.value()) if checked else 0.0
        self.control_queue.put({"type": "set_option", "name": "Gain", "value": value})

    def on_gain_value_changed(self, value: float) -> None:
        if self.gain_check.isChecked():
            self.control_queue.put(
                {"type": "set_option", "name": "Gain", "value": float(value)})

    def on_binning_changed(self, text: str) -> None:
        try:
            n = int(text)
        except (TypeError, ValueError):
            return
        self.control_queue.put({"type": "set_binning", "value": n})

    def _set_integration_value(self, integration_ms: float, *, emit: bool) -> None:
        integration_ms = float(np.clip(integration_ms, self.INT_MIN_MS, self.INT_MAX_MS))
        self.integration_spin.blockSignals(True)
        self.integration_spin.setValue(integration_ms)
        self.integration_spin.blockSignals(False)
        if emit:
            self.control_queue.put({"type": "set_exposure", "value": integration_ms})

    def on_integration_spin_changed(self, value: float) -> None:
        self._set_integration_value(value, emit=True)

    def on_average_changed(self, value: int) -> None:
        self.control_queue.put({"type": "set_average", "value": int(value)})

    def connect_selected_mode(self) -> None:
        self.current_mode = self.mode_combo.currentText()
        self.status_label.setText(f"Connecting using {self.current_mode} mode...")
        self.control_queue.put({"type": "connect", "mode": self.current_mode})

    def disconnect_camera(self) -> None:
        """Manually drop the camera and stay offline (no auto-reconnect) until the
        user hits Connect / Reconnect -- for recovering a split/desynced stream."""
        self.status_label.setText("Disconnecting camera...")
        self.control_queue.put({"type": "disconnect"})

    def capture_background(self, *_args) -> None:
        """Average the next N incoming frames into the background reference."""
        self._bg_accum = None
        self._bg_capture_remaining = max(1, int(self.bg_average_frames))
        self.bg_status_label.setText(
            f"Background: capturing ({self._bg_capture_remaining})...")

    def on_bg_toggled(self, checked: bool) -> None:
        self.use_bg_subtraction = checked
        if checked and self.background_frame is None:
            self.bg_status_label.setText("Background: none — click 'Capture background'")

    def clear_background(self, *_args) -> None:
        self._set_background(None)
        self._bg_accum = None
        self._bg_capture_remaining = 0
        self.bg_status_label.setText("Background: none")

    def _set_background(self, raw) -> None:
        """New background as captured (None = none). The hot-pixel map is
        rebuilt from it and the subtraction background gets the same fix."""
        self._background_raw = raw
        self._update_hot_pixels()

    def on_hot_toggled(self, checked: bool) -> None:
        self.use_hot_correction = checked
        self._update_hot_pixels()

    def on_hot_k_changed(self, *_args) -> None:
        if self.use_hot_correction:
            self._update_hot_pixels()

    def _update_hot_pixels(self) -> None:
        """(Re)build the extra hot-pixel map from the raw background and set the
        background used for subtraction (corrected the same way as the frames,
        so a fixed pixel minus the background is not left as a hole)."""
        raw = self._background_raw
        self._hot_corrector = None
        if raw is None or not self.use_hot_correction:
            self.background_frame = raw
            self.hot_status_label.setText(
                "Extra hot pixels: capture a background first"
                if self.use_hot_correction else "Extra hot pixels: off")
            return
        from instruments.hot_pixels import HotPixelCorrector, find_hot_pixels
        k = float(self.hot_k_spin.value())
        self._hot_corrector = HotPixelCorrector(find_hot_pixels(raw, k))
        self.background_frame = self._hot_corrector.apply(raw)
        n = self._hot_corrector.count
        self.hot_status_label.setText(
            f"Extra hot pixels: {n} corrected (> {k:g} σ), plus factory map")

    def _hot_correct(self, frame):
        """Frame with the extra hot pixels replaced (unchanged if off, or if the
        frame geometry no longer matches the background)."""
        corrector = self._hot_corrector
        if corrector is None or frame is None:
            return frame
        return corrector.apply(frame)

    def on_auto_scale_toggled(self, checked: bool) -> None:
        self.auto_scale_display = checked
        self.display_min_spin.setEnabled(not checked)
        self.display_max_spin.setEnabled(not checked)
        self._refresh_color_levels()

    def on_zero_floor_toggled(self, checked: bool) -> None:
        self.zero_floor_display = checked
        self._refresh_color_levels()   # fixed mode applies now; auto applies next frame

    def on_display_range_changed(self, *_args) -> None:
        self._refresh_color_levels()

    def _apply_pixel_max(self, pixel_max) -> None:
        """Fit the fixed colorbar range to the camera's maximum count (from
        PixelFormat + AdcBitDepth): the Min/Max boxes are limited to it and, each
        time it CHANGES (connect, new ADC depth or format), the range is reset to
        0 .. max. A Max typed by the user is kept until the camera max changes."""
        try:
            pmax = int(pixel_max)
        except (TypeError, ValueError):
            return
        if pmax <= 0 or pmax == self._pixel_max:
            return
        self._pixel_max = pmax
        for spin, lo, value in ((self.display_min_spin, -pmax, 0),
                                (self.display_max_spin, 1, pmax)):
            spin.blockSignals(True)
            spin.setRange(lo, pmax)
            spin.setValue(value)
            spin.blockSignals(False)
        self._refresh_color_levels()
        # The Measure tab's saturation threshold follows the same maximum.
        panel = getattr(self, "measure_panel", None)
        if panel is not None:
            panel.set_saturation_max(pmax)

    def _refresh_color_levels(self) -> None:
        """Apply the fixed colorbar range immediately (auto updates per frame)."""
        if self.auto_scale_display:
            return
        lo = float(self.display_min_spin.value())
        hi = float(self.display_max_spin.value())
        if hi <= lo:
            hi = lo + 1.0
        self.color_bar.setLevels((lo, hi))

    def on_image_clicked(self, event) -> None:
        """Pick the pixel whose row/column drive the horizontal/vertical profiles."""
        if self.latest_frame is None:
            return
        scene_pos = event.scenePos()
        if not self.image_plot.sceneBoundingRect().contains(scene_pos):
            return
        image_pos = self.image_item.mapFromScene(scene_pos)
        col = int(np.floor(image_pos.x()))
        row = int(np.floor(image_pos.y()))
        height, width = self.latest_frame.shape
        if col < 0 or row < 0 or col >= width or row >= height:
            return
        self.profile_pixel = (row, col)
        self._update_crosshair()
        # refresh immediately so the profiles jump to the new pixel
        if self.latest_frame is not None:
            self._update_profiles(self.latest_frame)

    def _profile_rc(self, shape) -> tuple[int, int]:
        height, width = shape
        if self.profile_pixel is None:
            return height // 2, width // 2
        row, col = self.profile_pixel
        return int(np.clip(row, 0, height - 1)), int(np.clip(col, 0, width - 1))

    def _update_crosshair(self) -> None:
        if self.latest_frame is None:
            return
        row, col = self._profile_rc(self.latest_frame.shape)
        self.v_line.setPos(col + 0.5)
        self.h_line.setPos(row + 0.5)

    def set_roi_visible(self, visible: bool) -> None:
        self.roi.setVisible(visible)
        self._update_roi_label()

    def _update_roi_label(self) -> None:
        if self._hw_roi_active:
            self.roi_bounds_label.setText(
                "ROI: applied to camera — press 'Full frame' to reset")
            return
        roi = self._roi_box_bounds()
        if roi is None:
            self.roi_bounds_label.setText("ROI: full frame")
        else:
            r0, r1, c0, c1 = roi
            self.roi_bounds_label.setText(
                f"ROI: rows {r0}-{r1}, cols {c0}-{c1}  ({r1-r0}×{c1-c0} px)")

    def on_apply_roi(self) -> None:
        """Push the drawn box to the camera as a hardware ROI (crop readout)."""
        bounds = self._roi_box_bounds()
        if bounds is None:
            self.status_label.setText(
                "Draw the ROI box first (tick 'Show measurement ROI'), then Apply.")
            return
        r0, r1, c0, c1 = bounds
        self.control_queue.put({"type": "set_roi", "row0": r0, "row1": r1,
                                "col0": c0, "col1": c1})
        self._hw_roi_active = True
        # Geometry changed: an old full-frame background no longer matches.
        self._set_background(None)
        # The box is meaningless on the cropped view; hide it until Full frame.
        self.roi_checkbox.setChecked(False)
        self._update_roi_label()

    def on_full_frame(self) -> None:
        """Restore full-frame readout on the camera."""
        self.control_queue.put({"type": "reset_roi"})
        self._hw_roi_active = False
        self._set_background(None)
        self._update_roi_label()

    def get_roi_bounds(self):
        """ROI for SOFTWARE processing. None once a hardware ROI is active -- the
        streamed frame is already the ROI, so the measure/scan path must not crop
        again -- otherwise the drawn box (or None when hidden)."""
        if self._hw_roi_active:
            return None
        return self._roi_box_bounds()

    def _roi_box_bounds(self):
        """The drawn ROI box as (row0, row1, col0, col1) clamped to the current
        frame, or None when the box is hidden / there is no frame yet."""
        if self.latest_frame is None or not self.roi.isVisible():
            return None
        try:
            st = self.roi.state
            x0 = max(0, int(st["pos"].x()))
            y0 = max(0, int(st["pos"].y()))
            rw = max(1, int(st["size"].x()))
            rh = max(1, int(st["size"].y()))
        except Exception:  # noqa: BLE001
            return None
        h, w = self.latest_frame.shape
        r0, r1 = min(y0, h - 1), min(y0 + rh, h)
        c0, c1 = min(x0, w - 1), min(x0 + rw, w)
        if r1 <= r0 or c1 <= c0:
            return None
        return (r0, r1, c0, c1)

    def _update_profiles(self, display_frame: np.ndarray) -> None:
        row, col = self._profile_rc(display_frame.shape)
        self.x_profile_curve.setData(display_frame[row, :])
        self.y_profile_curve.setData(display_frame[:, col])
        self.x_profile_plot.setTitle(f"Horizontal Profile (row {row})")
        self.y_profile_plot.setTitle(f"Vertical Profile (col {col})")

    def _style_profile_plot(self, plot: pg.PlotWidget) -> None:
        plot.setBackground("w")
        axis_pen = pg.mkPen("#666666", width=1)
        text_pen = "#333333"
        for axis_name in ("left", "bottom"):
            axis = plot.getAxis(axis_name)
            axis.setPen(axis_pen)
            axis.setTextPen(text_pen)
            axis.setStyle(tickLength=6)

    def _make_color_map(self, name: str) -> pg.ColorMap:
        gradients = {
            "inferno": [
                (0.0, (0, 0, 4, 255)),
                (0.35, (87, 15, 109, 255)),
                (0.7, (187, 55, 84, 255)),
                (1.0, (252, 255, 164, 255)),
            ],
            "viridis": [
                (0.0, (68, 1, 84, 255)),
                (0.35, (59, 82, 139, 255)),
                (0.7, (33, 145, 140, 255)),
                (1.0, (253, 231, 37, 255)),
            ],
            "magma": [
                (0.0, (0, 0, 4, 255)),
                (0.4, (81, 18, 123, 255)),
                (0.75, (182, 55, 121, 255)),
                (1.0, (252, 253, 191, 255)),
            ],
            "turbo": [
                (0.0, (48, 18, 59, 255)),
                (0.25, (33, 144, 241, 255)),
                (0.5, (124, 255, 121, 255)),
                (0.75, (250, 186, 57, 255)),
                (1.0, (122, 4, 3, 255)),
            ],
            "coolwarm": [   # diverging: blue -> white -> red (zero = white mid)
                (0.0, (59, 76, 192, 255)),
                (0.5, (221, 221, 221, 255)),
                (1.0, (180, 4, 38, 255)),
            ],
            "grey": [
                (0.0, (0, 0, 0, 255)),
                (1.0, (255, 255, 255, 255)),
            ],
        }
        ticks = gradients[name]
        return pg.ColorMap(pos=[tick[0] for tick in ticks], color=[tick[1] for tick in ticks])

    def apply_color_map(self, name: str) -> None:
        self.color_map = self._make_color_map(name)
        self.image_item.setColorMap(self.color_map)
        self.color_bar.setColorMap(self.color_map)

    def update_from_worker(self) -> None:
        latest_frame_packet = None
        try:
            while not self.frame_queue.empty():
                packet = self.frame_queue.get_nowait()
                if packet["type"] == "status":
                    self._apply_status(packet["status"])
                elif packet["type"] == "frame":
                    latest_frame_packet = packet
                elif packet["type"] == "snap_failed":
                    self._snap_result = (packet.get("snap_id"), None)
        except queue.Empty:
            pass

        if latest_frame_packet is None:
            return

        frame = latest_frame_packet.get("frame")
        if latest_frame_packet.get("shared") and self.shared_frame is not None:
            frame_shape = tuple(latest_frame_packet.get("shape", (0, 0)))
            if len(frame_shape) == 2 and frame_shape[0] > 0 and frame_shape[1] > 0:
                frame = self.shared_frame[: frame_shape[0], : frame_shape[1]].copy()
        if frame is not None:
            raw = frame
            frame = self._hot_correct(frame)   # extra hot pixels (if enabled)
            snap_id = latest_frame_packet.get("snap_id")
            if snap_id is not None:
                # Hand the snapped frame to the waiting scan thread BEFORE the
                # (slower) display update.
                self._snap_result = (snap_id, frame)
            self._apply_frame(frame, raw)

    def set_snap_mode(self, enabled: bool, frames_per_point: int = 1) -> None:
        """Camera to software-trigger mode for a scan (one trigger per point;
        frames_per_point > 1 -> one burst per point), or back to free-running.
        Queued in order, so it takes effect before later snaps."""
        self.control_queue.put({"type": "snap_mode", "value": bool(enabled),
                                "frames": max(1, int(frames_per_point))})

    def snap_frame(self, first: bool = True, timeout_s: float | None = None):
        """Acquire ONE new frame on demand and return it (None on failure or
        timeout). `first` marks the first frame of a scan point (fires the
        trigger; later frames of the point come from the same burst). Called
        from the scan thread: sends a "snap" request to the
        camera worker and waits for the frame tagged with the same id, so a frame
        that was already in flight can never be taken for it."""
        self._snap_counter += 1
        sid = self._snap_counter
        if timeout_s is None:
            s = self.latest_status or {}
            exp_s = float(s.get("exposure_ms") or 0.0) / 1000.0
            avg = max(1, int(s.get("average_count") or 1))
            timeout_s = 3.0 + 2.0 * exp_s * avg
        self.control_queue.put({"type": "snap", "id": sid, "first": bool(first)})
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            res = self._snap_result
            if res is not None and res[0] == sid:
                return res[1]
            time.sleep(0.001)
        return None

    def _measurement_metadata(self) -> dict:
        """Camera state embedded into the saved Measurement hypercube metadata."""
        s = self.latest_status or {}
        return {
            "camera_serial": s.get("serial_number"),
            "backend": s.get("backend"),
            "exposure_ms": s.get("exposure_ms"),
            "exposure_auto": s.get("exposure_auto"),
            "averaging": s.get("average_count"),
            "gain_db": s.get("gain_db"),
            "gain_auto": s.get("gain_auto"),
            "binning": s.get("binning"),
            "pixel_format": s.get("pixel_format"),
            "adc_bit_depth": s.get("adc_bit_depth"),
            "pixel_max_counts": s.get("pixel_max"),
            "factory_defect_correction": s.get("defect_correction"),
            "defect_correction_mode": s.get("defect_correction_mode"),
            "extra_hot_pixel_correction": self._hot_corrector is not None,
            "extra_hot_pixel_threshold_sigma": (float(self.hot_k_spin.value())
                                                if self._hot_corrector is not None else None),
            "extra_hot_pixel_count": (self._hot_corrector.count
                                      if self._hot_corrector is not None else 0),
            "extra_hot_pixel_rc": (self._hot_corrector.coordinates().tolist()
                                   if self._hot_corrector is not None else []),
            "frame_rate_hz": s.get("frame_rate_hz"),
            "reverse_x": s.get("reverse_x"),
            "reverse_y": s.get("reverse_y"),
            # Absolute ROI on the sensor (camera units, referred to the binned
            # image) + the streamed frame size.
            "roi_offset_x": s.get("offset_x"),
            "roi_offset_y": s.get("offset_y"),
            "roi_width": s.get("width"),
            "roi_height": s.get("height"),
            "hardware_roi": bool(self._hw_roi_active),
            "board_temp_c": s.get("board_temp_c"),
            "save_filename_camera": self.save_filename,
        }

    def _apply_status(self, status: dict) -> None:
        self.latest_status = status     # keep for Measurement metadata
        self.backend_label.setText(f"Backend: {status.get('backend', 'unknown')}")
        requested_mode = status.get("requested_mode", self.current_mode) or self.current_mode
        self.current_mode = requested_mode
        self.mode_label.setText(f"Requested mode: {requested_mode}")
        if self.mode_combo.currentText() != requested_mode:
            self.mode_combo.setCurrentText(requested_mode)

        width = status.get("width", 0)
        height = status.get("height", 0)
        resolution = f"{width} x {height}" if width and height else "-"
        self.resolution_label.setText(f"Resolution: {resolution}")
        self.serial_label.setText(f"Serial: {status.get('serial_number') or '-'}")

        average_count = int(status.get("average_count", 1) or 1)
        exposure_ms = float(status.get("exposure_ms", 0.3) or 0.3)
        self.average_label.setText(f"Averaging: {average_count}")
        self.exposure_status_label.setText(f"Exposure: {exposure_ms:.2f} ms")
        if self.average_spin.value() != average_count:
            self.average_spin.blockSignals(True)
            self.average_spin.setValue(average_count)
            self.average_spin.blockSignals(False)
        # Adopt the camera's real exposure range (read from hardware) so the
        # slider/spin span exactly what the sensor supports.
        self._apply_exposure_limits(status.get("exposure_min_ms"),
                                    status.get("exposure_max_ms"))
        self._set_integration_value(exposure_ms, emit=False)

        # Read-only resulting frame rate (updates with exposure/ROI/binning).
        fr = status.get("frame_rate_hz")
        self.framerate_value.setText(
            f"{fr:.2f}" if isinstance(fr, (int, float)) and fr == fr else "--")

        # Populate the drop-down with the factors the camera supports and select
        # the one actually applied -- without re-triggering a set_binning command.
        self._apply_binning_options(status.get("binning_options"),
                                    int(status.get("binning", 1) or 1))

        # Show the camera's ACTUAL GenICam options (not the combos' defaults),
        # without sending them back to the camera.
        for node, key in (("ExposureAuto", "exposure_auto"),
                          ("PixelFormat", "pixel_format"),
                          ("AdcBitDepth", "adc_bit_depth")):
            value = status.get(key)
            cb = self.opt_combos.get(node)
            if not value or cb is None or cb.currentText() == value:
                continue
            cb.blockSignals(True)
            if cb.findText(value) < 0:
                cb.addItem(value)
            cb.setCurrentText(value)
            cb.blockSignals(False)

        # Colorbar range follows the camera's real maximum count.
        self._apply_pixel_max(status.get("pixel_max"))

        # Board/FPGA temperature (°C). NaN -> "--".
        board = float(status.get("board_temp_c", float("nan")))
        b_txt = f"{board:.1f} °C" if board == board else "-- °C"
        self.temp_value_label.setText(f"FPGA/Board: {b_txt}")

        state = "connected" if status.get("connected") else "offline"
        acquisition = "acquiring" if status.get("acquiring") else "idle"
        self.status_label.setText(f"Camera is {state}, {acquisition}. {status.get('message', '')}")

    def _apply_frame(self, frame: np.ndarray, raw: np.ndarray | None = None) -> None:
        self.latest_frame = frame

        # Background capture: average N incoming frames into background_frame.
        # Uses the UNcorrected frames, so pixels already in the hot-pixel map
        # are found again (and the map does not shrink) on the next capture.
        if self._bg_capture_remaining > 0:
            f32 = (raw if raw is not None else frame).astype(np.float32)
            self._bg_accum = f32 if self._bg_accum is None else self._bg_accum + f32
            self._bg_capture_remaining -= 1
            if self._bg_capture_remaining == 0:
                n = max(1, int(self.bg_average_frames))
                self._set_background(self._bg_accum / n)
                self._bg_accum = None
                self.bg_status_label.setText(f"Background: captured (avg {n})")
            else:
                self.bg_status_label.setText(
                    f"Background: capturing ({self._bg_capture_remaining})...")

        subtracting = (self.use_bg_subtraction and self.background_frame is not None
                       and self.background_frame.shape == frame.shape)
        if subtracting:
            display_frame = frame.astype(np.float32) - self.background_frame
        else:
            display_frame = frame
        self.last_display_frame = display_frame

        self.image_item.setImage(display_frame, autoLevels=False)
        self.analysis_frame_counter += 1
        if self.analysis_frame_counter % 3 == 0:
            if subtracting:
                if self.auto_scale_display:
                    if self.zero_floor_display:
                        # Floor at 0: colorbar runs 0..max, so zero is the bottom.
                        fmax = float(np.nanmax(display_frame)) if display_frame.size else 1.0
                        self.color_bar.setLevels((0.0, max(fmax, 1.0)))
                    else:
                        # Symmetric ±range (diverging view, zero in the middle).
                        max_abs = float(np.nanmax(np.abs(display_frame))) if display_frame.size else 1.0
                        max_abs = max(max_abs, 1.0)
                        self.color_bar.setLevels((-max_abs, max_abs))
                else:
                    # Fixed range: honor the user's Min (their zero) and Max.
                    lo = float(self.display_min_spin.value())
                    hi = float(self.display_max_spin.value())
                    if hi <= lo:
                        hi = lo + 1.0
                    self.color_bar.setLevels((lo, hi))
            else:
                if self.auto_scale_display:
                    fmin = float(np.nanmin(display_frame)) if display_frame.size else 0.0
                    fmax = float(np.nanmax(display_frame)) if display_frame.size else 1.0
                    if fmax <= fmin:
                        fmax = fmin + 1.0
                    self.color_bar.setLevels((fmin, fmax))
                else:
                    lo = float(self.display_min_spin.value())
                    hi = float(self.display_max_spin.value())
                    if hi <= lo:
                        hi = lo + 1.0
                    self.color_bar.setLevels((lo, hi))
            try:
                self._display_levels = tuple(self.color_bar.levels())
            except Exception:  # noqa: BLE001
                pass
            self._update_crosshair()
            self._update_profiles(display_frame)

        self.frame_count += 1
        now = time.time()
        if now - self.last_fps_update >= 1.0:
            fps = self.frame_count / (now - self.last_fps_update)
            self.fps_label.setText(f"FPS: {fps:.1f}")
            self.frame_count = 0
            self.last_fps_update = now

    def closeEvent(self, event) -> None:
        if hasattr(self, "measure_panel"):
            self.measure_panel.shutdown()
        if hasattr(self, "stages_panel"):
            self.stages_panel.shutdown()
        self.control_queue.put({"type": "stop"})
        if self.shared_frame_handle is not None:
            self.shared_frame_handle.close()
        super().closeEvent(event)
