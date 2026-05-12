import sys
import os
import cv2
import numpy as np

# Using PySide6 as per your setup
from PySide6.QtWidgets import QApplication, QMainWindow, QFileDialog, QMessageBox
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtCore import Qt

# Import your generated UI
from ui.mainui import Ui_MainWindow 

from ultralytics import YOLO
from tensorflow import keras

# ---------------------------------------------------------------------------
# CRITICAL: Do NOT change this list to English. 
# These are the actual characters on the license plates.
# ---------------------------------------------------------------------------
CHARACTERS = ["京", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", "苏", "浙", "皖", "闽", "赣", "鲁", "豫",
              "鄂", "湘", "粤", "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新", "0", "1", "2",
              "3", "4", "5", "6", "7", "8", "9", "A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M",
              "N", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z"]

class LicensePlateApp(QMainWindow, Ui_MainWindow):
    def __init__(self):
        super().__init__()
        self.setupUi(self)
        
        # ==================================================================
        # OVERRIDE UI TEXT TO ENGLISH
        # This ensures the interface is English even if mainui.py is Chinese
        # ==================================================================
        self.setWindowTitle("ALPR System based on YOLOv11 + CNN")
        self.label_2.setText("License Plate Recognition System") # The top header
        self.pushButton_UploadImg.setText("Upload Image")
        self.pushButton_DetectPlate.setText("Detect Plate")
        self.pushButton_RecognizePlate.setText("Recognize")
        self.pushButton_Clear.setText("Clear All")
        # ==================================================================

        # Initialize variables
        self.original_image = None
        self.cropped_plate = None
        
        # Load Models
        print("Loading models, please wait...")
        try:
            # Load YOLO
            self.yolo_model = YOLO('best.pt')
            
            # Load CNN
            cnn_path = 'training_result/final_model.h5'
            if not os.path.exists(cnn_path):
                 cnn_path = 'training_results/final_model.h5'
            
            self.cnn_model = keras.models.load_model(cnn_path)
            print("Models loaded successfully!")
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load models: {str(e)}")

        # Bind Buttons
        self.pushButton_UploadImg.clicked.connect(self.upload_image)
        self.pushButton_DetectPlate.clicked.connect(self.detect_plate)
        self.pushButton_RecognizePlate.clicked.connect(self.recognize_plate)
        self.pushButton_Clear.clicked.connect(self.clear_all)

    def upload_image(self):
        """Upload Image"""
        # File dialog text translated to English
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Image", "", "Images (*.jpg *.png *.jpeg)")
        if file_path:
            # Read image using numpy to handle potential non-ASCII paths
            self.original_image = cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), -1)
            self.show_image(self.original_image, self.label_input)

    def detect_plate(self):
        """YOLO Detection"""
        if self.original_image is None:
            QMessageBox.warning(self, "Warning", "Please upload an image first.")
            return

        # YOLO Inference
        results = self.yolo_model(self.original_image)
        result = results[0]

        if len(result.boxes) == 0:
            QMessageBox.warning(self, "Warning", "No license plate detected.")
            return

        # Get Coordinates
        box = result.boxes.xyxy[0].cpu().numpy().astype(int)
        x1, y1, x2, y2 = box

        # 1. Draw Bounding Box on Original Image
        draw_img = self.original_image.copy()
        cv2.rectangle(draw_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        self.show_image(draw_img, self.label_input) 

        # 2. Crop and Show Plate
        self.cropped_plate = self.original_image[y1:y2, x1:x2]
        self.show_image(self.cropped_plate, self.label_chepai)

    def recognize_plate(self):
        """CNN Recognition"""
        if self.cropped_plate is None:
            QMessageBox.warning(self, "Warning", "Please detect the license plate first.")
            return

        try:
            # Preprocessing
            img_resize = cv2.resize(self.cropped_plate, (240, 80))
            img_input = img_resize.reshape(1, 80, 240, 3)
            
            # Prediction
            pred = self.cnn_model.predict(img_input)
            pred = np.array(pred).reshape(7, 65)
            
            # Decode Result
            chars = ''
            for arg in np.argmax(pred, axis=1):
                chars += CHARACTERS[arg] # Keep using Chinese characters for the result string
            
            # Format String (e.g., 苏A·12345)
            final_text = chars[0:2] + '·' + chars[2:]
            
            # Display Result
            self.label_carNumber.setText(final_text)
            self.label_carNumber.setStyleSheet("font-size: 30px; font-weight: bold; color: black;")
            
        except Exception as e:
            QMessageBox.warning(self, "Error", f"Recognition Error: {str(e)}")

    def clear_all(self):
        """Clear Interface"""
        self.label_input.clear()
        self.label_chepai.clear()
        self.label_carNumber.clear()
        self.original_image = None
        self.cropped_plate = None

    def show_image(self, img, label_widget):
        """Helper to display OpenCV image on QWidget"""
        if img is None: return
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = img_rgb.shape
        bytes_per_line = ch * w
        q_img = QImage(img_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img)
        label_widget.setPixmap(pixmap.scaled(label_widget.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = LicensePlateApp()
    window.show()
    sys.exit(app.exec())