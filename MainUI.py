# -*- coding: utf-8 -*-

import json
import os
import random
import sys
import tensorflow as tf

from ALPR_predict import cnn_predict

tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
from tensorflow import keras
from plate_align import refine_corners_with_contours, four_point_transform
from ultralytics import YOLO

sys.path.append('ui')
import cv2
import numpy as np
from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow, QMenu
from PySide6.QtGui import QImage, QPixmap, QCursor
from ui.mainui import Ui_MainWindow




class LPRWindow(QMainWindow,Ui_MainWindow):
    def __init__(self):
        super().__init__()
        self.setupUi(self)
        self.model =  YOLO(model='best.pt')   # 加载模型
        self.cnn = keras.models.load_model('training_result/final_model.h5')
        self.model.predict(np.zeros((48, 48, 3)))
        cnn_predict(self.cnn, [np.zeros((80, 240, 3))])
        self.weight = 0.975

        self.yolo_init()




    def yolo_init(self):

        self.pushButton_UploadImg.clicked.connect(self.open_src_file)  # select local file
        self.pushButton_DetectPlate.clicked.connect(self.img_predict)  # pause/start
        self.pushButton_RecognizePlate.clicked.connect(self.carNumber_predict)  # termination
        self.pushButton_Clear.clicked.connect(self.stop)  # termination






    # select local file
    def open_src_file(self):
        name, _ = QFileDialog.getOpenFileName(self, 'Video/image', 'test_images',"Pic File(*.mp4 *.mkv *.avi *.flv *.jpg *.png)")

        if name:
            self.source = name
            print('Loaded file：{}'.format(os.path.basename(name)))
            self.stop()

            self.show_image(name, self.label_input, 'path')





    # 主窗口显示原图与检测结果
    @staticmethod
    def show_image(img, label, flag):
        try:
            if flag == "path":
                img_src = cv2.imdecode(np.fromfile(img, dtype=np.uint8), -1)
            else:
                img_src = img
            ih, iw, _ = img_src.shape

            # 根据标签窗口的大小调整图像的大小
            w = label.geometry().width()   # 获取 QLabel 组件的当前宽度
            h = label.geometry().height()  # 获取 QLabel 组件的当前高度

            # 以重置标签的尺寸
            label.setFixedSize(w, h)

            # 根据原始图像和 QLabel 组件的大小，等比例缩放原始图像
            if iw / w > ih / h:    # 如果原始图像的宽度比高度大，按照宽度比例缩放
                scal = w / iw
                nw = w
                nh = int(scal * ih)
            else:     # 如果原始图像的高度比宽度大，按照高度比例缩放
                scal = h / ih
                nw = int(scal * iw)
                nh = h

            # Resize the image
            img_src_ = cv2.resize(img_src, (nw, nh))

            # 将 OpenCV 图像转换为 QImage 对象，并将其显示在 QLabel 组件中
            frame = cv2.cvtColor(img_src_, cv2.COLOR_BGR2RGB)
            img = QImage(frame.data, frame.shape[1], frame.shape[0], frame.shape[2] * frame.shape[1],QImage.Format_RGB888)

            # 将 QImage 对象转换为 QPixmap 对象，并将其显示在 QLabel 组件中
            label.setPixmap(QPixmap.fromImage(img))

        except Exception as e:
            print(repr(e))


    # 预测图片
    def img_predict(self):
        try:
            image = cv2.imread(self.source)
            if image is None:
                raise ValueError(f"无法读取图像: {self.source}")

            results = self.model.predict(source=image, show=False, save=False)
            result = next(iter(results))

            # 检查是否检测到车牌
            if len(result.boxes) == 0:
                print("未检测到车牌")
                return None, None, None, None

            # 获取边界框坐标
            bbox = result.boxes.xyxy[0].tolist()
            print(f"检测到的边界框: {bbox}")

            # 从边界框生成初始角点
            x_min, y_min, x_max, y_max = bbox
            initial_corners = np.array([
                [x_min, y_min],  # 左上
                [x_max, y_min],  # 右上
                [x_max, y_max],  # 右下
                [x_min, y_max]  # 左下
            ], dtype="float32")

            image_box =result.plot()

            # 显示图片
            self.show_image(image_box, self.label_input, 'img')  # left

            refined_corners = refine_corners_with_contours(image, initial_corners, result, self.weight)


            # 应用透视变换矫正车牌
            self.roi_img,self.warped_img = four_point_transform(image, refined_corners)

            self.show_image(self.roi_img, self.label_chepai, 'img')  # left


            return bbox, initial_corners, image, result

        except Exception as e:
            print(f"预测过程中发生错误: {e}")
            return None, None, None, None

    def carNumber_predict(self):

        # 进行车牌识别
        lpr_results = cnn_predict(self.cnn, self.warped_img)
        print(lpr_results)

        # 检查识别结果
        if not lpr_results:  # 空列表表示没有识别到有效车牌
            self.label_carNumber.setText("未识别到车牌")
        else:
            # 提取识别结果文本（只取第一个识别结果）
            plate_text = lpr_results[0][1]
            self.label_carNumber.setText(plate_text)






    def stop(self):
        self.label_input.clear()
        self.label_chepai.clear()
        self.label_carNumber.clear()





if __name__ == "__main__":
    app = QApplication(sys.argv)
    Home = LPRWindow()
    Home.show()
    sys.exit(app.exec())