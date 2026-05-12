# -*- coding: utf-8 -*-

from ultralytics import YOLO

if __name__ == '__main__':

    # Load a model
    model = YOLO(model=r'best.pt')
    model.predict(source=r'test_images/single_blue.jpg',
                  save=True,
                  show=False,
                  save_crop=True
                  )
