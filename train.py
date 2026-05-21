from ultralytics import YOLO
import os


def main():
    
    model = YOLO('yolov8n.pt')

    model.train(
        data='data.yaml',    
        epochs=25,           
        imgsz=640,          
        device='cpu',        
        project='calismalar', 
        name='kask_modeli'   
    )

if __name__ == '__main__':
    main()