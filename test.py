import cv2
import os
from datetime import datetime
from ultralytics import YOLO


folder = "ihlal_goruntuleri"
if not os.path.exists(folder):
    os.makedirs(folder)

model = YOLO('best.pt')
cap = cv2.VideoCapture(0)


last_save_time = datetime.now()

while cap.isOpened():
    success, frame = cap.read()
    if not success: break

    
    results = model(frame, verbose=False)
    violation_detected = False 

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = int(box.cls[0])
            conf = box.conf[0]  
            label = model.names[cls]
            
            
            if label == 'no_helmet':
                color = (0, 0, 255) 
                display_label = f"DANGER: No Helmet %{conf*100:.0f}"
                violation_detected = True 
            else:
                color = (0, 255, 0) 
                display_label = f"SAFE: Helmet %{conf*100:.0f}"

            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            cv2.putText(frame, display_label, (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    if violation_detected:
        current_time = datetime.now()
        
        if (current_time - last_save_time).total_seconds() > 10:
            timestamp = current_time.strftime("%Y%m%d_%H%M%S")
            file_path = f"{folder}/ihlal_{timestamp}.jpg"
            cv2.imwrite(file_path, frame)
            print(f"[UYARI] İhlal kaydedildi: {file_path}")
            last_save_time = current_time

    
    cv2.imshow("Automated Safety Helmet Detection System", frame)
    
    
    if cv2.waitKey(1) & 0xFF == ord("q"): break

cap.release()
cv2.destroyAllWindows()