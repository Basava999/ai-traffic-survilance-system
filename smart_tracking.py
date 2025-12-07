
import cv2
import numpy as np
from ultralytics import YOLO
import csv
import winsound
import threading
import time
import math

model = YOLO("yolov8n.pt")

# Assign colors
np.random.seed(42)
colors = np.random.randint(0, 255, size=(len(model.names), 3), dtype=int)

# CSV log
csv_file = open("smart_monitor_log.csv", "w", newline="")
csv_writer = csv.writer(csv_file)
csv_writer.writerow(["Frame", "ObjectID", "Class", "Confidence", "Speed(km/h)", "InZone"])

# Trackers dictionary: id -> {'positions': [(x,y,time), ...], 'speed': 0}
trajectories = {}

# Constants for Speed Estimation (Calibration required for real accuracy)
# Assuming 1 meter is roughly 30 pixels in the video perspective (highly dependent on camera)
PIXELS_PER_METER = 20 

def play_alert(freq):
    # Run sound in a separate thread to prevent blocking
    threading.Thread(target=winsound.Beep, args=(freq, 300), daemon=True).start()

def draw_corner_rect(img, bbox, line_length=15, line_thickness=2, color=(0, 255, 0)):
    x, y, w, h = bbox
    x1, y1 = x, y
    x2, y2 = x + w, y + h

    # Top Left
    cv2.line(img, (x1, y1), (x1 + line_length, y1), color, line_thickness)
    cv2.line(img, (x1, y1), (x1, y1 + line_length), color, line_thickness)
    # Top Right
    cv2.line(img, (x2, y1), (x2 - line_length, y1), color, line_thickness)
    cv2.line(img, (x2, y1), (x2, y1 + line_length), color, line_thickness)
    # Bottom Left
    cv2.line(img, (x1, y2), (x1 + line_length, y2), color, line_thickness)
    cv2.line(img, (x1, y2), (x1, y2 - line_length), color, line_thickness)
    # Bottom Right
    cv2.line(img, (x2, y2), (x2 - line_length, y2), color, line_thickness)
    cv2.line(img, (x2, y2), (x2, y2 - line_length), color, line_thickness)

def draw_hud(frame, frame_count, fps, object_counts):
    overlay = frame.copy()
    h, w, _ = frame.shape
    
    # Side Panel
    panel_width = 250
    cv2.rectangle(overlay, (0, 0), (panel_width, h), (10, 10, 10), -1)
    
    # Header
    cv2.rectangle(overlay, (0, 0), (w, 60), (0, 0, 0), -1)
    cv2.putText(overlay, "AI SURVEILLANCE SYSTEM", (panel_width + 20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    cv2.putText(overlay, f"FPS: {fps}", (w - 150, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # Stats in Panel
    y_offset = 100
    cv2.putText(overlay, "DETECTION LOG", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    
    for cls, count in object_counts.items():
        color = (0, 255, 0) if count < 5 else (0, 0, 255)
        cv2.putText(overlay, f"{cls.upper()}: {count}", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        # Draw a mini bar graph
        bar_width = min(count * 10, 150)
        cv2.rectangle(overlay, (20, y_offset + 10), (20 + bar_width, y_offset + 20), color, -1)
        y_offset += 50

    # System Status
    cv2.putText(overlay, "SYSTEM STATUS", (20, h - 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    cv2.putText(overlay, "ACTIVE", (20, h - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(overlay, f"Frame: {frame_count}", (20, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    # Blend overlay
    alpha = 0.7
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

def process_video(video_path, alert_classes=[]):
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_video = int(cap.get(cv2.CAP_PROP_FPS))
    
    out = cv2.VideoWriter("output.mp4", cv2.VideoWriter_fourcc(*'mp4v'), fps_video, (width, height))

    # Define Restricted Zone (Polygon) - Example: A region in the center/bottom
    zone_pts = np.array([
        [width // 4, height], 
        [width // 4 + 100, height // 2], 
        [width * 3 // 4 - 100, height // 2], 
        [width * 3 // 4, height]
    ], np.int32)
    zone_pts = zone_pts.reshape((-1, 1, 2))

    alert_sounds = {"person": 1000, "bicycle": 1200, "motorcycle": 1200}
    frame_count = 0

    while True:
        start_time = time.time()
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        # 1. Run YOLO Tracking
        results = model.track(frame, persist=True, verbose=False)[0]
        
        # 2. Draw Zone
        overlay = frame.copy()
        cv2.fillPoly(overlay, [zone_pts], (0, 0, 255))
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        cv2.polylines(frame, [zone_pts], True, (0, 0, 255), 2)
        cv2.putText(frame, "RESTRICTED ZONE", (width // 2 - 100, height - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        current_counts = {}

        if results.boxes.id is not None:
            boxes = results.boxes.xyxy.cpu().numpy().astype(int)
            track_ids = results.boxes.id.cpu().numpy().astype(int)
            clss = results.boxes.cls.cpu().numpy().astype(int)
            confs = results.boxes.conf.cpu().numpy()

            for box, track_id, cls, conf in zip(boxes, track_ids, clss, confs):
                x1, y1, x2, y2 = box
                label = model.names[cls]
                color = tuple(int(c) for c in colors[cls])
                center = (int((x1 + x2) // 2), int((y1 + y2) // 2))
                curr_time = time.time()

                current_counts[label] = current_counts.get(label, 0) + 1

                # Initialize or update tracker
                if track_id not in trajectories:
                    trajectories[track_id] = {'positions': [], 'speed': 0}
                
                # Add position
                trajectories[track_id]['positions'].append((center, curr_time))
                
                # Keep only last 10 positions to save memory
                if len(trajectories[track_id]['positions']) > 10:
                    trajectories[track_id]['positions'].pop(0)

                # --- SPEED ESTIMATION ---
                speed = trajectories[track_id]['speed']
                if len(trajectories[track_id]['positions']) >= 2:
                    (p1, t1) = trajectories[track_id]['positions'][-2]
                    (p2, t2) = trajectories[track_id]['positions'][-1]
                    
                    dist_pixels = math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
                    dist_meters = dist_pixels / PIXELS_PER_METER
                    time_diff = t2 - t1
                    
                    if time_diff > 0:
                        speed_mps = dist_meters / time_diff
                        speed_kmh = speed_mps * 3.6
                        # Smooth speed
                        speed = 0.8 * speed + 0.2 * speed_kmh
                        trajectories[track_id]['speed'] = speed

                # --- ZONE DETECTION ---
                in_zone = cv2.pointPolygonTest(zone_pts, center, False) >= 0
                
                # --- DRAWING ---
                # Draw "Target Lock" corners
                draw_corner_rect(frame, (x1, y1, x2-x1, y2-y1), color=color)
                
                # Label & Speed
                label_text = f"{label} {int(speed)} km/h"
                cv2.putText(frame, label_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                # Zone Alert
                if in_zone:
                    cv2.putText(frame, "INTRUSION!", (x1, y2 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.line(frame, center, (width//2, height), (0, 0, 255), 2) # Line to base
                    if label in alert_classes:
                         play_alert(alert_sounds.get(label, 1000))

                # Log
                csv_writer.writerow([frame_count, track_id, label, round(float(conf), 2), round(speed, 2), in_zone])

        # 3. Draw HUD
        fps_calc = int(1.0 / (time.time() - start_time))
        draw_hud(frame, frame_count, fps_calc, current_counts)

        out.write(frame)
        cv2.imshow("Smart Monitoring", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    csv_file.close()
    print("Processing completed!")

if __name__ == "__main__":
    process_video("k.mp4", alert_classes=["person", "bicycle", "motorcycle"])
