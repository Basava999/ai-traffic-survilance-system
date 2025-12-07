import cv2
import numpy as np

# Simulate the data types from the main script
width = 1920
height = 1080

zone_pts = np.array([
    [width // 4, height], 
    [width // 4 + 100, height // 2], 
    [width * 3 // 4 - 100, height // 2], 
    [width * 3 // 4, height]
], np.int32)
zone_pts = zone_pts.reshape((-1, 1, 2))

# Simulate boxes as numpy int array
boxes = np.array([[100, 100, 200, 200]], dtype=int)
x1, y1, x2, y2 = boxes[0]

# Calculate center
center = ((x1 + x2) // 2, (y1 + y2) // 2)

print(f"Center: {center}")
print(f"Type of center elements: {type(center[0])}")

try:
    in_zone = cv2.pointPolygonTest(zone_pts, center, False)
    print("Success!")
except Exception as e:
    print(f"Failed: {e}")

# Try fixing it
center_fixed = (int(center[0]), int(center[1]))
print(f"Fixed Center: {center_fixed}")
print(f"Type of fixed center elements: {type(center_fixed[0])}")

try:
    in_zone = cv2.pointPolygonTest(zone_pts, center_fixed, False)
    print("Fixed Success!")
except Exception as e:
    print(f"Fixed Failed: {e}")
