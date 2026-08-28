import cv2
import numpy as np
import os

def save_image(img, name, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    cv2.imwrite(os.path.join(output_dir, f"{name}.png"), img)

def calculate_circularity(contour):
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    if perimeter == 0:
        return 0
    return 4 * np.pi * area / (perimeter ** 2)

def calculate_symmetry_score(roi, center, radius, sub_sampling=8):
    mask = np.zeros_like(roi, dtype=np.uint8)
    cv2.circle(mask, center, radius, 255, -1)
    circle_pixels = roi[mask == 255]
    if len(circle_pixels) == 0:
        return 0.0
    overall_variance = np.var(circle_pixels)
    if overall_variance == 0:
        return 0.0
    
    ring_variances = []
    for r in range(radius // 2, radius, sub_sampling):
        ring_mask = np.zeros_like(roi, dtype=np.uint8)
        cv2.circle(ring_mask, center, r, 255, 1)
        ring_pixels = roi[ring_mask == 255]
        if len(ring_pixels) > 0:
            ring_variances.append(np.var(ring_pixels))
    
    if not ring_variances:
        return 0.0
    avg_ring_variance = np.mean(ring_variances)
    return overall_variance / avg_ring_variance if avg_ring_variance > 0 else 0.0

def detect_fiducials_black_mask(img, output_dir=None):
    """Detection method for green PCBs using black masking"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Black mask parameters
    lower_black = np.array([0, 0, 0])
    upper_black = np.array([190, 120, 85])
    black_mask = cv2.inRange(hsv, lower_black, upper_black)
    
    # Morphological operations
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    dilated = cv2.dilate(black_mask, kernel, iterations=2)
    
    if output_dir:
        save_image(gray, "01_gray", output_dir)
        save_image(black_mask, "02_black_mask", output_dir)
        save_image(dilated, "03_dilated", output_dir)
    
    # Contour detection
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detected = []
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 300 or area > 9000:
            continue
            
        circularity = calculate_circularity(cnt)
        (x, y), r = cv2.minEnclosingCircle(cnt)
        x, y, r = int(x), int(y), int(r)
        
        if r < 27 or r > 45:
            continue
            
        roi_size = int(r * 1.4)
        x1 = max(0, x - roi_size)
        y1 = max(0, y - roi_size)
        x2 = min(gray.shape[1], x + roi_size)
        y2 = min(gray.shape[0], y + roi_size)
        local_roi = gray[y1:y2, x1:x2]
        center = (x - x1, y - y1)
        
        if local_roi.size == 0:
            continue
            
        symmetry = calculate_symmetry_score(local_roi, center, r)
        
        if circularity > 0.7 and symmetry > 0.7:
            confidence = (circularity * 0.4) + (symmetry * 0.6)
            detected.append((x, y, r, circularity, symmetry, confidence, 'black_mask'))
    
    return detected



def detect_fiducials_adaptive_thresh(img, output_dir=None, inverse=True):
    """Improved detection for hollow or ring fiducials using adaptive thresholding and morphological closing."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Prepare adaptive threshold
    method_name = 'adaptive_thresh_inv' if inverse else 'adaptive_thresh'
    thresh_type = cv2.THRESH_BINARY_INV if inverse else cv2.THRESH_BINARY
    
    # Adaptive threshold
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
        thresh_type, 9, 9)
    if output_dir:
        save_image(thresh, f"04_{method_name}", output_dir)

    # Morphological closing to consolidate hollow or broken rings
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9,9))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    if output_dir:
        save_image(closed, f"04b_{method_name}_closed", output_dir)

    # Contour detection on closed image
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detected = []

    MIN_RADIUS = 34
    MAX_RADIUS = 55

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 300 or area > 9000:
            continue
        circularity = calculate_circularity(cnt)
        if circularity < 0.7:
            continue
        (x, y), r = cv2.minEnclosingCircle(cnt)
        x, y, r = int(x), int(y), int(r)
        if r < MIN_RADIUS or r > MAX_RADIUS:
            continue
        
        # Improved contrast check: compare inside to an outer ring
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.drawContours(mask, [cnt], -1, 255, -1)
        dilated = cv2.dilate(mask, np.ones((11, 11), np.uint8), iterations=2)
        outer_ring = cv2.subtract(dilated, mask)
        inside_val = cv2.mean(gray, mask=mask)[0]
        outer_val = cv2.mean(gray, mask=outer_ring)[0]
        contrast = abs(inside_val - outer_val)
        
        if contrast > 10:  # Lowered for more hollow rings
            confidence = (circularity * 0.4) + (contrast/100 * 0.6)
            detected.append((x, y, r, circularity, contrast, confidence, method_name))

    return detected


def detect_fiducials_adaptive_thresh_2(img, output_dir=None, inverse=True):
    """Improved detection for hollow or ring fiducials using adaptive thresholding and morphological closing."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Prepare adaptive threshold
    method_name = 'adaptive_thresh_inv_closed' if inverse else 'adaptive_thresh'
    thresh_type = cv2.THRESH_BINARY_INV if inverse else cv2.THRESH_BINARY
    
    # Adaptive threshold
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
        thresh_type, 9, 9)
    if output_dir:
        save_image(thresh, f"04_{method_name}", output_dir)

    # Morphological closing to consolidate hollow or broken rings
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9,9))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=3)
    if output_dir:
        save_image(closed, f"04b_{method_name}_closed", output_dir)

    # Contour detection on closed image
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detected = []

    MIN_RADIUS = 21
    MAX_RADIUS = 60

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 300 or area > 9000:
            continue
        circularity = calculate_circularity(cnt)
        if circularity < 0.7:
            continue
        (x, y), r = cv2.minEnclosingCircle(cnt)
        x, y, r = int(x), int(y), int(r)
        if r < MIN_RADIUS or r > MAX_RADIUS:
            continue
        
        # Improved contrast check: compare inside to an outer ring
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.drawContours(mask, [cnt], -1, 255, -1)
        dilated = cv2.dilate(mask, np.ones((11, 11), np.uint8), iterations=2)
        outer_ring = cv2.subtract(dilated, mask)
        inside_val = cv2.mean(gray, mask=mask)[0]
        outer_val = cv2.mean(gray, mask=outer_ring)[0]
        contrast = abs(inside_val - outer_val)
        
        if contrast > 10:  # Lowered for more hollow rings
            confidence = (circularity * 0.4) + (contrast/100 * 0.6)
            detected.append((x, y, r, circularity, contrast, confidence, method_name))

    return detected

def detect_fiducials_unified(img_path, output_dir=None):
    """Unified fiducial detection with three parallel methods"""
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"Cannot read image at {img_path}")
    
    # Run all three detection methods in parallel
    black_mask_results = detect_fiducials_black_mask(img, output_dir)
    adaptive_inv_results = detect_fiducials_adaptive_thresh(img, output_dir, inverse=True)
    adaptive_results = detect_fiducials_adaptive_thresh(img, output_dir, inverse=False)
    adaptive_inv_results_closed=detect_fiducials_adaptive_thresh_2(img, output_dir, inverse=True)
    # Combine all results
    all_results = black_mask_results + adaptive_inv_results + adaptive_results + adaptive_inv_results_closed
    
    if not all_results:
        print("No fiducials detected with any method")
        return img
    
    # Select the result with highest circularity
    best_result = max(all_results, key=lambda x: x[3])  # Index 3 is circularity
    
    # Prepare output
    output = img.copy()
    x, y, r, circ, metric, conf, method = best_result
    
    # Draw the selected fiducial
    cv2.circle(output, (x, y), r, (0, 255, 0), 2)
    cv2.circle(output, (x, y), 2, (0, 0, 255), 3)
    
    # Display method and metrics
    method_text = f"Method: {method}"
    if method == 'black_mask':
        metric_name = 'Symmetry'
        metric_value = f"{metric:.2f}"
    else:
        metric_name = 'Contrast'
        metric_value = f"{metric:.0f}"
    
    info_text = f"r={r} c={circ:.2f} {metric_name}={metric_value} conf={conf:.2f}"
    
    cv2.putText(output, method_text, (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(output, info_text, (x - r, y - r - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    
    print(f"Selected {method} method with circularity {circ:.2f}")
    
    if output_dir:
        save_image(output, "05_final_result", output_dir)
    
    return output

# Example usage:
output_dir = "C:/Users/YASH/Documents/PCB_intern_project/week1/debug_selected"
result = detect_fiducials_unified(
    r"C:\Users\YASH\Pictures\Screenshots\Screenshot 2025-08-03 141040.png",
    output_dir
)

cv2.imshow("Final Detection", result)
cv2.waitKey(0)
cv2.destroyAllWindows()