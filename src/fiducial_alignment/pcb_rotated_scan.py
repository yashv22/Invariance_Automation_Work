import cv2
import numpy as np
cv2.setUseOptimized(True)  # Enable optimized code
cv2.setNumThreads(4)       # Set number of threads OpenCV can use
import os
import pandas as pd
import time
import json
from time import sleep
import serial
import serial.tools.list_ports
import math
import random
from datetime import datetime
import arena_api
from arena_api.system import system
from arena_api.buffer import BufferFactory

# ===== CONFIGURATION =====
# Add Arena SDK specific settings
ARENA_CAMERA_SERIAL = "223200988"  # Find this in Arena View
#ARENA_EXPOSURE_TIME = 30000  # microseconds
ARENA_EXPOSURE_TIME='auto'
ARENA_GAIN = 7  # dBpyth
# ===== CONFIGURATION =====
# Mechanical limits
X_LIMIT = 350
Y_LIMIT = 350

# Camera settings
CAMERA_INDEX = 2
PORT = "COM6"
BAUDRATE = 115200
CAMERA_RESOLUTION = (640, 480)
PIXELS_PER_MM_X = 25.6  # From calibration as 640/25
PIXELS_PER_MM_Y = 24   # 480/20
FOV_WIDTH_MM = 25     # Camera field of view width (mm)
FOV_HEIGHT_MM = 20    # Camera field of view height (mm)

# Scanning parameters
OVERLAP_PERCENT = 0.25  # 25% overlap between images
SETTLING_TIME = 2       # Seconds to wait after movement
SCAN_SPEED = 3000        # Movement speed (mm/min)

# Fiducial alignment
MIN_MOVEMENT_MM = 0.0775
CORRECTION_FACTOR = 0.1 # currently not using it, directly reaching to detected location of fiducial
MAX_ITERATIONS = 3
MIN_SYMMETRY_SCORE = 1.1 #for fiducial_ circle detection
y_change_factor=1.8 # change this if pcb is highly rotated , like around 3-4 deg. increase it to capture components more correctly, to ensure no component gets cutoff from image
# Output store
OUTPUT_DIR = r"C:/Users/YASH/Documents/PCB_intern_project/week1/scan_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===== CLASSES =====

def list_serial_ports():
    ports = serial.tools.list_ports.comports()
    if not ports:
        print("No serial ports found!")
        return []
    print("\nAvailable COM ports:")
    for i, port in enumerate(ports, 1):
        print(f"{i}. {port.device} - {port.description}")
    return [port.device for port in ports]
 #using this class to get rotation 
class PCBTransformCalculator: 
    def __init__(self):
        self.fiducials = []
        self.rotation_deg = 0.0
        self.scale = 1.0
        self.offset_x = 0.0  # Machine X of F1
        self.offset_y = 0.0  # Machine Y of F1
        self.is_calibrated = False

    def add_fiducial_measurement(self, ref: str, board_x: float, board_y: float, machine_x: float, machine_y: float):
        """Add fiducial measurement where:
           - board_x/y: PCB coordinates (Y+ up)
           - machine_x/y: Machine coordinates (Y+ down)
        """
        self.fiducials.append({
            'ref': ref,
            'board_x': board_x,
            'board_y': board_y,
            'machine_x': machine_x,
            'machine_y': machine_y
        })

    def calculate_transformation(self):
        if len(self.fiducials) < 2:
            raise ValueError("Need at least 2 fiducials for calibration")

        # Find F1 (our origin point)
        f1 = next((f for f in self.fiducials if f['ref'].upper() == 'F1'), None)
        if not f1:
            raise ValueError("F1 fiducial not found")

        # Prepare data points relative to F1
        board_pts = []
        machine_pts = []
        
        for fid in self.fiducials:
            # Board coordinates relative to F1 (Y+ up)
            board_dx = fid['board_x'] - f1['board_x']
            board_dy = fid['board_y'] - f1['board_y']
            
            # Machine coordinates relative to F1 (Y+ down)
            machine_dx = fid['machine_x'] - f1['machine_x']
            machine_dy = fid['machine_y'] - f1['machine_y']
            
            board_pts.append([board_dx, -board_dy])  # Flip PCB Y to match machine orientation
            machine_pts.append([machine_dx, machine_dy])

        # Convert to numpy arrays
        board_pts = np.array(board_pts)
        machine_pts = np.array(machine_pts)

        # Calculate transformation using SVD(single value decomposition method)
        H = board_pts.T @ machine_pts
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T

        # Handle reflection case
        if np.linalg.det(R) < 0:
            Vt[-1,:] *= -1
            R = Vt.T @ U.T

        # Extract rotation angle (in degrees)
        self.rotation_deg = math.degrees(math.atan2(R[1,0], R[0,0]))

        # Calculate scale (assuming uniform scaling)
        self.scale = np.linalg.norm(machine_pts) / np.linalg.norm(board_pts)

        # Store F1 position as offset
        self.offset_x = f1['machine_x']
        self.offset_y = f1['machine_y']
        self.is_calibrated = True
        return True

    def transform_coordinates(self, x: float, y: float): # currently not using it , but it's used to get components coor in the rotated frame, but as i am rotating whole grid, so that's not needed
        """Transform PCB coordinates (Y+ up) to machine coordinates (Y+ down)"""
        if not self.is_calibrated:
            raise RuntimeError("Transformation not calibrated")

        # Convert to radians and get trig values
        theta = math.radians(self.rotation_deg)
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)

        # Apply rotation and scaling (note: y is inverted for PCB coordinates)
        x_rot = (x * cos_t - (-y) * sin_t) * self.scale
        y_rot = (x * sin_t + (-y) * cos_t) * self.scale

        # Apply translation (F1 position)
        x_machine = x_rot + self.offset_x
        y_machine = y_rot + self.offset_y  # No need to invert - already in machine coords

        return x_machine, y_machine

    def get_transformation_info(self):
        return {
            'rotation_deg': self.rotation_deg,
            'offset_x': self.offset_x,
            'offset_y': self.offset_y,
            'scale': self.scale,
            'num_fiducials': len(self.fiducials),
            'is_calibrated': self.is_calibrated
        }
class ArenaCamera: # class to work with arena camera with required features from Arena view, you can add more like white black balance, etc.. 
    def __init__(self, serial=ARENA_CAMERA_SERIAL):
        self.device = None
        self.nodemap = None
        self.stream_nodemap = None
        self.serial = serial
        

    def initialize(self):
        """Initialize camera using the more robust approach from the working example"""
        print("Searching for Arena cameras...")
        
        try:
            # Get device information first
            device_infos = system.device_infos
            if not device_infos:
                raise RuntimeError("No cameras found")
            
            print("Available cameras:")
            for i, info in enumerate(device_infos):
                print(f"{i}. {info['model']} (SN: {info['serial']})")
            
            # Find our specific camera by serial
            target_device_info = None
            for info in device_infos:
                if str(info['serial']) == self.serial:
                    target_device_info = info
                    break
            
            if not target_device_info:
                print(f"Warning: Camera with serial {self.serial} not found, using first available camera")
                target_device_info = device_infos[0]
            
            # Create device
            self.device = system.create_device(device_infos=[target_device_info])[0]
            self.nodemap = self.device.nodemap
            self.stream_nodemap = self.device.tl_stream_nodemap
            
            # Configure stream settings (critical for stable operation)
            self.stream_nodemap['StreamBufferHandlingMode'].value = 'NewestOnly'
            self.stream_nodemap['StreamPacketResendEnable'].value = True
            self.stream_nodemap['StreamAutoNegotiatePacketSize'].value = True
            self.stream_nodemap['StreamAutoNegotiatePacketSize'].value = True
            
            # Stop any existing stream
            try:
                self.device.stop_stream()
                time.sleep(0.5)
            except:
                pass
            
            # Set pixel format based on camera type
            isp_bayer_pattern = self.nodemap['IspBayerPattern'].value
            is_color_camera = isp_bayer_pattern != 'NONE'
            
            pixel_format_node = self.nodemap['PixelFormat']
            current_format = pixel_format_node.value
            print(f"Current PixelFormat: {current_format}")
            
            target_format = "BayerRG8" if is_color_camera else "Mono8"
            
            if current_format != target_format:
                if pixel_format_node.is_writable:
                    try:
                        pixel_format_node.value = target_format
                        print(f"PixelFormat changed to {target_format}")
                    except Exception as e:
                        print(f"Warning: Could not set PixelFormat: {e}")
                else:
                    print("PixelFormat node is not writable")
            else:
                print("PixelFormat already set correctly")
            
            # Configure basic settings
            self.nodemap['AcquisitionMode'].value = 'Continuous'
            if ARENA_EXPOSURE_TIME == 'auto':
                self.nodemap['ExposureAuto'].value = 'Continuous'
                print("Exposure set to auto mode")
            else:
                self.nodemap['ExposureAuto'].value = 'Off'
                self.nodemap['ExposureTime'].value = float(ARENA_EXPOSURE_TIME)
            #self.nodemap['ExposureTime'].value = float(ARENA_EXPOSURE_TIME)
            self.nodemap['Gain'].value = float(ARENA_GAIN)
            
            print(f"Successfully initialized camera: {self.nodemap['DeviceModelName'].value}")
            return True
            
        except Exception as e:
            print(f"Camera initialization failed: {str(e)}")
            self.close()
            return False

    def get_image(self):
        """Capture and return an image with proper error handling"""
        if not self.device:
            raise RuntimeError("Camera not initialized")
            
        try:
            # Start stream
            self.device.start_stream()
            
            # Get buffer with timeout
            buffer = self.device.get_buffer(timeout=2000)
            
            # Convert buffer to numpy array directly
            img_array = np.asarray(buffer.data, dtype=np.uint8)
            
            # Handle different pixel formats
            pixel_format = self.nodemap['PixelFormat'].value
            height, width = buffer.height, buffer.width
            
            if pixel_format in ['BGR8', 'RGB8']:
                img_array = img_array.reshape((height, width, 3))
                if pixel_format == 'RGB8':
                    img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            elif pixel_format == 'BayerRG8':
                img_array = img_array.reshape((height, width))
                img_array = cv2.cvtColor(img_array, cv2.COLOR_BayerBG2BGR_VNG)
            else:  # Mono8
                img_array = img_array.reshape((height, width))
                img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2BGR)
            
            # Requeue buffer
            self.device.requeue_buffer(buffer)
            self.device.stop_stream()
            
            # Resize to consistent size like the working version
            img_array = cv2.resize(img_array, (640, 480))  # Add this line
            
            return img_array
            
        except Exception as e:
            print(f"Error capturing image: {str(e)}")
            try:
                self.device.stop_stream()
            except:
                pass
            return None

    def close(self):
        """Cleanup camera resources"""
        if self.device:
            try:
                # Stop acquisition if running
                try:
                    if self.nodemap['AcquisitionStatus'].value == 'Active':
                        self.device.stop_stream()
                except:
                    pass
                
                # Destroy device
                system.destroy_device(self.device)
                print("Camera released successfully")
            except Exception as e:
                print(f"Error releasing camera: {str(e)}")
            finally:
                self.device = None
#now this fid_det class comprise of four method like black_mask, adaptive_threshing,adaptive_threshing_inv, adaptive_threshing_closed, which
# works parallely and gives a score (basically which gives higher circularity)and based on that i'm picking one method with highest_circularity.., 
# and on live camera feed also method used will be marked. 
class FiducialDetector: 
    def __init__(self):
        # Parameters for black mask method
        self.black_mask_params = {
            'lower_black': np.array([0, 0, 0]),
            'upper_black': np.array([190, 120, 85]),
            'min_radius': 25,
            'max_radius': 46,
            'min_area': 1000,
            'max_area': 8000,
            'min_circularity': 0.7,
            'min_symmetry': 0.5
        }
        
        # Parameters for adaptive threshold methods
        self.adaptive_params = {
            'min_radius': 20,
            'max_radius': 45,
            'min_area': 300,
            'max_area': 9000,
            'min_circularity': 0.6,
            'min_contrast': 10
        }
        
        # Common parameters
        self.sub_sampling = 8
        self.outer_margin = 0.4
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self.avg_buffer = []
        self.buffer_size = 5

    def calculate_circularity(self, contour):
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            return 0
        return 4 * np.pi * area / (perimeter ** 2)

    def calculate_symmetry_score(self, roi, center, radius):
        mask = np.zeros_like(roi, dtype=np.uint8)
        cv2.circle(mask, center, radius, 255, -1)
        circle_pixels = roi[mask == 255]
        if len(circle_pixels) == 0:
            return 0.0
        overall_variance = np.var(circle_pixels)
        if overall_variance == 0:
            return 0.0
        
        ring_variances = []
        for r in range(radius // 2, radius, self.sub_sampling):
            ring_mask = np.zeros_like(roi, dtype=np.uint8)
            cv2.circle(ring_mask, center, r, 255, 1)
            ring_pixels = roi[ring_mask == 255]
            if len(ring_pixels) > 0:
                ring_variances.append(np.var(ring_pixels))
        
        if not ring_variances:
            return 0.0
        avg_ring_variance = np.mean(ring_variances)
        return overall_variance / avg_ring_variance if avg_ring_variance > 0 else 0.0

    def detect_black_mask(self, frame):
        """Black mask method for green PCBs"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        black_mask = cv2.inRange(hsv, self.black_mask_params['lower_black'], 
                                self.black_mask_params['upper_black'])
        dilated = cv2.dilate(black_mask, self.kernel, iterations=5)
        
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detected = []
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.black_mask_params['min_area'] or area > self.black_mask_params['max_area']:
                continue
                
            circularity = self.calculate_circularity(cnt)
            (x, y), r = cv2.minEnclosingCircle(cnt)
            x, y, r = int(x), int(y), int(r)
            
            if r < self.black_mask_params['min_radius'] or r > self.black_mask_params['max_radius']:
                continue
                
            roi_size = int(r * (1 + self.outer_margin))
            x1 = max(0, x - roi_size)
            y1 = max(0, y - roi_size)
            x2 = min(gray.shape[1], x + roi_size)
            y2 = min(gray.shape[0], y + roi_size)
            local_roi = gray[y1:y2, x1:x2]
            center = (x - x1, y - y1)
            
            if local_roi.size == 0:
                continue
                
            symmetry = self.calculate_symmetry_score(local_roi, center, r)
            
            if (circularity > self.black_mask_params['min_circularity'] and 
                symmetry > self.black_mask_params['min_symmetry']):
                confidence = (circularity * 0.4) + (symmetry * 0.6)
                detected.append((x, y, r, circularity, symmetry, confidence, 'black_mask'))
        
        return detected

    def detect_adaptive_thresh(self, frame, inverse=True):
        """Adaptive threshold method with optional inverse"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        method_name = 'adaptive_thresh_inv' if inverse else 'adaptive_thresh'
        thresh_type = cv2.THRESH_BINARY_INV if inverse else cv2.THRESH_BINARY
        
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
            thresh_type, 9, 9)
            
        # Morphological closing for hollow rings
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detected = []
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.adaptive_params['min_area'] or area > self.adaptive_params['max_area']:
                continue
                
            circularity = self.calculate_circularity(cnt)
            if circularity < self.adaptive_params['min_circularity']:
                continue
                
            (x, y), r = cv2.minEnclosingCircle(cnt)
            x, y, r = int(x), int(y), int(r)
            
            if r < self.adaptive_params['min_radius'] or r > self.adaptive_params['max_radius']:
                continue
                
            # Contrast check
            mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.drawContours(mask, [cnt], -1, 255, -1)
            dilated = cv2.dilate(mask, np.ones((11, 11), np.uint8), iterations=2)
            outer_ring = cv2.subtract(dilated, mask)
            
            inside_val = cv2.mean(gray, mask=mask)[0]
            outer_val = cv2.mean(gray, mask=outer_ring)[0]
            contrast = abs(inside_val - outer_val)
            
            if contrast > self.adaptive_params['min_contrast']:
                confidence = (circularity * 0.4) + (contrast/100 * 0.6)
                detected.append((x, y, r, circularity, contrast, confidence, method_name))
        
        return detected
    def detect_adaptive_thresh_closed(self, frame, inverse=True):
        """Second adaptive threshold method with morphological closing"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        method_name = 'adaptive_thresh_inv_closed' if inverse else 'adaptive_thresh_closed'
        thresh_type = cv2.THRESH_BINARY_INV if inverse else cv2.THRESH_BINARY
        
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
            thresh_type, 9, 9)
            
        # Morphological closing to consolidate hollow or broken rings
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # Contour detection on closed image
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detected = []
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.adaptive_params['min_area'] or area > self.adaptive_params['max_area']:
                continue
                
            circularity = self.calculate_circularity(cnt)
            if circularity < self.adaptive_params['min_circularity']:
                continue
                
            (x, y), r = cv2.minEnclosingCircle(cnt)
            x, y, r = int(x), int(y), int(r)
            
            if r < self.adaptive_params['min_radius'] or r > self.adaptive_params['max_radius']:
                continue
                
            # Contrast check
            mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.drawContours(mask, [cnt], -1, 255, -1)
            dilated = cv2.dilate(mask, np.ones((11, 11), np.uint8), iterations=2)
            outer_ring = cv2.subtract(dilated, mask)
            
            inside_val = cv2.mean(gray, mask=mask)[0]
            outer_val = cv2.mean(gray, mask=outer_ring)[0]
            contrast = abs(inside_val - outer_val)
            
            if contrast > self.adaptive_params['min_contrast']:
                confidence = (circularity * 0.4) + (contrast/100 * 0.6)
                detected.append((x, y, r, circularity, contrast, confidence, method_name))
        
        return detected

    def detect(self, frame):
        """Run all four detection methods and return best result"""
        # Run all detection methods
        black_mask_results = self.detect_black_mask(frame)
        adaptive_inv_results = self.detect_adaptive_thresh(frame, inverse=True)
        adaptive_results = self.detect_adaptive_thresh(frame, inverse=False)
        adaptive_inv_results_closed = self.detect_adaptive_thresh_closed(frame, inverse=True)
        
        # Combine all results
        all_results = (black_mask_results + adaptive_inv_results + 
                       adaptive_results + adaptive_inv_results_closed)
        
        if not all_results:
            return None
            
        # Select best candidate by circularity
        best_result = max(all_results, key=lambda x: x[3])  # Index 3 is circularity
        
        # Update averaging buffer
        x, y, r, _, _, _, _ = best_result
        self.avg_buffer.append((x, y, r))
        if len(self.avg_buffer) > self.buffer_size:
            self.avg_buffer.pop(0)
            
        if len(self.avg_buffer) < 3:
            return None
            
        # Return averaged position
        x_avg = int(np.mean([c[0] for c in self.avg_buffer]))
        y_avg = int(np.mean([c[1] for c in self.avg_buffer]))
        r_avg = int(np.mean([c[2] for c in self.avg_buffer]))
        
        return (x_avg, y_avg, r_avg, best_result[3], best_result[6])  # Return metric score for diagnostics

 #to move the machine y_increases downward in machine, basically machine goes to homing first, and then to F_abs_x,F_abs_y which i am manually setting
 # and afterwards it uses fid_det function to get exact fiducial location and moves there and sets it as permanent zero
 #  ,then using .pos file similarity moves to other fiducials and goes to there exact location and after that moves to top_right corner of pcb
 #board and starts scanning in zig_zag manner like right to left for even rows and left to right in odd ones,
 #and this all considering now much my pcb is rotated, grids will move in that sense only.

class GantryController:

    def __init__(self, port=PORT, baudrate=BAUDRATE, retries=5, timeout=5):
        self.ser = None
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.retries = retries
        self.connect()

    def connect(self):
        """Establish serial connection with more robust error handling"""
        available_ports = list_serial_ports()
        if not available_ports:
            raise RuntimeError("No serial ports available")

        print(f"\nAttempting to connect to {self.port}...")

        for attempt in range(self.retries):
            try:
                # Close existing connection if any
                if self.ser and self.ser.is_open:
                    self.ser.close()
                
                # Create new connection
                self.ser = serial.Serial(
                    port=self.port,
                    baudrate=self.baudrate,
                    timeout=self.timeout,
                    write_timeout=self.timeout
                )
                
                # Wait for connection to stabilize
                sleep(2)
                
                # Clear buffers
                self.ser.reset_input_buffer()
                self.ser.reset_output_buffer()
           
                
                print(f"✅ Successfully connected to {self.port} at {self.baudrate} baud")
                return True
                
            except PermissionError as pe:
                print(f"⚠️  Access denied to {self.port} (attempt {attempt + 1}/{self.retries})")
                print("Please ensure no other programs are using this port")
                if attempt < self.retries - 1:
                    sleep(2)
                    continue
                raise RuntimeError(f"Failed to connect to {self.port} - Permission denied after {self.retries} attempts")
                
            except (serial.SerialException, serial.SerialTimeoutException) as e:
                print(f"⚠️  Connection attempt {attempt + 1}/{self.retries} failed: {str(e)}")
                if attempt < self.retries - 1:
                    sleep(2)
                    continue
                raise RuntimeError(f"Failed to connect to {self.port} after {self.retries} attempts")

    def send_gcode(self, command):
        self.ser.write(f"{command}\n".encode())
        return self.wait_for_response()

    def wait_for_response(self):
        while True:
            line = self.ser.readline().decode().strip()
            if line == "ok":
                return True
            elif "error" in line.lower():
                raise ValueError(f"G-code error: {line}")
            elif line:
                print(f"> {line}")

    def home(self):
        self.send_gcode("G28 X Y")
        print("Homed X/Y axes.")

    def move_to(self, x, y, speed=2000):
        if not (-X_LIMIT <= x <= X_LIMIT and -Y_LIMIT <= y <= Y_LIMIT):
            raise ValueError(f"Coordinates ({x}, {y}) exceed limits.")
        self.send_gcode(f"G0 X{x:.2f} Y{y:.2f} F{speed}")

    def set_zero(self):
        self.send_gcode("G92 X0 Y0")
        print("Soft zero set.")

    def disable_motors(self):
        self.send_gcode("M84")
        print("Motors disabled.")

    def get_current_position(self):
        """Get current machine coordinates (needs implementation based on your controller)"""
        self.ser.write("M114\n".encode())  # Common command to get position
        response = ""
        while True:
            line = self.ser.readline().decode().strip()
            if "X:" in line and "Y:" in line:  # Example response: "X:123.45 Y:67.89"
                parts = line.split()
                x = float(parts[0].split(':')[1])
                y = float(parts[1].split(':')[1])
                return x, y
            elif line == "ok":
                break
        return None  # Return None if position couldn't be determined
    
    def check_limits(self, x=None, y=None):
        """Check if movement would exceed limits"""
        if x is not None and (x < -X_LIMIT or x > X_LIMIT):
            return False
        if y is not None and (y < -Y_LIMIT or y > Y_LIMIT):
            return False
        return True
    
    def emergency_stop(self):
        """Immediately stop all motion"""
        try:
            self.send_gcode("M112")  # Emergency stop command
            print("🛑 EMERGENCY STOP ACTIVATED - MACHINE LIMIT REACHED!")
        except Exception as e:
            print(f"Emergency stop failed: {e}")
        finally:
            self.disable_motors()
    
    def safe_move_to(self, x, y, speed=2000):
        """Safe movement with limit checking"""
        if not self.check_limits(x, y):
            self.emergency_stop()
            raise ValueError(f"Movement would exceed limits (X:{x}, Y:{y})")
        
        # Check proximity to limits
        if abs(x) > X_LIMIT - 5 or abs(y) > Y_LIMIT - 5:
            self.emergency_stop()
            raise ValueError(f"Too close to machine limits (X:{x}, Y:{y})")
            
        return self.move_to(x, y, speed)
    def monitor_limits_during_movement(self, interval=0.1):
        """Background monitoring of position during moves"""
        while True:
            try:
                x, y = self.get_current_position()
                if not self.check_limits(x, y):
                    self.emergency_stop()
                    break
                time.sleep(interval)
            except Exception as e:
                print(f"Limit monitoring error: {e}")
                break

# ===== FUNCTIONS =====
# taking components relative to F1 while parsing .pos file
def parse_pos_file(file_path):
    import pandas as pd

    # Read lines and find the header
    with open(file_path, 'r') as f:
        lines = f.readlines()
    header_line = next(i for i, line in enumerate(lines) if line.strip().startswith('# Ref'))
    header = lines[header_line].strip('# ').split()
    df = pd.read_csv(file_path, sep=r'\s+', skiprows=header_line + 1, names=header)

    # Find F1 position
    f1_row = df[df['Ref'].str.upper() == 'F1']
    if f1_row.empty:
        raise ValueError("F1 not found in POS file")
    f1_x, f1_y = float(f1_row['PosX'].values[0]), float(f1_row['PosY'].values[0])

    # Relative coordinates
    df['PosX_rel'] = df['PosX'] -f1_x
    df['PosY_rel'] = df['PosY'] -f1_y

    # Fiducials: any component with 'FIDUCIAL' in the value field (case-insensitive)
    fiducials = df[df['Val'].str.upper().str.contains('FIDUCIAL', na=False)]
    if fiducials.empty:
        print("No fiducials found. Using all components.")
        fiducials = df

    # Return both arrays: fiducials and all components (relative to F1)
    return (
        fiducials[['Ref', 'PosX_rel', 'PosY_rel']].values,
        df[['Ref', 'PosX_rel', 'PosY_rel']].values
    )

 # generating .json file which will contain corners info of machine as well as pcb coor..
def generate_grid_metadata(grid_points, rows, cols, transform_calculator, pcb_width, pcb_height):
    """
    Generate metadata for each grid point including:
    - Machine coordinates (X,Y)
    - PCB coordinates (X,Y)
    - Grid position (row, col)
    - Corners in both coordinate systems
    """
    metadata = {}
    
    # Calculate FOV dimensions in machine coordinates
    fov_width_machine = FOV_WIDTH_MM
    fov_height_machine = FOV_HEIGHT_MM
    
    for i, (x_machine, y_machine, row, col) in enumerate(grid_points):
        # Calculate corners in machine coordinates
        half_width = fov_width_machine / 2
        half_height = fov_height_machine / 2
        
        corners_machine = {
            'top_left': (x_machine - half_width, y_machine - half_height),
            'top_right': (x_machine + half_width, y_machine - half_height),
            'bottom_left': (x_machine - half_width, y_machine + half_height),
            'bottom_right': (x_machine + half_width, y_machine + half_height),
            'center': (x_machine, y_machine)
        }
        
        # Calculate corners in PCB coordinates if transform is available
        corners_pcb = {}
        if transform_calculator.is_calibrated:
            try:
                # Inverse transform from machine to PCB coordinates
                # Note: This is simplified - you may need a proper inverse transform implementation
                theta = math.radians(-transform_calculator.rotation_deg)
                cos_t = math.cos(theta)
                sin_t = math.sin(theta)
                
                # Relative to F1 position
                x_rel = x_machine - transform_calculator.offset_x
                y_rel = y_machine - transform_calculator.offset_y
                
                # Apply inverse rotation and scaling
                x_pcb = (x_rel * cos_t - y_rel * sin_t) / transform_calculator.scale
                y_pcb = (x_rel * sin_t + y_rel * cos_t) / transform_calculator.scale
                
                # PCB coordinates have Y+ up
                y_pcb = -y_pcb
                
                # Now calculate corners in PCB space
                half_width_pcb = FOV_WIDTH_MM / 2 / transform_calculator.scale
                half_height_pcb = FOV_HEIGHT_MM / 2 / transform_calculator.scale
                
                corners_pcb = {
                    'top_left': (x_pcb - half_width_pcb, y_pcb + half_height_pcb),  # Y+ is up in PCB
                    'top_right': (x_pcb + half_width_pcb, y_pcb + half_height_pcb),
                    'bottom_left': (x_pcb - half_width_pcb, y_pcb - half_height_pcb),
                    'bottom_right': (x_pcb + half_width_pcb, y_pcb - half_height_pcb),
                    'center': (x_pcb, y_pcb)
                }
            except Exception as e:
                print(f"Could not calculate PCB coordinates for grid {row},{col}: {e}")
                corners_pcb = {}
        
        metadata[f"r{row}_c{col}"] = {
            'machine_coords': {
                'center': (x_machine, y_machine),
                'corners': corners_machine
            },
            'pcb_coords': corners_pcb if corners_pcb else None,
            'grid_position': {
                'row': row,
                'col': col,
                'index': i
            },
            'fov_size': {
                'width_mm': FOV_WIDTH_MM,
                'height_mm': FOV_HEIGHT_MM
            }
        }
    
    return metadata

 # correcting the offset using this , taking distance with the image center .
def detect_fiducial_offset(camera, detector, auto=True):
    """Optimized for smooth live feed with reduced lag"""
    # Initialize timing variables
    last_frame_time = time.time()
    display_frame = None
    
    while True:
        # Get frame
        frame = camera.get_image()
        if frame is None:
            print("Failed to get image from camera")
            return None

        # Only save debug images occasionally to reduce I/O
        if random.random() < 0.1:  # 10% chance to save
            save_image(frame, f"frame_{int(time.time())}")

        # Create display frame (convert to smaller size if needed)
        display_frame = frame.copy()
        height, width = frame.shape[:2]
        center = (width // 2, height // 2)

        # Detection (on original frame)
        fiducial = detector.detect(frame)
        
        if fiducial is None:
            # Minimal drawing when no fiducial found
            cv2.putText(display_frame, "Searching...", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            # Unpack results
            x, y, r, circularity, method_used = fiducial
            offset_x = x - center[0]
            offset_y = -(y - center[1])
            
            # Optimized drawing operations
            cv2.circle(display_frame, (x, y), r, (0, 255, 0), 2)
            cv2.circle(display_frame, (x, y), 2, (0, 0, 255), 3)
            cv2.line(display_frame, center, (x, y), (255, 255, 0), 1)
            
            # Display info (consolidated to reduce text rendering)
            info_text = [
                f"X err: {offset_x/PIXELS_PER_MM_X:.3f}mm",
                f"Y err: {offset_y/PIXELS_PER_MM_Y:.3f}mm",
                f"Circ: {circularity:.2f}",
                f"Method: {method_used}"
            ]
            for i, text in enumerate(info_text):
                cv2.putText(display_frame, text, (10, 60 + i*30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

        # Always draw crosshair (minimal impact)
        cv2.circle(display_frame, center, 3, (255, 0, 0), 2)
        cv2.line(display_frame, (center[0]-20, center[1]), (center[0]+20, center[1]), (0,0,255), 1)
        cv2.line(display_frame, (center[0], center[1]-20), (center[0], center[1]+20), (0,0,255), 1)

        # Display with minimal delay
        cv2.imshow("Alignment", display_frame)
        key = cv2.waitKey(1)  # Minimal delay for responsiveness
        
        # Handle key presses
        if key == 27:  # ESC
            return None
        elif not auto and key == ord(' '):  # Manual accept
            if fiducial is not None:
                return offset_x, offset_y
        
        # Auto mode handling with precise timing
        if auto and fiducial is not None:
            if time.time() - last_frame_time >= 5:  # 5 second observation
                return offset_x, offset_y
        else:
            last_frame_time = time.time()  # Reset timer if no fiducial

def save_image(img, name):
    debug_dir = r"C:\Users\YASH\Documents\PCB_intern_project\week1\debugging"
    os.makedirs(debug_dir, exist_ok=True)
    cv2.imwrite(os.path.join(debug_dir, f"{name}.png"), img)


def calculate_pcb_dimensions(components):
    """Calculate PCB dimensions from all component positions"""
    if len(components) == 0:
        raise ValueError("No components found to calculate PCB dimensions")
    
    # Get min/max coordinates
    x_coords = [c[1] for c in components]
    y_coords = [c[2] for c in components]
    
    min_x, max_x = min(x_coords), max(x_coords)
    min_y, max_y = min(y_coords), max(y_coords)
    
    
    #width = max_x - min_x
    #height = max_y - min_y
    pcb_min_y = -max_y  # Most negative machine Y = PCB max Y
    pcb_max_y = -min_y  # Least negative machine Y = PCB min Y
    
    width = max_x - min_x
    height = pcb_max_y - pcb_min_y
    # Add 10% margin around components
    margin = 0.0
    #width += width * margin
    height += height * margin
    
    return width, height, max_x, max_y, min_x, min_y
def generate_rotated_scan_grid(pcb_width, pcb_height, start_x, start_y, rotation_deg):
    """Generate scan grid in rotated coordinate system"""
    x_step = FOV_WIDTH_MM * (1 - OVERLAP_PERCENT)
    y_step = FOV_HEIGHT_MM * (1 - OVERLAP_PERCENT*y_change_factor) 

    cols = math.ceil(pcb_width / x_step) + 1  #  1 is being added for extra margin
    rows = math.ceil(pcb_height / y_step)

    if gantry:
        try:
            current_x, current_y = gantry.get_current_position()
            if current_y is not None:
                remaining_space = Y_LIMIT - abs(Y_LIMIT-current_y)
                if remaining_space >= 16:  # 16mm safety margin
                    rows += 1
                    print(f"Adding extra row (remaining space: {remaining_space:.1f}mm)")
        except Exception as e:
            print(f"Couldn't check machine position: {e}")

    grid_points = []
    theta = math.radians(rotation_deg)
    
    for row in range(rows):
        y = row * y_step  # Local Y coordinate
        
        if row % 2 == 0:  # Even rows: Right to Left
            for col in range(cols):
                x = -col * x_step  # Local X coordinate
                # Rotate back to machine coordinates
                x_rot = x * math.cos(theta) - y * math.sin(theta)
                y_rot = x * math.sin(theta) + y * math.cos(theta)
                
                # Translate to start position (no Y inversion here)
                x_machine = start_x + x_rot
                y_machine = start_y + y_rot  # Removed negative sign
                
                grid_points.append((x_machine, y_machine, row, col))
        else:  # Odd rows: Left to Right
            for col in range(cols):
                x = -(cols - 1) * x_step + col * x_step  # Local X coordinate
                # Rotate back to machine coordinates
                x_rot = x * math.cos(theta) - y * math.sin(theta)
                y_rot = x * math.sin(theta) + y * math.cos(theta)
                
                # Translate to start position (no Y inversion here)
                x_machine = (start_x + x_rot)
                y_machine = (start_y + y_rot)  # Removed negative sign
            
                grid_points.append((x_machine, y_machine, row, col))

    return grid_points, rows, cols

#only use if transformation won't work due to some error.
def generate_scan_grid(pcb_width, pcb_height, start_x, start_y, gantry=None):
    """Generate optimized scan grid starting from top-right corner"""
    x_step = FOV_WIDTH_MM * (1 - OVERLAP_PERCENT)
    y_step = FOV_HEIGHT_MM * (1 - OVERLAP_PERCENT*y_change_factor)

    cols = math.ceil(pcb_width / x_step) +1  # +1 for margin
    rows = math.ceil(pcb_height / y_step)   # +1 for margin

    if gantry:
        try:
            current_x, current_y = gantry.get_current_position()
            if current_y is not None:
                remaining_space = Y_LIMIT - abs(current_y)
                if remaining_space >= 16:  # 16mm safety margin
                    rows += 1
                    print(f"Adding extra row (remaining space: {remaining_space:.1f}mm)")
        except Exception as e:
            print(f"Couldn't check machine position: {e}")

    grid_points = []

    for row in range(rows):
        y = start_y + row * y_step  # Y increases as we go down from start position

        if row % 2 == 0:  # Even rows: Right to Left
            for col in range(cols):
                x = start_x - col * x_step
                grid_points.append((x, y, row, col))
        else:  # Odd rows: Left to Right
            for col in range(cols):
                x = start_x - (cols - 1) * x_step + col * x_step
                grid_points.append((x, y, row, col))

    return grid_points, rows, cols

def capture_image(camera, position, output_dir, row, col, grid_metadata):
    """Modified to use Arena camera and save individual metadata"""
    #sleep(SETTLING_TIME * 0.5)  # Short pre-capture delay
    if row == 0 and col == 0:
        sleep(SETTLING_TIME * 3)  # Extra long delay for first position
    else:
        sleep(SETTLING_TIME*0.5)
    try:
        frame = camera.get_image()
        frame = cv2.resize(frame, CAMERA_RESOLUTION)
        
        # Create filename base (without extension)
        filename_base = f"r{row}_c{col}"
        image_filename = os.path.join(output_dir, f"{filename_base}.png")
        metadata_filename = os.path.join(output_dir, f"{filename_base}.json")
        
        # Save image
        cv2.imwrite(image_filename, frame)
        
        # Save individual metadata
        grid_key = f"r{row}_c{col}"
        if grid_key in grid_metadata:
            with open(metadata_filename, 'w') as f:
                json.dump(grid_metadata[grid_key], f, indent=2)
        
        print(f"✅ Captured grid {row},{col} at X{position[0]:.1f} Y{position[1]:.1f}")
        return frame
    except Exception as e:
        print(f"❌ Failed to capture at grid {row},{col}: {str(e)}")
        return None

# ===== MAIN WORKFLOW =====
if __name__ == "__main__":
    camera = None
    gantry = None
    try:
        camera = ArenaCamera()
        if not camera.initialize():
            print("❌ Camera initialization failed. Exiting.")
            exit(1)
        gantry = GantryController(PORT)
        gantry.home()
        # Moving to F1 absolute position manually
        F1_X_ABS = 96.5
        F1_Y_ABS = 254 
        print(f"Moving to F1 absolute position X{F1_X_ABS} Y{F1_Y_ABS}...")
        gantry.move_to(F1_X_ABS, F1_Y_ABS)
        sleep(2.0)
        gantry.set_zero()  # Temporary zero at theoretical position
        print("Temporary zero set at theoretical F1 position")
        
        # Parse POS file and get components relative to F1
        fiducials, all_components = parse_pos_file(r"C:\Users\YASH\Documents\PCB_intern_project\week1\PICK_PLACE_TESTING_PCB-top_green.pos")
        print(f"Found {len(fiducials)} fiducials:")
        for fid in fiducials:
            print(f"- {fid[0]}: X{fid[1]:.2f} Y{fid[2]:.2f}")

        sleep(3)
        # Initialize camera and detector
        camera = ArenaCamera()
        if not camera.initialize():
            raise RuntimeError("Failed to initialize camera")
        detector = FiducialDetector()
        transform_calculator = PCBTransformCalculator()

        f1_offset_x = 0
        f1_offset_y = 0
        f1_original_x = 0
        f1_original_y = 0

        # Single loop for all fiducials with special handling for F1
        for refdes, x, y in fiducials:
            print(f"\n== Aligning fiducial {refdes} at X{x:.2f} Y{y:.2f} ==")
            
            # Special handling for F1
            if refdes.upper() == 'F1':
                  # Invert Y for machine coordinates
                target_x=0
                target_y=0
                #gantry.move_to(target_x, target_y)
                sleep(2.0)
                
                # Detect and correct F1 position
                for iteration in range(MAX_ITERATIONS):
                    offset_px = detect_fiducial_offset(camera, detector)
                    if offset_px is None:
                        print("Alignment aborted due to detection failure")
                        break
                        
                    offset_mm = (offset_px[0]/PIXELS_PER_MM_X, offset_px[1]/PIXELS_PER_MM_Y)
                    print(f"Iter {iteration}: Offset X{offset_mm[0]:.3f}mm Y{offset_mm[1]:.3f}mm")
                    
                    if all(abs(o) < MIN_MOVEMENT_MM for o in offset_mm):
                        print("Within acceptable tolerance")
                        break
                        
                    correction_x = offset_mm[0] 
                    correction_y = offset_mm[1]
                    target_x -= correction_x
                    target_y += correction_y
                    
                    print(f"Applying correction: X{correction_x:.3f}mm Y{correction_y:.3f}mm")
                    gantry.move_to(target_x, target_y)
                    sleep(2.0)
                
                # Store the corrected F1 position
                f1_corrected_x = target_x
                f1_corrected_y = target_y
                
                # PHYSICALLY SET NEW ZERO at corrected F1 position
                gantry.set_zero()
                sleep(2)
                print(f"✅ New permanent zero set at actual F1 position: X{target_x:.2f}, Y{target_y:.2f}")
                transform_calculator.add_fiducial_measurement(
                    ref=refdes,
                    board_x=x,  # PCB coordinates relative to original F1
                    board_y=(y) ,
                    machine_x=0  ,  # Machine coordinates relative to corrected F1
                    machine_y=0 
                )
            else:
                # For other fiducials (relative to new zero)
                target_x = x 
                target_y = -(y)
                
                gantry.move_to(target_x, target_y)
                sleep(2.0)
                stable_iterations = 0
                
                for iteration in range(MAX_ITERATIONS):
                    offset_px = detect_fiducial_offset(camera, detector)
                    if offset_px is None:
                        print("Alignment aborted due to detection failure")
                        break
                        
                    offset_mm = (offset_px[0]/PIXELS_PER_MM_X, offset_px[1]/PIXELS_PER_MM_Y)
                    print(f"Iter {iteration}: Offset X{offset_mm[0]:.3f}mm Y{offset_mm[1]:.3f}mm")
                    
                    if all(abs(o) < MIN_MOVEMENT_MM for o in offset_mm):
                        stable_iterations += 1
                        print("Within acceptable tolerance")
                        if stable_iterations >= 2:
                            break
                        continue
                        
                    correction_x = offset_mm[0] 
                    correction_y = offset_mm[1]
                    target_x -= correction_x
                    target_y += correction_y
                    
                    if not (-X_LIMIT <= target_x <= X_LIMIT and -Y_LIMIT <= target_y <= Y_LIMIT):
                        print(f"Warning: Corrected position X{target_x:.2f} Y{target_y:.2f} exceeds limits")
                        break
                        
                    print(f"Applying correction: X{correction_x:.3f}mm Y{correction_y:.3f}mm")
                    gantry.move_to(target_x, target_y)
                    sleep(2.0)
                    stable_iterations = 0
                
                print(f"✅ {refdes} aligned at X{target_x:.2f} Y{target_y:.2f}")
            
                transform_calculator.add_fiducial_measurement(
                    ref=refdes,
                    board_x=x,  # PCB coordinates relative to original F1
                    board_y=(y) ,
                    machine_x=target_x  ,  # Machine coordinates relative to corrected F1
                    machine_y=target_y 
                )

        # Calculate PCB transformation
        try:
            transform_calculator.calculate_transformation()
            transform_info = transform_calculator.get_transformation_info()
            print("\n=== PCB TRANSFORMATION CALCULATED ===")
            print(f"Rotation: {transform_info['rotation_deg']:.2f}°")
            print(f"Using {transform_info['num_fiducials']} fiducials")
        except Exception as e:
            print(f"⚠️ Failed to calculate transformation: {str(e)}")
            print("⚠️ Falling back to untransformed coordinates")
            transform_calculator.is_calibrated = False

        # Transform all component coordinates
        transformed_components = []
        for ref, x, y in all_components:
            # Convert to coordinates relative to F1 in PCB space (Y+ up)
            rel_x = x 
            rel_y = y # No Y inversion here (PCB coordinates)
            
            if transform_calculator.is_calibrated:
                try:
                    # Transform PCB-relative coordinates to machine-relative coordinates
                    #x_rel_machine, y_rel_machine = transform_calculator.transform_coordinates(rel_x, rel_y) # transfrom_coor will take care of negative sign
                    
                    ## Add back the corrected F1 position (machine coordinates Y+ down)
                    #x_trans = x_rel_machine 
                    #y_trans = y_rel_machine
                    
                    #transformed_components.append((ref, x_trans, y_trans))
                    transformed_components.append((ref, rel_x, -rel_y))
                    
                except Exception as e:
                    print(f"⚠️ Failed to transform {ref}: {str(e)}")
                    # Fallback: Simple offset from corrected F1 with Y inversion
                    transformed_components.append((
                        ref, 
                         rel_x,  # X remains same
                        - rel_y   # Invert Y for machine coordinates
                    ))
            else:
                # Fallback uncalibrated case - simple offset with Y inversion
                transformed_components.append((
                    ref,
                     rel_x,  # X remains same
                     - rel_y   # Invert Y for machine coordinates
                ))

        # Verification print
        print("\nCoordinate Verification:")
        print(f"F1 position in machine coords: {transform_calculator.transform_coordinates(0, 0) if transform_calculator.is_calibrated else (0, 0)}")
        if len(transformed_components) > 0:
            print(f"First component transformed: {transformed_components[0]}")

        # Calculate PCB dimensions from transformed coordinates
        print("\nStarting PCB scanning process...")
        pcb_width, pcb_height, max_x, max_y, min_x, min_y = calculate_pcb_dimensions(transformed_components)
        print(f"Calculated PCB dimensions: {pcb_width:.1f}mm x {pcb_height:.1f}mm")
        print(f"PCB bounds: X({min_x:.1f}-{max_x:.1f}) Y({-max_y:.1f}-{-min_y:.1f})")
        
        # Determine start position (top-right corner in rotated frame)
        if transform_calculator.is_calibrated:
            # Transform the PCB's max_x,max_y corner to machine coordinates
            # PCB Y increases UP, Machine Y increases DOWN
            rel_max_x = max_x 
            rel_min_y = (min_y )  # Invert Y for machine coordinates
            
            start_x_rel_machine, start_y_rel_machine = transform_calculator.transform_coordinates(rel_max_x, rel_min_y)
            
            # Add back the corrected F1 position
            start_x = start_x_rel_machine 
            start_y = start_y_rel_machine
            
            # DEBUG PRINTS (IDENTICAL TO OLD VERSION)
            print(f"Transformed start position:")
            print(f"- PCB coords: ({max_x:.1f}, {max_y:.1f})")
            print(f"- Machine coords: ({start_x:.1f}, {start_y:.1f})")
            print(f"- Rotation: {transform_calculator.rotation_deg:.2f}°")
        else:
            # Fallback for uncalibrated case - Y inversion matches old code
            start_x = max_x 
            start_y = min_y # Matches old code's Y inversion

        # Generate scan grid (IDENTICAL TO OLD VERSION)
        if transform_calculator.is_calibrated:
            grid_points, rows, cols = generate_rotated_scan_grid(
                pcb_width, pcb_height, 
                start_x, start_y,
                transform_calculator.rotation_deg
            )
            print(f"Generated rotated scan grid ({transform_calculator.rotation_deg:.1f}°) with {rows} rows x {cols} columns")
        else:
            grid_points, rows, cols = generate_scan_grid(pcb_width, pcb_height, start_x, start_y, gantry)
            print(f"Generated unrotated scan grid with {rows} rows x {cols} columns")

            
        
        # Generate scan grid metadata
        grid_metadata = generate_grid_metadata(
            grid_points, rows, cols, 
            transform_calculator, 
            pcb_width, pcb_height
        )
        # Create output directory and start scanning
        scan_dir = os.path.join(OUTPUT_DIR, datetime.now().strftime("%Y%m%d_%H%M%S"))
        os.makedirs(scan_dir, exist_ok=True)
        print(f"\nMoving to start position at X{start_x:.1f} Y{start_y:.1f}")
        gantry.move_to(start_x, start_y)
        sleep(SETTLING_TIME*3)
        
        # Perform scanning
        prev_row = -1
        for i, (x, y, row, col) in enumerate(grid_points):
            if row != prev_row and i > 0:
                gantry.move_to(prev_x, y, speed=SCAN_SPEED)
                sleep(SETTLING_TIME)
            gantry.move_to(x, y, speed=SCAN_SPEED)
            sleep(SETTLING_TIME)
            capture_image(camera, (x, y), scan_dir, row, col,grid_metadata)
            prev_x, prev_y = x, y
            prev_row = row
            
        print(f"\n🎉 PCB scan completed successfully!")
        print(f"Images saved to: {scan_dir}")
        
    except KeyboardInterrupt:
        print("\nAlignment interrupted by user")
    except Exception as e:
        print(f"Fatal error: {e}")
    finally:
        if camera is not None:
            camera.close()
        if gantry is not None:
            gantry.disable_motors()
        print("Program terminated.")