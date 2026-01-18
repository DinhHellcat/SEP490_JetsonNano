import socket
import json
import threading
import time
import sys
import os
import cv2
import requests
import firebase_admin
from firebase_admin import credentials, db
import urllib.request

# ==============================================================================
# 1. CẤU HÌNH HỆ THỐNG
# ==============================================================================
TCP_IP = '0.0.0.0'
TCP_PORT = 5000

# Cấu hình Firebase
CRED_PATH = 'serviceAccountKey.json' 
FIREBASE_URL = 'https://shsiotv1-default-rtdb.asia-southeast1.firebasedatabase.app/' 

# Cấu hình API Backend (Đã cập nhật chuẩn)
API_URL = "https://backend.fmate.id.vn/api/Face/verify"

# Cấu hình Camera
ENABLE_CAMERA = True
CAMERA_INDEX = 0
FACE_CASCADE_FILENAME = 'haarcascade_frontalface_default.xml'
FACE_CASCADE_URL = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
SEND_COOLDOWN = 5 

# Cấu hình Motion Detection
MOTION_THRESHOLD = 25
MIN_AREA = 500

# Quản lý kết nối Socket của các Node (Key: NodeID, Value: SocketConnection)
node_sockets = {}

# ==============================================================================
# 2. KHỞI TẠO & TIỆN ÍCH
# ==============================================================================
def check_and_download_model():
    if not os.path.exists(FACE_CASCADE_FILENAME):
        try:
            urllib.request.urlretrieve(FACE_CASCADE_URL, FACE_CASCADE_FILENAME)
        except: pass

try:
    if not firebase_admin._apps:
        cred = credentials.Certificate(CRED_PATH)
        firebase_admin.initialize_app(cred, {'databaseURL': FIREBASE_URL})
    print("[INIT] Firebase Connected!")
except Exception as e:
    print(f"[CRITICAL] Loi Firebase: {e}")

# ==============================================================================
# 3. LUỒNG CAMERA
# ==============================================================================
def start_camera_process():
    if not ENABLE_CAMERA: return

    check_and_download_model()
    face_cascade = cv2.CascadeClassifier(FACE_CASCADE_FILENAME)
    
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("[CAMERA ERROR] Khong mo duoc Camera.")
        return

    print("[CAMERA] Bat dau quet chuyen dong & khuon mat...")
    
    last_send_time = 0
    prev_frame = None 

    while True:
        try:
            ret, frame = cap.read()
            if not ret: continue

            # Xử lý ảnh
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (21, 21), 0)

            if prev_frame is None:
                prev_frame = gray
                continue

            # PHÁT HIỆN CHUYỂN ĐỘNG
            frame_delta = cv2.absdiff(prev_frame, gray)
            thresh = cv2.threshold(frame_delta, MOTION_THRESHOLD, 255, cv2.THRESH_BINARY)[1]
            thresh = cv2.dilate(thresh, None, iterations=2)
            
            cnts_tuple = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cnts = cnts_tuple[0] if len(cnts_tuple) == 2 else cnts_tuple[1]
            
            is_motion = False
            for c in cnts:
                if cv2.contourArea(c) > MIN_AREA:
                    is_motion = True
                    break
            
            prev_frame = gray

            # NẾU CÓ CHUYỂN ĐỘNG -> TÌM MẶT
            if is_motion:
                gray_origin = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) 
                faces = face_cascade.detectMultiScale(gray_origin, 1.1, 5)

                if len(faces) > 0:
                    current_time = time.time()
                    if current_time - last_send_time > SEND_COOLDOWN:
                        print(f"[FACE DETECTED] Tim thay {len(faces)} khuon mat. Dang gui API...")
                        
                        (x, y, w, h) = faces[0]
                        face_img = frame[y:y+h, x:x+w]
                        _, img_encoded = cv2.imencode('.jpg', face_img)
                        
                        try:
                            files = {'image': ('face.jpg', img_encoded.tobytes(), 'image/jpeg')}
                            # Gửi API Verify
                            requests.post(API_URL, files=files, timeout=5)
                            print(f"[API SENT] Success")
                        except Exception as e:
                            print(f"[API ERROR] {e}")
                        
                        last_send_time = current_time
            
            time.sleep(0.05)
            
        except Exception as e:
            print(f"[CAMERA LOOP ERROR] {e}")
            time.sleep(1)

# ==============================================================================
# 4. LUỒNG GATEWAY STM32 (SOCKET UPLINK)
# ==============================================================================
def handle_client(conn, addr):
    print(f"[NEW CONNECTION] Tu {addr}")
    current_node_id = None
    
    try:
        while True:
            data = conn.recv(1024)
            if not data: break
            
            raw_msg = data.decode('utf-8', errors='ignore').strip()
            messages = raw_msg.split('\n')
            
            for msg in messages:
                if not msg: continue
                
                # Handshake: CONNECT:NODE_01
                if msg.startswith("CONNECT:"):
                    parts = msg.split(':')
                    if len(parts) >= 2:
                        current_node_id = parts[1]
                        node_sockets[current_node_id] = conn
                        print(f"[HANDSHAKE] Node ID: {current_node_id} Connected!")
                
                # Telemetry JSON: {"temp":...}
                elif msg.startswith("{") and msg.endswith("}"):
                    try:
                        json_data = json.loads(msg)
                        
                        # In log
                        t = json_data.get('temp', 'N/A')
                        g2 = json_data.get('gas_mq2', 'N/A')
                        print(f"[{current_node_id}] Temp:{t} | Gas:{g2}")

                        # Đẩy lên Firebase
                        if current_node_id:
                            ref = db.reference(f'devices/{current_node_id}/telemetry')
                            json_data['timestamp'] = int(time.time() * 1000)
                            ref.set(json_data)
                            
                    except json.JSONDecodeError:
                        print(f"[JSON ERROR] {msg}")
                else:
                    print(f"[RAW MSG] {msg}")

    except Exception as e:
        print(f"[SOCKET ERROR] Node {current_node_id}: {e}")
    finally:
        if current_node_id in node_sockets:
            del node_sockets[current_node_id]
        conn.close()

def start_gateway():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        server.bind((TCP_IP, TCP_PORT))
        server.listen(5)
        print(f"[GATEWAY] Listening on {TCP_PORT}...")
    except Exception as e:
        print(f"[CRITICAL] Port {TCP_PORT} ban: {e}")
        return

    while True:
        try:
            conn, addr = server.accept()
            t = threading.Thread(target=handle_client, args=(conn, addr))
            t.daemon = True
            t.start()
        except:
            break

# ==============================================================================
# 5. LUỒNG FIREBASE LISTENER (DOWNLINK) - QUAN TRỌNG
# ==============================================================================
def on_firebase_command(event):
    """
    Hàm này được gọi TỰ ĐỘNG khi Firebase 'commands' có thay đổi
    """
    try:
        # Debug: In ra để biết có nhận được lệnh không
        print(f"\n[FIREBASE EVENT] Path: {event.path} | Data: {event.data}")

        if event.path == "/" or event.data is None:
            return

        # 1. Parse Path
        # Event path ví dụ: /NODE_01/NODE_01_RELAY_1
        clean_path = event.path.strip("/") # -> NODE_01/NODE_01_RELAY_1
        parts = clean_path.split("/")

        if len(parts) >= 2:
            target_node_id = parts[0]     # NODE_01
            hardware_id = parts[1]        # NODE_01_RELAY_1
            val = str(event.data).upper() # ON hoặc OFF

            # 2. Tạo lệnh gửi xuống STM32 (Cắt bỏ NODE_01_ ở đầu tên thiết bị)
            # VD: NODE_01_RELAY_1 -> RELAY_1
            device_name = hardware_id
            if device_name.startswith(f"{target_node_id}_"):
                device_name = device_name.replace(f"{target_node_id}_", "")

            # Format lệnh: CMD:RELAY_1:ON
            cmd_str = f"CMD:{device_name}:{val}"

            # 3. Gửi xuống Socket tương ứng
            if target_node_id in node_sockets:
                conn = node_sockets[target_node_id]
                try:
                    conn.sendall(f"{cmd_str}\n".encode('utf-8'))
                    print(f" -> [SENT DOWNLINK] To {target_node_id}: {cmd_str}")
                except Exception as e:
                    print(f" -> [ERROR] Send fail: {e}")
            else:
                print(f" -> [WARNING] Node {target_node_id} not connected!")
    
    except Exception as e:
        print(f"[LISTENER ERROR] {e}")

def start_firebase_listener():
    print("[FIREBASE] Khoi dong Listener tai node 'commands'...")
    ref = db.reference('commands')
    # Lắng nghe liên tục
    ref.listen(on_firebase_command)

# ==============================================================================
# 6. MAIN LOOP
# ==============================================================================
if __name__ == "__main__":
    # 1. Chạy Socket Server (Nhận tin từ STM32)
    t_gw = threading.Thread(target=start_gateway)
    t_gw.daemon = True
    t_gw.start()

    # 2. Chạy Firebase Listener (Nhận lệnh từ App)
    t_fb = threading.Thread(target=start_firebase_listener)
    t_fb.daemon = True
    t_fb.start()

    # 3. Chạy Camera (Luồng chính)
    time.sleep(2) # Chờ các luồng kia ổn định
    start_camera_process()