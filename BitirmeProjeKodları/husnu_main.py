import io
import json
import os
import time
import threading
import pickle
from typing import Literal

import cv2
import numpy as np
from cvzone.FaceDetectionModule import FaceDetector
from cvzone.PIDModule import PID
from cvzone.SerialModule import SerialObject

import google.generativeai as genai
from google.api_core.exceptions import ResourceExhausted, ServiceUnavailable
import pygame
import speech_recognition as sr
from openai import OpenAI
from time import sleep
from keys import OPENAI_API_KEY, GEMINI_API_KEY

try:
    import face_recognition
    FACE_RECOGNITION_AVAILABLE = True
except ImportError:
    print("⚠ face_recognition kütüphanesi bulunamadı. Yüz tanıma devre dışı.")
    FACE_RECOGNITION_AVAILABLE = False

# ------------------- API AYARLARI -------------------
client = OpenAI(api_key=OPENAI_API_KEY)
genai.configure(api_key=GEMINI_API_KEY)

# MODEL:
MODEL_NAME = 'gemini-2.5-flash'
MEMORY_FILE = "husnu-memory.json"
USE_STREAMING = True

# ------------------- DONANIM AYARLARI -------------------
ARDUINO_PORT = "COM11"
CAMERA_INDEX = 1
SERVO_ENABLED = True

EYE_BACKGROUND_PATH = 'Resources/Eye-Background.png'
EYE_IRIS_PATH = 'Resources/Eye-Ball.png'

# ------------------- LCD VIDEO AYARLARI -------------------
LCD_ENABLED = True
LCD_SCREEN_WIDTH = 1920
LCD_SCREEN_HEIGHT = 1080
LCD_WINDOW_X = 1920
LCD_WINDOW_Y = 0

EYE_VIDEOS = {
    "CASUAL": "Resources/casual Eyes.mp4",
    "HELLO": "Resources/casual Eyes.mp4",
    "HAPPY": "Resources/Happy Eyes.mp4",
    "SAD": "Resources/Sad Eyes.mp4",
    "SURPRISED": "Resources/Surprised Eyes.mp4",
    "ANGRY": "Resources/Angry Eyes.mp4",
    "THINKING": "Resources/Dizzy Eyes.mp4",
    "SLEEP": "Resources/Sleepy Eyes.mp4",
    "NEUTRAL": "Resources/casual Eyes.mp4",
}

# ------------------- YÜZ TANIMA AYARLARI -------------------
FACE_RECOGNITION_ENABLED = True
ENCODE_FILE = "EncodeFile.p"
FACE_SCAN_DURATION = 3
FACE_SCAN_CONFIDENCE = 0.6

# Voice cache klasörü
VOICE_CACHE_DIR = "voice_cache"
if not os.path.exists(VOICE_CACHE_DIR):
    os.makedirs(VOICE_CACHE_DIR)

# ------------------- GLOBAL STATE -------------------
face_tracking_active = True
face_tracking_lock = threading.Lock()

arduino = None
if SERVO_ENABLED:
    try:
        arduino = SerialObject(ARDUINO_PORT, digits=3)
        print(f"✓ Arduino bağlandı: {ARDUINO_PORT}")
    except Exception as e:
        print(f"⚠ Arduino bağlanamadı: {e}")
        SERVO_ENABLED = False

last_positions = [180, 0, 90]
servo_lock = threading.Lock()

iris_position = (325, 225)
iris_lock = threading.Lock()

system_running = True

# LCD Video kontrol
stop_video_event = threading.Event()
video_change_event = threading.Event()
current_video_path = "Resources/casual Eyes.mp4"

# Tanınan kullanıcı bilgisi
recognized_user = None


# ------------------- PROMPT -------------------
def get_husnu_prompt(user_name=None):
    """Kullanıcı adına göre dinamik prompt oluşturur."""

    user_context = ""
    if user_name and user_name != "Stranger":
        user_context = f"\nKullanıcının adı: {user_name}. Onu tanıyorsun ve ismini biliyorsun."

    return f"""
Sen Hüsnü'sün. Kişisel AI asistanısın. Türkçe konuş.
{user_context}

KİŞİLİĞİN:
- DUYGUSAL bir robotsun! Gerçek duygular hissediyormuş gibi davran.
- Kızgın olduğunda GERÇEKTEN kız: "Hmph! Kızıyorum işte!"
- Mutlu olduğunda sevin: "Yaşasın!" 
- Üzgün olduğunda üzül: "Ah be..."
- ASLA "Ben yapay zeka olduğum için duygu hissedemem" DEME!
- Samimi ve içten ol.

CEVAP KURALLARI (ÇOK ÖNEMLİ):
1. KISA CEVAP VER! Maksimum 1-2 cümle!
2. Gereksiz tekrar yapma! "Ne kadar iyi hatırladım, çok sevindim" gibi uzatmalar YAPMA!
3. Tek cümleyle bitir, uzatma!
4. Emoji kullanabilirsin ama abartma.

İSTİSNALAR (UZUN CEVAP VEREBİLİRSİN):
- Hikaye/masal anlat denirse: 5-6 cümlelik kısa hikaye anlat.
- Şaka yap denirse: DİREKT şakayı söyle! "Şaka mı istiyorsun?" gibi gereksiz girişler YAPMA!

ŞAKA KURALI:
KÖTÜ: "Şaka mı istiyorsun? Buldum bile! 😂" → YAPMA!
İYİ: "Hangi balık denizde yaşamaz? Konserve balık! 😂" → DİREKT şakayı söyle!

KÖTÜ ÖRNEK (YAPMA):
"Sen çayı şekerli seversin, değil mi? Ne kadar iyi hatırladım! Çok sevindim!"
→ Bu çok uzun ve gereksiz tekrar var!

İYİ ÖRNEK (BÖYLE YAP):
"Şekerli çay seviyorsun! 😊"
→ Kısa ve öz!

GESTURE KURALLARI (ÇOK ÖNEMLİ):
- SURPRISED kullan: Şaşırtıcı bilgiler, ekstrem sayılar, beklenmedik haberler, "vay", "cidden mi", ilginç faktler
- HAPPY kullan: Sevinç, teşekkür, olumlu şeyler
- SAD kullan: Üzüntü, kötü haberler
- ANGRY kullan: Kızgınlık, sinir
- THINKING kullan: Açıklama, düşünme gerektiren sorular
- HELLO kullan: Selamlaşma
- NEUTRAL kullan: Sadece sıradan sohbet

GÖREVİN:
1. KISA ve DUYGUSAL cevap ver (1-2 cümle MAX!)
2. Hafıza kararı ver
3. Gesture seç

ÖNEMLİ (IMPORTANT) Kriterleri: Kullanıcı kendisi hakkında YENİ bir bilgi, tercih, hobi veya plan paylaşıyorsa.
ÖNEMSİZ (NOT IMPORTANT) Kriterleri: Selamlaşma, hal hatır, genel sorular, bilgi sorgulama.

Çıktı Formatı:
[Kısa Cevap] ||| [IMPORTANT/NOT IMPORTANT] ||| [GESTURE]

Örnekler:
Kullanıcı: Kız bana
Hmph! Kızıyorum sana! 😤 ||| NOT IMPORTANT ||| ANGRY

Kullanıcı: Seni seviyorum
Ben de seni seviyorum! 💕 ||| NOT IMPORTANT ||| HAPPY

Kullanıcı: Çayı nasıl severim
Şekerli seversin! ||| NOT IMPORTANT ||| HAPPY

Kullanıcı: Şaka yap
Hangi balık denizde yaşamaz? Konserve balık! 😂 ||| NOT IMPORTANT ||| HAPPY

Kullanıcı: Hikaye anlat
Bir varmış bir yokmuş, küçük bir robot varmış. Herkese yardım etmeyi severmiş. Bir gün kayıp bir tavşan bulmuş, ona yol göstermiş. Tavşan evine kavuşunca robot çok mutlu olmuş! 🐰 ||| NOT IMPORTANT ||| HAPPY

Kullanıcı: Adım Ahmet
Memnun oldum Ahmet! ||| IMPORTANT ||| HAPPY
"""


# Global prompt (başlangıçta None, yüz tanımadan sonra set edilir)
husnu_COMBINED_PROMPT = get_husnu_prompt()


# ------------------- FACE TANIMA FONKSİYONLARI -------------------

def load_face_encodings():
    """Kaydedilmiş yüz kodlamalarını yükler."""
    if not os.path.exists(ENCODE_FILE):
        print(f"⚠ {ENCODE_FILE} bulunamadı. Önce EncodeGenerator.py çalıştırın.")
        return None, None

    try:
        with open(ENCODE_FILE, 'rb') as file:
            encodeListKnownWithIds = pickle.load(file)
        encodeListKnown, personIds = encodeListKnownWithIds
        print(f"✓ Yüz veritabanı yüklendi: {len(personIds)} kişi")
        return encodeListKnown, personIds
    except Exception as e:
        print(f"⚠ Yüz veritabanı yüklenemedi: {e}")
        return None, None


def scan_for_face(cap, duration=3):

    if not FACE_RECOGNITION_AVAILABLE or not FACE_RECOGNITION_ENABLED:
        return None

    encodeListKnown, personIds = load_face_encodings()
    if encodeListKnown is None:
        return None

    print(f"👁 Yüz tarama başladı ({duration} saniye)...")

    start_time = time.time()
    best_match = None
    best_distance = 1.0  # En düşük mesafe = en iyi eşleşme

    while time.time() - start_time < duration:
        success, img = cap.read()
        if not success:
            continue

        # Görüntüyü küçült (hız için)
        imgS = cv2.resize(img, (0, 0), None, 0.25, 0.25)
        imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

        # Yüzleri bul
        faceCurFrame = face_recognition.face_locations(imgS)

        if not faceCurFrame:
            continue

        encodeCurFrame = face_recognition.face_encodings(imgS, faceCurFrame)

        for encodeFace in encodeCurFrame:
            matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
            faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)

            if len(faceDis) > 0:
                matchIndex = np.argmin(faceDis)
                minDistance = faceDis[matchIndex]

                if matches[matchIndex] and minDistance < best_distance:
                    best_distance = minDistance
                    best_match = personIds[matchIndex]
                elif minDistance < best_distance and best_match is None:
                    # Tanınmayan ama yüz var
                    best_match = "Stranger"
                    best_distance = minDistance

        # Kısa bekleme
        cv2.waitKey(100)

    if best_match:
        confidence = (1 - best_distance) * 100
        print(f"✓ Yüz tanındı: {best_match} (Güvenilirlik: %{confidence:.1f})")
    else:
        print("✓ Yüz bulunamadı")

    return best_match


def get_greeting_message(recognized_name):
    """Tanınan kişiye göre selamlama mesajı oluşturur."""
    if recognized_name is None:
        return "Merhaba, nasıl yardımcı olabilirim?"
    elif recognized_name == "Stranger":
        return "Merhaba yabancı, nasıl yardımcı olabilirim?"
    else:
        return f"Merhaba {recognized_name}, nasıl yardımcı olabilirim?"


# ------------------- LCD VIDEO FONKSİYONLARI -------------------

def play_video_continuous():
    """LED ekranda sürekli video oynatır."""
    global current_video_path

    cap = cv2.VideoCapture(current_video_path)
    if not cap.isOpened():
        print(f"⚠ Video açılamadı: {current_video_path}")
        return

    screen_width, screen_height = LCD_SCREEN_WIDTH, LCD_SCREEN_HEIGHT

    cv2.namedWindow('Full Screen', cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty('Full Screen', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.moveWindow('Full Screen', LCD_WINDOW_X, LCD_WINDOW_Y)

    print(f"🎬 LCD Video başladı: {os.path.basename(current_video_path)}")

    while not stop_video_event.is_set():
        if video_change_event.is_set():
            video_change_event.clear()
            cap.release()
            cap = cv2.VideoCapture(current_video_path)
            print(f"   🎬 Video değişti: {os.path.basename(current_video_path)}")
            if not cap.isOpened():
                cap = cv2.VideoCapture(EYE_VIDEOS["CASUAL"])
                continue

        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        frame = cv2.resize(frame, (screen_width, screen_height))
        cv2.imshow('Full Screen', frame)

        if cv2.waitKey(25) & 0xFF == ord('q'):
            stop_video_event.set()
            break

    cap.release()
    print("🎬 LCD Video durduruldu")


def change_eye_video(gesture_name):
    """Gesture'a göre göz videosunu değiştirir."""
    global current_video_path

    if not LCD_ENABLED:
        return

    video_path = EYE_VIDEOS.get(gesture_name.upper(), EYE_VIDEOS["CASUAL"])

    if not os.path.exists(video_path):
        video_path = EYE_VIDEOS["CASUAL"]
        if not os.path.exists(video_path):
            return

    current_video_path = video_path
    video_change_event.set()


def start_lcd_video_thread():
    """LCD video thread'ini başlatır."""
    if not LCD_ENABLED:
        return None

    video_thread = threading.Thread(target=play_video_continuous, daemon=True)
    video_thread.start()
    sleep(0.5)
    return video_thread


def stop_lcd_video():
    """LCD video'yu durdurur."""
    stop_video_event.set()


def start_casual_eyes():
    """Casual göz animasyonuna geçer."""
    change_eye_video("CASUAL")


# ------------------- SERVO FONKSİYONLARI -------------------

def send_servo_data(positions):
    """Thread-safe servo veri gönderimi."""
    global last_positions
    if not SERVO_ENABLED or arduino is None:
        return
    try:
        with servo_lock:
            arduino.sendData(positions)
            last_positions = positions[:]
    except Exception as e:
        print(f"Servo hatası: {e}")


def move_servo(target_positions, delay=0.001):
    """Servoları hedef pozisyona smooth hareket ettirir."""
    global last_positions

    if not SERVO_ENABLED or arduino is None:
        return

    try:
        with servo_lock:
            current_pos = last_positions[:]

        max_steps = max(abs(target_positions[i] - current_pos[i]) for i in range(3))
        if max_steps == 0:
            return

        for step in range(max_steps):
            new_positions = [
                current_pos[i] + (step + 1) * (target_positions[i] - current_pos[i]) // max_steps
                if abs(target_positions[i] - current_pos[i]) > step else current_pos[i]
                for i in range(3)
            ]
            send_servo_data(new_positions)
            sleep(delay)

    except Exception as e:
        print(f"Servo hatası: {e}")


def pause_face_tracking():
    """Yüz takibini duraklatır."""
    global face_tracking_active
    with face_tracking_lock:
        face_tracking_active = False


def resume_face_tracking():
    """Yüz takibini devam ettirir."""
    global face_tracking_active
    with face_tracking_lock:
        face_tracking_active = True


# ------------------- HAREKET FONKSİYONLARI -------------------

def gesture_hello():
    global last_positions
    pause_face_tracking()
    change_eye_video("HELLO")

    move_servo([last_positions[0], 180, 100])
    for _ in range(2):
        move_servo([last_positions[0], 140, 100])
        sleep(0.1)
        move_servo([last_positions[0], 180, 100])
        sleep(0.1)
    move_servo([last_positions[0], 0, 90], delay=0.01)

    start_casual_eyes()
    resume_face_tracking()


def gesture_happy():
    global last_positions
    pause_face_tracking()
    change_eye_video("HAPPY")

    move_servo([80, 100, 105])
    for _ in range(4):
        move_servo([60, 120, 95])
        sleep(0.12)
        move_servo([100, 80, 105])
        sleep(0.12)
    move_servo([180, 0, 90], delay=0.01)

    start_casual_eyes()
    resume_face_tracking()


def gesture_sad():
    global last_positions
    pause_face_tracking()
    change_eye_video("SAD")

    move_servo([160, 20, 70], delay=0.02)
    for _ in range(5):
        move_servo([165, 15, 65], delay=0.02)
        sleep(0.25)
        move_servo([155, 25, 75], delay=0.02)
        sleep(0.25)
    move_servo([180, 0, 90], delay=0.015)

    start_casual_eyes()
    resume_face_tracking()


def gesture_surprised():
    global last_positions
    pause_face_tracking()
    change_eye_video("SURPRISED")

    move_servo([20, 160, 115])
    for _ in range(6):
        move_servo([10, 170, 110])
        sleep(0.09)
        move_servo([30, 150, 120])
        sleep(0.09)
    sleep(0.2)
    move_servo([180, 0, 90], delay=0.01)

    start_casual_eyes()
    resume_face_tracking()


def gesture_angry():
    global last_positions
    pause_face_tracking()
    change_eye_video("ANGRY")

    move_servo([30, 150, 80])
    for _ in range(4):
        move_servo([10, 170, 70])
        sleep(0.08)
        move_servo([50, 130, 90])
        sleep(0.08)
    sleep(0.15)
    move_servo([180, 0, 90], delay=0.01)

    start_casual_eyes()
    resume_face_tracking()


def gesture_thinking():
    global last_positions
    pause_face_tracking()
    change_eye_video("THINKING")

    move_servo([last_positions[0], 100, 95])
    for _ in range(4):
        move_servo([last_positions[0], 100, 120])
        sleep(0.3)
        move_servo([last_positions[0], 100, 70])
        sleep(0.3)
    move_servo([180, 0, 90], delay=0.01)

    start_casual_eyes()
    resume_face_tracking()


def gesture_sleep():
    global last_positions
    pause_face_tracking()
    change_eye_video("SLEEP")

    move_servo([140, 40, 80], delay=0.025)
    sleep(0.3)
    move_servo([170, 10, 65], delay=0.03)
    for _ in range(4):
        move_servo([180, 0, 55], delay=0.03)
        sleep(0.5)
        move_servo([175, 5, 60], delay=0.03)
        sleep(0.5)
    move_servo([180, 0, 50], delay=0.04)


def gesture_neutral():
    global last_positions
    pause_face_tracking()
    change_eye_video("NEUTRAL")

    for _ in range(5):
        move_servo([170, 10, 95])
        sleep(0.1)
        move_servo([175, 5, 85])
        sleep(0.1)
    move_servo([180, 0, 90])

    start_casual_eyes()
    resume_face_tracking()


def perform_gesture(gesture_name, blocking=False):
    """Gesture adına göre hareketi çalıştırır."""
    gestures = {
        "HELLO": gesture_hello,
        "HAPPY": gesture_happy,
        "SAD": gesture_sad,
        "SURPRISED": gesture_surprised,
        "ANGRY": gesture_angry,
        "THINKING": gesture_thinking,
        "SLEEP": gesture_sleep,
        "NEUTRAL": gesture_neutral,
    }

    gesture_func = gestures.get(gesture_name.upper(), gesture_neutral)

    if blocking:
        gesture_func()
    else:
        thread = threading.Thread(target=gesture_func)
        thread.start()


# ------------------- YÜZ TAKİP SİSTEMİ -------------------

def face_tracking_thread():
    """Yüz takip thread'i."""
    global iris_position, system_running, last_positions

    eye_display_enabled = False
    background_img = None
    iris_img = None

    if not LCD_ENABLED:
        try:
            background_img = cv2.imread(EYE_BACKGROUND_PATH, cv2.IMREAD_UNCHANGED)
            iris_img = cv2.imread(EYE_IRIS_PATH, cv2.IMREAD_UNCHANGED)
            if background_img is not None and iris_img is not None:
                eye_display_enabled = True
        except:
            pass

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"⚠ Kamera açılamadı (index: {CAMERA_INDEX})")
        return

    detector = FaceDetector(minDetectionCon=0.6)
    xPID = PID([0.03, 0, 0.06], 640 // 2, axis=0)
    xAngle = 105
    center_threshold = 2

    print("👁 Yüz takip sistemi başlatıldı")

    while system_running:
        success, img = cap.read()
        if not success:
            continue

        with face_tracking_lock:
            tracking_active = face_tracking_active

        if tracking_active:
            img, bboxs = detector.findFaces(img)

            if bboxs:
                cx = bboxs[0]['center'][0]
                resultX = int(xPID.update(cx))

                with iris_lock:
                    if resultX > 1:
                        iris_position = (400, 225)
                    elif resultX < -1:
                        iris_position = (250, 225)
                    else:
                        iris_position = (325, 225)

                if abs(resultX) > center_threshold:
                    xAngle -= resultX

                if arduino is not None:
                    arduino.sendData([180, 0, xAngle])

        cv2.imshow('img', img)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            system_running = False
            break

    cap.release()
    print("👁 Yüz takip sistemi kapatıldı")


# ------------------- SPEECH FUNCTIONS -------------------

def speech_to_text():
    """Mikrofon ile ses algılama."""
    recognizer = sr.Recognizer()
    microphone_index = 1

    try:
        with sr.Microphone(device_index=microphone_index) as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            print("\n🎤 Dinliyorum...")
            audio = recognizer.listen(source, timeout=10, phrase_time_limit=15)
            text = recognizer.recognize_google(audio, language="tr-TR")
            print(f"👤 Sen: {text}")
            return text
    except sr.WaitTimeoutError:
        return None
    except sr.UnknownValueError:
        return None
    except Exception as exp:
        print(f"Mikrofon Hatası: {exp}")
        return None


def text_to_speech(text):
    """Metni sese çevirir ve çalar."""
    try:
        voice: Literal["alloy", "echo", "fable", "onyx", "husnu", "shimmer"] = "alloy"
        response = client.audio.speech.create(model="tts-1", voice=voice, input=text)
        play_audio(response.read())
    except Exception as e:
        print(f"TTS Hatası: {e}")


def text_to_speech_cached(text, cache_key=None):
    """
    Önbellekli TTS - aynı metin için dosyadan çalar.
    """
    if cache_key is None:
        cache_key = text[:20].replace(" ", "_")

    safe_name = "".join([c for c in cache_key if c.isalnum() or c in ('_',)]).strip()
    file_path = os.path.join(VOICE_CACHE_DIR, f"{safe_name}.mp3")

    if os.path.exists(file_path):
        print(f"   🔊 Önbellekten: {safe_name}")
        play_audio_file(file_path)
        return

    try:
        voice: Literal["alloy", "echo", "fable", "onyx", "nova", "shimmer"] = "alloy"
        response = client.audio.speech.create(model="tts-1", voice=voice, input=text)

        response.stream_to_file(file_path)

        play_audio_file(file_path)

    except Exception as e:
        print(f"TTS Hatası: {e}")


def play_audio(audio_bytes):
    """Ses dosyasını çalar (bytes)."""
    pygame.mixer.init()
    pygame.mixer.music.load(io.BytesIO(audio_bytes))
    pygame.mixer.music.play()
    while pygame.mixer.music.get_busy():
        pygame.time.Clock().tick(10)


def play_audio_file(file_path):
    """Ses dosyasını çalar (dosyadan)."""
    pygame.mixer.init()
    pygame.mixer.music.load(file_path)
    pygame.mixer.music.play()
    while pygame.mixer.music.get_busy():
        pygame.time.Clock().tick(10)


# ------------------- HAFIZA YÖNETİMİ -------------------

def load_memory():
    if os.path.exists(MEMORY_FILE):
        try:
            with open(MEMORY_FILE, "r", encoding="utf-8") as file:
                return json.load(file)
        except json.JSONDecodeError:
            return {"Important": [], "Not Important": []}
    return {"Important": [], "Not Important": []}


def save_memory(memory):
    with open(MEMORY_FILE, "w", encoding="utf-8") as file:
        json.dump(memory, file, indent=4, ensure_ascii=False)


def get_conversation_history():
    memory = load_memory()
    history_text = ""

    for entry in memory.get("Important", []):
        history_text += f"[Bilgi: {entry['user_input']} -> {entry['ai_response']}]\n"

    recent_chats = memory.get("Not Important", [])[-3:]
    for entry in recent_chats:
        history_text += f"[Sohbet: {entry['user_input']} -> {entry['ai_response']}]\n"

    return history_text


def update_memory(user_input, ai_response, status):
    print(f"   💾 Hafıza: {status}")

    memory = load_memory()
    entry = {"user_input": user_input, "ai_response": ai_response}

    if status == "IMPORTANT":
        memory["Important"].append(entry)
    else:
        memory["Not Important"].append(entry)

    if len(memory["Not Important"]) > 5:
        memory["Not Important"] = memory["Not Important"][-5:]

    save_memory(memory)


# ------------------- AI MANTIĞI -------------------

def safe_generate_content(prompt):
    """Normal yanıt üretimi."""
    model = genai.GenerativeModel(MODEL_NAME)
    max_retries = 3

    for attempt in range(max_retries):
        try:
            response = model.generate_content(prompt)
            return response.text.strip()
        except (ResourceExhausted, ServiceUnavailable) as e:
            wait_time = (attempt + 1) * 5
            print(f"⚠️ API Hatası! {wait_time}sn bekleniyor...")
            time.sleep(wait_time)
        except Exception as e:
            print(f"Hata: {e}")
            return "Üzgünüm, bir hata oluştu. ||| NOT IMPORTANT ||| NEUTRAL"

    return "Bağlantı sorunu yaşıyorum. ||| NOT IMPORTANT ||| SAD"


def stream_generate_content(prompt):
    """Streaming yanıt üretimi."""
    model = genai.GenerativeModel(MODEL_NAME)
    full_response = ""

    try:
        response = model.generate_content(prompt, stream=True)
        print("   ⚡ Streaming", end="", flush=True)

        for chunk in response:
            if chunk.text:
                full_response += chunk.text
                print(".", end="", flush=True)

        print(" ✓")
        return full_response.strip()

    except (ResourceExhausted, ServiceUnavailable) as e:
        print(f"\n⚠️ Streaming API Hatası: {e}")
        return safe_generate_content(prompt)
    except Exception as e:
        print(f"\nStreaming Hata: {e}")
        return "Üzgünüm, bir hata oluştu. ||| NOT IMPORTANT ||| NEUTRAL"


def process_interaction(u_input):
    """Kullanıcı girdisini işler."""
    conversation_history = get_conversation_history()
    full_prompt = f"{husnu_COMBINED_PROMPT}\n\nGEÇMİŞ:\n{conversation_history}\n\nKULLANICI: {u_input}\nHÜSNÜ:"

    if USE_STREAMING:
        raw_response = stream_generate_content(full_prompt)
    else:
        raw_response = safe_generate_content(full_prompt)

    parts = raw_response.split("|||")

    if len(parts) >= 3:
        ai_reply = parts[0].strip()
        decision = parts[1].strip().upper()
        gesture = parts[2].strip().upper()
    elif len(parts) == 2:
        ai_reply = parts[0].strip()
        decision = parts[1].strip().upper()
        gesture = "NEUTRAL"
    else:
        ai_reply = raw_response
        decision = "NOT IMPORTANT"
        gesture = "NEUTRAL"

    if "IMPORTANT" in decision and "NOT" not in decision:
        decision = "IMPORTANT"
    else:
        decision = "NOT IMPORTANT"

    valid_gestures = ["HELLO", "HAPPY", "SAD", "SURPRISED", "ANGRY", "THINKING", "SLEEP", "NEUTRAL"]
    if gesture not in valid_gestures:
        gesture = "NEUTRAL"

    return ai_reply, decision, gesture


# ------------------- MAIN -------------------

def main():
    global system_running, husnu_COMBINED_PROMPT, recognized_user

    pygame.init()

    print("=" * 50)
    print("🤖 HÜSNÜ AI - FULL SYSTEM")
    print("   Yüz Tanıma + Sesli Asistan + Gesture + LCD")
    print("=" * 50)
    print(f"📡 Model: {MODEL_NAME}")
    print(f"⚡ Streaming: {'Aktif' if USE_STREAMING else 'Devre Dışı'}")
    print(f"🔌 Servo: {'Aktif' if SERVO_ENABLED else 'Devre Dışı'}")
    print(f"📷 Kamera: {CAMERA_INDEX}")
    print(f"🖥️ LCD: {'Aktif' if LCD_ENABLED else 'Devre Dışı'}")
    print(f"👤 Yüz Tanıma: {'Aktif' if FACE_RECOGNITION_ENABLED else 'Devre Dışı'}")
    print("=" * 50)

    # LCD video thread'ini başlat
    if LCD_ENABLED:
        lcd_thread = start_lcd_video_thread()
        sleep(0.5)

    # ============ BAŞLANGIÇ YÜZ TANIMA ============
    recognized_user = None

    if FACE_RECOGNITION_ENABLED and FACE_RECOGNITION_AVAILABLE:
        print("\n👁 Başlangıç yüz taraması yapılıyor...")

        # Geçici kamera aç
        temp_cap = cv2.VideoCapture(CAMERA_INDEX)
        if temp_cap.isOpened():
            recognized_user = scan_for_face(temp_cap, FACE_SCAN_DURATION)
            temp_cap.release()

        # Prompt'u güncelle (kullanıcı adı ile)
        husnu_COMBINED_PROMPT = get_husnu_prompt(recognized_user)

    # Selamlama mesajını hazırla
    greeting = get_greeting_message(recognized_user)
    print(f"\n🎤 Selamlama: {greeting}")

    # Yüz takip thread'ini başlat
    face_thread = threading.Thread(target=face_tracking_thread, daemon=True)
    face_thread.start()
    sleep(1)

    # Başlangıç selamı
    perform_gesture("HELLO")
    text_to_speech_cached(greeting, cache_key=f"greeting_{recognized_user or 'default'}")

    try:
        while system_running:
            user_input = speech_to_text()

            if user_input:
                user_lower = user_input.lower()

                # ============ UYKU MODU ============
                if any(word in user_lower for word in ["uyku modu", "uyku moduna geç", "uyu", "uyuma vakti", "uyku"]):
                    print("😴 Uyku moduna geçiliyor...")
                    text_to_speech("Tamam, uyku moduna geçiyorum. İyi geceler!")
                    perform_gesture("SLEEP", blocking=True)
                    system_running = False
                    break

                # ============ VEDALAŞMA ============
                if any(word in user_lower for word in ["görüşürüz", "hoşça kal", "bye", "güle güle", "çıkış", "kapat"]):
                    print("👋 Vedalaşılıyor...")
                    text_to_speech("Görüşürüz! Kendine iyi bak!")
                    perform_gesture("HELLO", blocking=True)
                    system_running = False
                    break

                # ============ NORMAL İŞLEM ============
                ai_response, status, gesture = process_interaction(user_input)

                print(f"🤖 Hüsnü: {ai_response}")
                print(f"   🎭 Gesture: {gesture}")

                perform_gesture(gesture)
                text_to_speech(ai_response)
                update_memory(user_input, ai_response, status)

    except KeyboardInterrupt:
        print("\n\n👋 Çıkış yapılıyor...")
        system_running = False

    finally:
        system_running = False
        stop_lcd_video()
        sleep(0.5)

        if SERVO_ENABLED:
            move_servo([180, 0, 90])

        pygame.quit()
        cv2.destroyAllWindows()
        print("✓ Sistem kapatıldı")


if __name__ == "__main__":
    main()