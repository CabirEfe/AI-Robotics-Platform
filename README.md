# AI-Robotics-Platform
🤖 Yapay Zeka Destekli İnteraktif Robotik Platformu

<p align="merkez">
 <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
 <img src="https://img.shields.io/badge/OpenCV-27338e?style=for-the-badge&logo=OpenCV&logoColor=white"/>
 <img src="https://img.shields.io/badge/YOLO-00FFFF?style=for-the-badge&logo=yolo&logoColor=black"/>
 <img src="https://img.shields.io/badge/Status-Completed-success?style=for-the-badge"/>
</p>
📌 Genel Bakış

Gelişmiş Bilgisayar Görüşü yetenekleriyle gömülü, donanım-yazılım entegre robotik platform, etkileşimli bir yapay zeka asistanı olarak hizmet vermek üzere tasarlanmıştır. Sistem, gerçek zamanlı yüz takibi, el hareketi kontrolü ve çoklu nesne algılama yöntemlerini birleştirerek %88'e kadar tespit doğruluğu sağlıyor.


✨ Özellikler


👤 Gerçek Zamanlı Yüz Takibi — İnsan yüzlerini sürekli tespit eder ve takip eder
🖐️ El Jesti Kontrolü — Robotu kamera aracılığıyla el hareketleriyle kontrol eder
🔍 Çoklu Nesne Tespiti — Birden fazla nesneyi aynı anda %88'e kadar doğrulukla tanımlar ve sınıflandırır
🌍 "Ne görüyorsun?" Özellik — Robot, çevresindeki çevreyi otonom olarak analiz eder, yorumlar ve tanımlar
🧠 Vizyon tabanlı yapay zeka çıkarımı — Robotik kontrolleri gerçek zamanlı yapay zeka karar verme ile birleştirir



🛠️ Teknoloji Yığını

BileşenTeknolojiProgramlama DiliPythonBilgisayar GörüşüOpenCVNesne TespitiYOLODonanım EntegrasyonuRaspberry Pi / Arduino


🏗️ Sistem Mimarisi

Camera Input
      │
      ▼
Computer Vision Pipeline
  ├── Face Tracking (OpenCV)
  ├── Gesture Recognition (OpenCV)
  └── Object Detection (YOLO)
      │
      ▼
AI Decision Engine
("What Do You See?" / Commands)
      │
      ▼
Robot Hardware Control
(Motors / Servos / Outputs)


🚀 Başlamak

Ön Koşullar

Bashpip install opencv-python
pip install ultralytics
pip install numpy

Koş

Bashpython main.py


📂 Proje Yapısı

AI-Robotics-Platform/
├── main.py                  # Entry point
├── face_tracker.py          # Face tracking module
├── gesture_controller.py    # Hand gesture recognition
├── object_detector.py       # YOLO object detection
├── what_do_you_see.py       # Environment description feature
├── robot_controller.py      # Hardware control interface
└── README.md


📅 Zaman çizelgesi


2026 yılında kişisel yapay zeka ve robotik araştırmalarının bir parçası olarak geliştirilmiştir.




👤 Yazar

Cabir Efe


GitHub: @CabirEfe
LinkedIn: cabir-efe
E-posta: tr22cabirefe@gmail.com
