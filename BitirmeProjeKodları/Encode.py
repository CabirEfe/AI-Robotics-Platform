import os
import pickle
import cv2
import face_recognition

# ------------------- AYARLAR -------------------
IMAGES_FOLDER = 'Images'
OUTPUT_FILE = 'EncodeFile.p'


# ------------------- ANA KOD -------------------

def find_encodings(images_list, person_ids):
    encode_list = []
    successful_ids = []

    for img, person_id in zip(images_list, person_ids):
        try:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            encodings = face_recognition.face_encodings(img_rgb)

            if len(encodings) > 0:
                encode_list.append(encodings[0])
                successful_ids.append(person_id)
                print(f"  ✓ {person_id} - Yüz bulundu ve kodlandı")
            else:
                print(f"  ⚠ {person_id} - Yüz bulunamadı! (Atlandi)")

        except Exception as e:
            print(f"  ✗ {person_id} - Hata: {e}")

    return encode_list, successful_ids


def main():
    print("=" * 50)
    print("🔐 YÜZ KODLAMA OLUŞTURUCU")
    print("=" * 50)

    if not os.path.exists(IMAGES_FOLDER):
        print(f"\n⚠ '{IMAGES_FOLDER}' klasörü bulunamadı!")
        print(f"  Klasörü oluşturup içine yüz fotoğrafları ekleyin.")
        os.makedirs(IMAGES_FOLDER)
        print(f"  ✓ '{IMAGES_FOLDER}' klasörü oluşturuldu.")
        return

    path_list = os.listdir(IMAGES_FOLDER)
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
    path_list = [p for p in path_list if p.lower().endswith(image_extensions)]

    if len(path_list) == 0:
        print(f"\n⚠ '{IMAGES_FOLDER}' klasöründe resim bulunamadı!")
        print(f"  Desteklenen formatlar: {image_extensions}")
        return

    print(f"\n📁 {len(path_list)} adet resim bulundu:")

    img_list = []
    person_ids = []

    for path in path_list:
        full_path = os.path.join(IMAGES_FOLDER, path)
        img = cv2.imread(full_path)

        if img is not None:
            img_list.append(img)
            person_id = os.path.splitext(path)[0]
            person_ids.append(person_id)
            print(f"  📷 {path} -> {person_id}")
        else:
            print(f"  ⚠ {path} - Yüklenemedi (Atlandi)")

    if len(img_list) == 0:
        print("\n⚠ Hiçbir resim yüklenemedi!")
        return

    print(f"\n🔐 Yüz kodlama başlıyor...")
    encode_list_known, successful_ids = find_encodings(img_list, person_ids)

    if len(encode_list_known) == 0:
        print("\n⚠ Hiçbir yüz kodlanamadı!")
        return

    encode_list_known_with_ids = [encode_list_known, successful_ids]

    with open(OUTPUT_FILE, 'wb') as file:
        pickle.dump(encode_list_known_with_ids, file)

    print(f"\n{'=' * 50}")
    print(f"✓ TAMAMLANDI!")
    print(f"  Toplam {len(successful_ids)} kişi kodlandı:")
    for name in successful_ids:
        print(f"    • {name}")
    print(f"  Dosya: {OUTPUT_FILE}")
    print(f"{'=' * 50}")


if __name__ == "__main__":
    main()