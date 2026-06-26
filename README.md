# AirPinch

El hareketleriyle ses, ekran parlaklığı ve ekran görüntüsü kontrolü. OpenCV + MediaPipe Hand Landmarker kullanır.

![how to work](how%20to%20work.gif)

## Özellikler

- **Ses**: başparmak ile işaret parmağı arasındaki mesafe ses seviyesini ayarlar
- **Parlaklık**: başparmak ile orta parmak arasındaki mesafe ekran parlaklığını ayarlar
- **Ekran görüntüsü**: 5 parmak ucu birleşince `screenshots/` klasörüne kaydedilir
- **Kilit**: yüzük veya serçe parmak açıkken ayar yapılmaz (yanlışlıkla tetiklenmeyi önler)
- Sadece tek bir el (varsayılan: sol el, bkz. `main.py` içindeki `TARGET_HAND`) kontrolleri sürer; diğer el yok sayılır

## Kurulum

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

`models/hand_landmarker.task` dosyası Google'ın resmi MediaPipe model deposundan indirilmelidir.

## Çalıştırma

```
.venv\Scripts\python.exe main.py
```

Çıkmak için `q` tuşuna bas.
