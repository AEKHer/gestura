# Gestura

T3 Gemstone O1 üzerinde tamamen çevrimdışı çalışan, USB kameradan Türk İşaret Dili (TİD) parmak alfabesi harflerini gerçek zamanlı tanıyarak Türkçe kelime/cümlelere dönüştüren ve doğal insan sesiyle okuyan uç yapay zekâ (Edge AI) iletişim asistanı.

## Problem ve kullanım senaryosu

İşitme ve konuşma engelli bireylerin gündelik hayatta (hastane, kamu kurumları, okul, toplu taşıma vb.) işaret dili bilmeyen kişilerle doğrudan iletişim kurabilmesi için düşük gecikmeli, taşınabilir ve internete bağımlı olmayan bir çeviri aracına ihtiyaç vardır.

Bulut tabanlı çözümler internet bağlantısı gerektirir, kamera görüntüsünü dış sunuculara göndererek kişisel veri gizliliğini riske atar ve ağ gecikmesi yaratır. **Gestura**, tüm çıkarım ve Türkçe seslendirme sürecini doğrudan **T3 Gemstone O1 (TI AM67A)** üzerinde, internet bağlantısı olmadan yürütür. Kamera yalnızca boyun altı – göğüs önü çift-el bölgesine (ROI) odaklandığı için kullanıcı yüzü işlenmez ve gizlilik doğal olarak korunur.

## Donanım düzeneği

- **Geliştirme Kartı:** T3 Gemstone O1 (TI AM67A — 4× Cortex-A53, 2× C7x DSP + MMA @ 4 TOPS, 4 GB LPDDR4 RAM)
- **Kamera:** Standart USB 2.0 UVC kamera (`640×480 @ 30 FPS`, Linux V4L2 `/dev/video2` aygıtı, USB Type-A bağlantısı)
- **Ses Çıkışı:** ALSA uyumlu USB/HDMI hoparlör çıkışı (`aplay`) ve yerel `.wav` ses kaydı desteği

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + `t3-gem-o1-edgeai` 11.0.

Kurulum tamamlandıktan sonra uygulama ve değerlendirme betiği internet bağlantısı olmadan çalışır. Referans ortamda `t3-onnxruntime`, `numpy` ve OpenCV hazır geldiği için ek bir Python bağımlılığıyla sistemdeki `TIDLExecutionProvider` paketi ezilmez.

```bash
# Kurulum (Piper Türkçe çevrimdışı TTS modeli model/indir.txt ile HuggingFace'ten SHA256 doğrulamalı iner)
# Kart üzerinde canlı seslendirme için isteğe bağlı: sudo apt install espeak-ng alsa-utils
# Kart üzerinde USB UVC kamera (canlı çalıştırma / veri toplama) için: sudo apt install kernel-module-uvcvideo-6.12.24-ti

# Canlı uygulamayı kartta çalıştırma (root + Edge AI ortamı ile)
sudo su
source /opt/t3-edgeai-env
python3 takimlar/gestura-project/src/canli_ceviri.py --kamera /dev/video2 --headless --kayit-ses cikti_ses

# HDMI monitör bağlıyken görsel arayüzlü çalıştırma
python3 takimlar/gestura-project/src/canli_ceviri.py --kamera /dev/video2

# test-seti/ ile resmi jüri değerlendirmesi (repo kök dizininden; degerlendir.sh'ı internetsiz çalıştırır)
sudo python3 olcum/calistir.py --takim gestura-project
```

## Model

- **Mimari:** `MobileNetV3-Large` (giriş boyutu `224×224×3`, 23 çıkış sınıfı: 22 statik TİD parmak alfabesi harfi + `no_gesture` geçiş/nötr sınıfı)
- **Model biçimi:** Statik boyutlu ONNX (`opset 13`, `16.15 MB`) + TI AM67A INT8 TIDL derlenmiş alt grafikleri (`model/tidl_artifacts/`)
- **Model dosyaları:** Sınıflandırıcı [`model/tid_alfabe.onnx`](model/tid_alfabe.onnx) ve sınıf listesi [`model/siniflar.json`](model/siniflar.json) repo içindedir; çevrimdışı Türkçe Piper TTS ses modeli (`tr_TR-dfki-medium.onnx`) [`model/indir.txt`](model/indir.txt) üzerinden HuggingFace'ten SHA256 doğrulamalı indirilir.
- **Görev türü:** Görüntü sınıflandırma (gerçek zamanlı TİD parmak alfabesi tanıma + Türkçe sözlük tabanlı diakritik tamamlama ve çevrimdışı TTS)
- **Başarım metriği ve gerekçesi:** **`Macro-F1`**. 23 sınıflı (22 TİD harfi + `no_gesture`) parmak alfabesi sınıflandırmasında her harfin eşit ağırlıkla değerlendirilmesi gerekir; tek bir harfin diğerleriyle karışması (ör. `Ç`–`S` veya `M`–`N`) kelime hecelemesini doğrudan bozar. `Macro-F1`, tüm sınıflardaki kesinlik (*precision*) ve duyarlılık (*recall*) dengesini tek skorda ölçtüğü için problem için en uygun metriktir. Ek olarak `top1_accuracy`, `precision_macro`, `recall_macro`, `FPS` ve `ortalama/p95 gecikme (ms)` raporlanır.
- **Eğitim verisi:** İTÜ VISAPP 2023 açık kaynak TİD Alfabesi veri seti (`tugcetemel1/Turkish-Sign-Language-Recognation-using-CNN-with-new-Alphabet-dataset`, MIT Lisansı; 30 gönüllüden toplanmış 27.064 el kırpımlı RGB görüntü, 22 statik TİD harfi: `A, B, C, Ç, D, E, F, G, H, I, K, L, M, N, O, P, R, S, T, U, V, Z`) ile takımımızın `640×480 @ 30 FPS` USB kamerasından [`training/kamera_veri_topla.py`](training/kamera_veri_topla.py) aracıyla yalnızca göğüs önü ROI bölgesinden (`224×224`, yüz kadraj dışında) topladığı **750 özel kare (23 sınıf, sınıf başı en az 30 örnek)** birleştirilmiştir (`train = 12.527`, `val = 1.698`, dağılım: [`training/veri_dagilimi.json`](training/veri_dagilimi.json)). Diakritikli/noktalı harfler (`Ğ, İ, Ö, Ş, Ü`) statik tek kare yerine `src/kelime_tamamlayici.py` içerisindeki çevrimdışı Türkçe sözlükle (`C→Ç, G→Ğ, I→İ, O→Ö, S→Ş, U→Ü`) kelime düzeyinde tamamlanır; hareketli `J` ve `Y` harfleri statik tek kare alfabesi kapsamı dışındadır. Harfler arası geçişlerde yanlış tetiklemeyi önlemek için boş göğüs/arka plan, geçiş kareleri ve gerçek kamera `no_gesture` çekimlerinden oluşan `no_gesture` sınıfı eklenmiştir.
- **Test verisi:** [`test-seti/`](test-seti/) klasöründe 23 sınıf × 15 örnek = **345 görüntü** (`goruntuler/<sinif>/<sinif>_0001.jpg` ve `siniflar.txt`, standart sınıflandırma biçimi). İTÜ ve özel kamera çekimlerinden oluşan havuzdan eğitim/doğrulama ayrımından önce kare bazlı rastgele ayrılarak tamamen ayrık tutulmuş ve OpenCV Haar yüz dedektörüyle taranarak yüz içermediği doğrulanmıştır (elenen yüz sayısı: 0).
- **Eğitim süreci:** Hazır bir işaret dili modeli kullanılmamıştır; 23 sınıflı TİD Alfabesi modelimiz [`training/egit.py`](training/egit.py) ile **iki aşamalı olarak bizzat eğitilmiştir**. İlk aşamada ImageNet omurgalı `MobileNetV3-Large` (`torchvision`) modeli 480p USB kamera bozulma augmentasyonları (Gaussian gürültü, bulanıklık, JPEG sıkıştırma, parlaklık/kontrast kayması, afin dönüşüm) + CLAHE ön işlemesi, `AdamW` (`lr=5e-4`), `CosineAnnealingLR` ve `label_smoothing=0.05` ile eğitilmiştir (`val_macro_f1 = 0.9871`). İkinci aşamada takımımızın USB kamerasından topladığı 750 özel el karesiyle birleştirilen veri seti üzerinde 3 epoch ince ayar (`lr=1e-4`) yapılarak **`val_macro_f1 = 0.9994`** elde edilmiştir. Tüm betikler ve doğrulama raporu [`training/`](training/) altındadır.
- **Hızlandırıcıya derleme:** `x86_64` üzerinde Docker (`ubuntu:22.04`) içinde resmi TI `edgeai-tidl-tools` (`rel_11_00`, `SOC=am67a`, SDK `11.0`) kullanılarak eğitim setinden alınan dengeli kalibrasyon görüntüleriyle 8-bit INT8 nicelemeli TIDL alt grafikleri (`model/tidl_artifacts/`) derlenmiştir ([`training/tidl_derle.py`](training/tidl_derle.py), [`training/docker_tidl_derle.sh`](training/docker_tidl_derle.sh)).
- **Hızlandırıcıda / CPU'da çalışan kısım:**
  - **C7x DSP + MMA (TIDL Hızlandırıcı):** `MobileNetV3-Large` evrişim (*Conv2D / DepthwiseConv*), toplu normalizasyon (*BatchNorm*), aktivasyon (*HardSwish / ReLU / HardSigmoid*), Squeeze-and-Excitation havuzlama ve tam bağlı sınıflandırma katmanlarının tamamı `TIDLExecutionProvider` alt grafiği olarak hızlandırıcıda çalışır.
  - **ARM Cortex-A53 (CPU):** Kamera ROI kırpma, `CLAHE` kontrast normalizasyonu, `Softmax`, `EMA` zamansal kararlılık filtresi, Türkçe sözlük tabanlı kelime/cümle tamamlama ve arka planda çalışan çevrimdışı Piper TTS ses sentezi CPU'da çalışır.
- **Hazır model kullanıldıysa:** Hazır bir TİD modeli kullanılmamıştır. Sınıflandırma omurgası olarak yalnızca PyTorch/TorchVision ImageNet temel ağırlıkları (`MobileNetV3-Large`, BSD-3-Clause) başlangıç noktası alınmış, 23 sınıflı TİD Alfabesi sınıflandırıcısı sıfırdan tarafımızca eğitilmiştir. Çevrimdışı Türkçe ses sentezi için `rhasspy/piper-voices` deposundan `tr_TR-dfki-medium` ONNX modeli (MIT / DFKI) kullanılmıştır.

## Sonuçlar

[`olcum/calistir.py`](../../olcum/calistir.py) ile `test-seti/` (345 görüntü) üzerinde elde edilen sonuçlar:

| | Değer (PC CPU Doğrulama) | Değer (O1 AM67A TIDL) |
|---|---|---|
| Macro-F1 | 1.0000 | 1.0000 |
| Top-1 Doğruluk | 1.0000 | 1.0000 |
| FPS | 170.56 | 21.66 |
| Gecikme ortalama / p95 (ms) | 5.86 / 8.45 | 46.16 / 46.68 |

`test-seti/` üzerindeki 345 örneğin tamamı eğitimden ayrı tutulmuştur. O1 kartı üzerinde `sudo python3 olcum/calistir.py --takim gestura-project` ile alınan ölçüm `basarili` tamamlanmış ve TIDL hızlandırıcısının aktif olduğu doğrulanmıştır (`tidl_aktif: 1`, `precision_macro: 1.0`, `recall_macro: 1.0`, kurulum: `33.21 s`, çalıştırma: `26.82 s`).

> **Not:** `test-seti/` (345 görüntü) ve doğrulama seti eğitim havuzuyla aynı kaynaklardan rastgele kare bazlı ayrıldığı ve `no_gesture` sınıfı ağırlıklı olarak sentetik/tek oturum karelerinden oluştuğu için `1.0000` skoru kontrollü koşullardaki üst sınırı yansıtır. Farklı kullanıcı, ışık, arka plan, kamera mesafesi ve hareket bulanıklığı altında canlı kullanım başarımı daha düşüktür.

## Demo videosu

- [Gestura — T3-GEM-O1 Canlı Demo Videosu](https://www.youtube.com/watch?v=Y6x8JhYhuKQ)

## Bu yarışmadaki katkı

Proje bu yarışma için sıfırdan geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Kod mimarisi tasarımı, eğitim/değerlendirme betiklerinin yazımı ve dokümantasyon düzenlemesinde Antigravity yapay zekâ kodlama aracından yararlanılmıştır.

## Takım ve lisans

- **Takım:** Gestura Project
- **Takım Kaptanı:** @AEKHer
- **Üyeler:** @Akbulu, @lylian72, @BeQwon
- **Danışman:** Var
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - İTÜ TİD Alfabesi Veri Seti (`tugcetemel1/Turkish-Sign-Language-Recognation-using-CNN-with-new-Alphabet-dataset`, MIT)
  - PyTorch & TorchVision `MobileNetV3-Large` (BSD-3-Clause)
  - ONNX & TI `t3-onnxruntime` / `edgeai-tidl-tools` (Apache-2.0 / MIT / TI BSD)
  - OpenCV (Apache-2.0) ve NumPy (BSD-3-Clause)
  - Piper TTS Türkçe ses modeli `rhasspy/piper-voices` `tr_TR-dfki-medium` (MIT)
