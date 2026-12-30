# GNSS Konum Belirleme Sistemlerinde Makine Öğrenmesi Tabanlı Hata Tahmini ve Adaptif Stokastik Ağırlıklandırma Simülatörü

Bu proje,  GNSS (Küresel Navigasyon Uydu Sistemleri) konum belirleme simülasyon ve deney ortamıdır.

Uygulama, **Python** ve **Streamlit** kullanılarak geliştirilmiş olup geleneksel konum belirleme algoritmaları (**LS**, **WLS**) ile makine öğrenmesi destekli adaptif yöntemleri (**Karar Ağacı** ve **MLP**) kontrollü bir simülasyon ortamında karşılaştırmayı sağlar.

## Özellikler

* **Kontrollü GNSS Simülasyonu:** Uydu sayısı, uydu geometrisi (iyi / elverişsiz), ölçüm gürültüsü, çoklu yol (multipath) seviyesi, toplam simülasyon epoch sayısı ve eğitim/test oranı kullanıcı tarafından ayarlanabilir.

* **Dinamik Model Seçimi ve Raporlama:** Performans tablosu, grafikler ve istatistiksel testler yalnızca kullanıcının seçtiği modellere göre üretilir.

* **Koşullu Hiperparametre Panelleri:** Karar Ağacı (DT) veya Yapay Sinir Ağı (MLP) seçildiğinde yalnızca ilgili modele ait hiperparametre ayarları arayüzde açılır.

* **Kapsamlı Performans ve Süre Ölçümleri:** Yatay RMSE, Düşey RMSE, 3B RMSE, 3B MAE, 3B P95 hata metriklerinin yanı sıra **eğitim süresi** ve **hesaplama süresi** (epoch bazlı milisaniye ve toplam saniye) raporlanır.

* **Canlı Epoch Akışı ve Logları (MLP):** `partial_fit` ile epoch bazlı eğitim yapılır; eğitim sırasında canlı ilerleme ve doğrulama metrikleri gösterilir. Tüm epoch logları ve RMSE eğrileri ayrı bir sekmede incelenebilir.

* **Simülasyon Epoch Logları ve Süre Grafikleri:** Seçili modeller için test epoch'larındaki iterasyon sayısı, ENU konumu, saat hatası, residual, ağırlık sınırları ve çözüm süreleri (çizgi grafik, histogram ve kümülatif süre) görüntülenip CSV olarak indirilebilir.

* **Uydu Geometrisi Görselleştirmesi:** Seçilen test epoch'u için $C/N_0$ renklendirmeli **Skyplot (polar gökyüzü haritası)** ve **3B uydu-alıcı geometrisi** sunulur.

* **Karar Ağacı Görselleştirmesi:** Hata tahmin (bias) ve varyans tahmin (ağırlık) ağaçları `plot_tree` ile incelenebilir.

* **Matematiksel Formüller Sekmesi:** Uygulamada kullanılan GNSS ölçüm denklemleri, LS/WLS çözümleri, stokastik ağırlık modelleri ve metrikler LaTeX biçiminde sunulur.

* **İstatistiksel Karşılaştırma:** Seçili iki model arasında **Wilcoxon İşaretli Sıralar Testi** uygulanarak performans farkının istatistiksel anlamlılığı ($p < 0.05$) değerlendirilir.

* **Tema Uyumlu Arayüz:** Açık ve karanlık modda okunabilir en iyi değer vurgusu ve kaynakça footer'ı içerir.

## Proje Yapısı

```
.
├── app.py              # Streamlit simülasyon ve görselleştirme uygulaması
├── requirements.txt    # Gerekli Python kütüphaneleri
└── README.md           # Proje dokümantasyonu

```

## Kurulum

1. Depoyu veya proje dosyalarını bilgisayarınıza indirin ve proje klasörüne gidin:

   ```
   cd proje-klasoru
   
   ```

2. (Önerilir) Sanal ortam oluşturun ve etkinleştirin:

   ```
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   
   ```

3. Gerekli bağımlılıkları yükleyin:

   ```
   pip install -r requirements.txt
   
   ```

## Çalıştırma

Uygulamayı başlatmak için terminalde aşağıdaki komutu çalıştırın:

```
streamlit run app.py

```

Komut çalıştırıldıktan sonra tarayıcınızda varsayılan olarak `http://localhost:8501` adresinde arayüz açılacaktır.

## Kullanım Adımları

1. Sol paneldeki **1. Simülasyon Senaryosu** bölümünden uydu sayısı, gürültü, multipath, geometri ve epoch sayısını belirleyin.

2. **2. Çalıştırılacak Modeller** listesinden karşılaştırmak istediğiniz modelleri seçin:

   * `LS (Eşit Ağırlıklı)`

   * `WLS (Yükseklik Açısı)`

   * `WLS (C/N₀)`

   * `ML-Correction (DT)`

   * `ML-Weighting (DT)`

   * `Hybrid ML-WLS (DT)`

   * `Hybrid ML-WLS (MLP - Epoch)`

3. ML modeli seçtiyseniz açılan panelden hiperparametreleri (ör. `max_depth`, `min_samples_leaf`, `epoch` sayısı, öğrenme oranı) ayarlayın.

4. **Simülasyonu Başlat** butonuna tıklayın ve sonuçları sekmeler üzerinden inceleyin.

## Matematiksel Özet

Sözde mesafe (pseudorange) ölçüm modeli:

$$
\rho_i = r_i + c(\delta t_r - \delta t_i) + I_i + T_i + M_i + \epsilon_i
$$

Hibrit ML-WLS konum çözümü:

$$
\Delta \mathbf{x}_{\text{hibrit}} = (\mathbf{H}^T \mathbf{W}_{\text{ML}} \mathbf{H})^{-1} \mathbf{H}^T \mathbf{W}_{\text{ML}} \mathbf{y}_{\text{düzeltilmiş}}
$$

* **Hata düzeltme modeli:** $\hat{e}_i = f(\mathbf{X}_i) \Rightarrow \rho_i^{\text{düzeltilmiş}} = \rho_i - \hat{e}_i$

* **Varyans tahmin modeli:** $\hat{\sigma}_i^2 = g(\mathbf{X}_i) \Rightarrow w_i^{(\text{ML})} = \frac{1}{\max(\hat{\sigma}_i^2, \epsilon)}$

## Kaynakça

1. Parvazi, K., Farzaneh, S., & Safari, A. (2023). The mathematical weighting of GNSS observations based on different types of receivers/antennas and environmental conditions. *Geodesy and Geodynamics*, 14(5), 521–540. https://doi.org/10.1016/j.geog.2023.04.001

2. Mohanty, A., & Gao, G. (2024). A survey of machine learning techniques for improving Global Navigation Satellite Systems. *EURASIP Journal on Advances in Signal Processing*, 2024, 73. https://doi.org/10.1186/s13634-024-01167-7

3. Xu, P., Zhang, G., Yang, B., & Hsu, L.-T. (2023). PositionNet: CNN-based GNSS positioning in urban areas with residual maps. *Applied Soft Computing*, 148, 110882. https://doi.org/10.1016/j.asoc.2023.110882

4. Prochniewicz, D., Wezka, K., & Kozuchowska, J. (2021). Empirical Stochastic Model of Multi-GNSS Measurements. *Sensors*, 21(13), 4566. https://doi.org/10.3390/s21134566

5. Qi, X., Xu, B., Wang, Z., et al. (2024). Random forest-based multipath parameter estimation. *GPS Solutions*, 28, 126. https://doi.org/10.1007/s10291-024-01667-x

6. Yin, J., Li, W., Fan, R., Yuan, Y., Zhao, Z., Xu, D., Yang, Z., & Shen, F. (2026). Residual-Guided Hybrid Stochastic Modeling: A Two-Stage Learning Framework for Urban GNSS Positioning Enhancement. *Sensors*, 26(17), 5622. https://doi.org/10.3390/s26175622

7. Zhang, H., Shen, S., Li, L., Zhang, J., Li, H., Liu, D., Li, Z., Zhang, Z., & Wang, X. (2026). Deep Learning-Driven Adaptive-Weight Kalman Filtering for Low-Cost GNSS in Challenging Environments. *Sensors*, 26(9), 2694. https://doi.org/10.3390/s26092694