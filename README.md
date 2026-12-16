# Ev Fiyatı Tahmini Projesi

## Projenin Amacı

Bu projede makine öğrenmesi kullanarak ev fiyatlarını
tahmin etmeyi amaçladım.

Üç farklı regresyon modelini aynı veri seti üzerinde
eğiterek sonuçlarını karşılaştırdım.

## Kullanılan Veri Seti

California Housing veri setini kullandım.

Veri setinde 20.640 kayıt bulunmaktadır.

Veri seti bağlantısı:
https://www.dcc.fc.up.pt/~ltorgo/Regression/cal_housing.html

## Kullanılan Modeller

1. Linear Regression
2. Ridge Regression
3. Random Forest Regression

## Model Sonuçları

| Model | MAE | RMSE | R2 |
|---|---|---|---|
| Linear Regression | 0.5332 | 0.7456 | 0.5758 |
| Ridge Regression | 0.5332 | 0.7455 | 0.5759 |
| Random Forest | 0.3275 | 0.5053 | 0.8051 |

## Sonuç

Üç model arasında en başarılı sonucu Random Forest
modelinden elde ettim.

Random Forest modelinin R2 değeri yaklaşık 0.8051 çıktı.

## Projenin Sınırlılıkları

1. Veri seti yalnızca California bölgesine aittir.
2. Veri setindeki bilgiler güncel ev fiyatlarını yansıtmayabilir.
3. Evlerin tüm özellikleri veri setinde bulunmamaktadır.

## Çalıştırma

1. Google Colab uygulamasını açın.
2. Ev_Fiyat_Tahmini (1).ipynb dosyasını yükleyin.
3. Kod hücrelerini sırayla çalıştırın.
4. Sonuçları outputs klasöründe inceleyin.
5.
