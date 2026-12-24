# EV FIYATI TAHMINI PROJESI

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 1. FONKSIYON: Modelin basarisini hesaplar
def model_basarisini_hesapla(gercek, tahmin):
    mae = mean_absolute_error(gercek, tahmin)
    rmse = np.sqrt(mean_squared_error(gercek, tahmin))
    r2 = r2_score(gercek, tahmin)

    return mae, rmse, r2


# 2. FONKSIYON: Sonuclari ekrana yazdirir
def sonuclari_goster(model_adi, mae, rmse, r2):
    print("\nModel:", model_adi)
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2:", round(r2, 4))


# Cikti dosyalari icin klasor olustur
os.makedirs("outputs", exist_ok=True)


# 1. VERI SETINI YUKLE

veri = fetch_california_housing(as_frame=True)

df = veri.frame

print("EV FIYATI VERI SETI")
print(df.head())

print("\nToplam veri sayisi:", len(df))


# 2. VERILERI EGITIM VE TEST OLARAK AYIR

X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# 3. YAPAY ZEKA MODELLERINI OLUSTUR

modeller = {
    "Linear Regression": LinearRegression(),

    "Ridge": Ridge(alpha=1.0),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
}


# 4. MODELLERI EGIT VE SONUCLARI HESAPLA

sonuclar = []

for isim, model in modeller.items():

    model.fit(X_train, y_train)

    tahmin = model.predict(X_test)

    mae, rmse, r2 = model_basarisini_hesapla(
        y_test, tahmin
    )

    sonuclari_goster(isim, mae, rmse, r2)

    sonuclar.append({
        "Model": isim,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })


# 5. MODEL KARSILASTIRMA TABLOSU

sonuc_tablosu = pd.DataFrame(sonuclar)

print("\nMODEL KARSILASTIRMA SONUCLARI")
print(sonuc_tablosu)

sonuc_tablosu.to_csv(
    "outputs/model_karsilastirma.csv",
    index=False
)


# 6. RANDOM FOREST TAHMINLERI

rf_model = modeller["Random Forest"]

rf_tahminler = rf_model.predict(X_test)


# 7. GERCEK VE TAHMIN GRAFIGI

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    rf_tahminler,
    alpha=0.3,
    color="blue"
)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red",
    linestyle="--"
)

plt.xlabel("Gercek Ev Fiyatlari")
plt.ylabel("Tahmin Edilen Ev Fiyatlari")
plt.title("Random Forest - Gercek ve Tahmin Karsilastirmasi")

plt.grid(True)
plt.savefig(
    "outputs/gercek_tahmin_grafigi.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# EN ONEMLI 5 OZELLIK

ozellikler = pd.DataFrame({
    "Ozellik": X_train.columns,
    "Onem": rf_model.feature_importances_
})

ozellikler = ozellikler.sort_values(
    by="Onem",
    ascending=False
)

ilk_bes = ozellikler.head(5)

print("\nEN ONEMLI 5 OZELLIK")
print(ilk_bes)

ilk_bes.to_csv(
    "outputs/en_onemli_5_ozellik.csv",
    index=False
)


# OZELLIK ONEM GRAFIGI

plt.figure(figsize=(9, 5))

plt.barh(
    ilk_bes["Ozellik"],
    ilk_bes["Onem"],
    color="purple"
)

plt.xlabel("Onem Derecesi")
plt.ylabel("Ozellikler")
plt.title("Ev Fiyati Tahmininde En Onemli 5 Ozellik")

plt.gca().invert_yaxis()
plt.tight_layout()

plt.savefig(
    "outputs/ozellik_onem_grafigi.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nProje basariyla tamamlandi!")
print("Sonuclar outputs klasorune kaydedildi.")
