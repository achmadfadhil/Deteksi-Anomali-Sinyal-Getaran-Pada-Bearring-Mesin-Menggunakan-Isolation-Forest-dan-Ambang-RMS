
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest


# Edit dua lokasi ini jika CSV atau model disimpan di folder lain.
FOLDER_SKRIP = Path(__file__).resolve().parent
INPUT_CSV = FOLDER_SKRIP / r"C:\Topsus\Data\Dataset\dataset_ims_test3.csv"
OUTPUT_MODEL = FOLDER_SKRIP / r"C:\Topsus\model\model_isolation_forest_ims_test3.joblib"

FITUR = ["rms", "kurtosis", "crest_factor"]
JUMLAH_LATIH = 100
JUMLAH_KALIBRASI = 100
PERSENTIL_AMBANG = 95


def main():
    # Baca hanya blok acuan agar rekaman uji tetap di luar proses ini.
    jumlah_acuan = JUMLAH_LATIH + JUMLAH_KALIBRASI
    data = pd.read_csv(INPUT_CSV, usecols=["timestamp", *FITUR], nrows=jumlah_acuan)
    waktu = pd.to_datetime(data["timestamp"], errors="raise")
    if len(data) != jumlah_acuan:
        raise ValueError(f"CSV harus memuat minimal {jumlah_acuan} rekaman.")
    if waktu.hasnans or not waktu.is_unique or not waktu.is_monotonic_increasing:
        raise ValueError("Timestamp harus terisi, unik, dan berurutan.")
    nilai_fitur = data[FITUR]
    if not np.isfinite(nilai_fitur.to_numpy(dtype=float)).all():
        raise ValueError("Ketiga fitur harus berisi angka yang valid.")

    data_latih = nilai_fitur.iloc[:JUMLAH_LATIH]
    data_kalibrasi = nilai_fitur.iloc[JUMLAH_LATIH:]

    model = IsolationForest(n_estimators=200, random_state=42)
    model.fit(data_latih)

    # Balik tanda agar skor lebih tinggi berarti lebih menyimpang.
    skor_kalibrasi = -model.score_samples(data_kalibrasi)
    ambang = float(np.percentile(skor_kalibrasi, PERSENTIL_AMBANG))

    OUTPUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": model,
        "fitur": FITUR,
        "ambang": ambang,
        "persentil_ambang": PERSENTIL_AMBANG,
        "jumlah_latih": JUMLAH_LATIH,
        "jumlah_kalibrasi": JUMLAH_KALIBRASI,
        "akhir_kalibrasi": waktu.iloc[-1].isoformat(),
        "versi_sklearn": sklearn.__version__,
    }, OUTPUT_MODEL)

    print(f"Latih: {len(data_latih)} rekaman | Kalibrasi: {len(data_kalibrasi)} rekaman")
    print(f"Ambang anomali (P{PERSENTIL_AMBANG}): {ambang:.8f}")
    print(f"Model tersimpan di {OUTPUT_MODEL}")


if __name__ == "__main__":
    main()
