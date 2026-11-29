
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Ubah lokasi ini jika file berada di folder lain.
FOLDER_SKRIP = Path(__file__).resolve().parent
INPUT_CSV = FOLDER_SKRIP / r"C:\Topsus\Data\Dataset\dataset_ims_test3.csv"
INPUT_MODEL = FOLDER_SKRIP / r"C:\Topsus\model\model_isolation_forest_ims_test3.joblib"
OUTPUT_FOLDER = FOLDER_SKRIP / r"C:\Topsus\Hasil\hasil_uji_ims_test3"

REKAMAN_BERTURUT = 3
JEDA_MAKS_MENIT = 15


def main():
    paket = joblib.load(INPUT_MODEL)
    data = pd.read_csv(INPUT_CSV)
    waktu = pd.to_datetime(data["timestamp"], errors="raise")
    awal_uji = paket["jumlah_latih"] + paket["jumlah_kalibrasi"]
    if len(data) <= awal_uji:
        raise ValueError("CSV belum memuat rekaman uji.")
    if waktu.hasnans or not waktu.is_unique or not waktu.is_monotonic_increasing:
        raise ValueError("Timestamp harus lengkap, unik, dan berurutan.")
    if waktu.iloc[awal_uji - 1] != pd.Timestamp(paket["akhir_kalibrasi"]):
        raise ValueError("Timestamp akhir kalibrasi CSV berbeda dari metadata model.")

    uji = data.iloc[awal_uji:].copy().reset_index(drop=True)
    uji.insert(0, "nomor_rekaman", np.arange(awal_uji + 1, len(data) + 1))
    uji["timestamp"] = waktu.iloc[awal_uji:].to_numpy()
    uji["jam_sejak_awal"] = (uji["timestamp"] - waktu.iloc[0]).dt.total_seconds() / 3600
    fitur = uji[paket["fitur"]]
    if not np.isfinite(fitur.to_numpy(dtype=float)).all():
        raise ValueError("Semua fitur uji harus berisi angka yang valid.")

    ambang = paket["ambang"]
    uji["skor_anomali"] = -paket["model"].score_samples(fitur)
    uji["di_atas_ambang"] = uji["skor_anomali"] > ambang
    jeda = uji["timestamp"].diff().dt.total_seconds() / 60

    # Konfirmasi pada rekaman ketiga. Reset saat skor turun atau rekaman terputus.
    hitung = 0
    nomor_episode = 0
    episode = []
    for di_atas, menit in zip(uji["di_atas_ambang"], jeda):
        if not di_atas or menit > JEDA_MAKS_MENIT:
            hitung = 0
        if di_atas:
            hitung += 1
        if hitung == REKAMAN_BERTURUT:
            nomor_episode += 1
        episode.append(nomor_episode if hitung >= REKAMAN_BERTURUT else 0)
    uji["episode_alarm"] = episode
    uji["alarm_aktif"] = uji["episode_alarm"] > 0

    aktif = uji.loc[uji["alarm_aktif"]]
    ringkasan = aktif.groupby("episode_alarm").agg(
        rekaman_alarm_pertama=("nomor_rekaman", "first"),
        rekaman_alarm_terakhir=("nomor_rekaman", "last"),
        waktu_alarm_pertama=("timestamp", "first"),
        waktu_alarm_terakhir=("timestamp", "last"),
        jumlah_rekaman_aktif=("nomor_rekaman", "size"),
        awal_alarm_jam=("jam_sejak_awal", "first"),
        akhir_alarm_jam=("jam_sejak_awal", "last"),
    )
    akhir_uji = waktu.iloc[-1]
    ringkasan["durasi_teramati_jam"] = (
        ringkasan["waktu_alarm_terakhir"] - ringkasan["waktu_alarm_pertama"]
    ).dt.total_seconds() / 3600
    ringkasan["waktu_dari_awal_alarm_ke_rekaman_terakhir_jam"] = (
        akhir_uji - ringkasan["waktu_alarm_pertama"]
    ).dt.total_seconds() / 3600

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    uji.to_csv(OUTPUT_FOLDER / "skor_uji_ims_test3.csv", index=False, encoding="utf-8-sig")
    ringkasan.to_csv(OUTPUT_FOLDER / "episode_alarm_ims_test3.csv", encoding="utf-8-sig")
    plot_hasil(uji, ringkasan, ambang)
    print(f"Diuji: {len(uji)} rekaman | Di atas ambang: {uji['di_atas_ambang'].sum()}")
    print(f"Episode alarm: {len(ringkasan)} | Rekaman alarm aktif: {len(aktif)}")
    if not ringkasan.empty:
        print(ringkasan.drop(columns=["awal_alarm_jam", "akhir_alarm_jam"]).to_string())
    print(f"Hasil tersimpan di {OUTPUT_FOLDER}")


def plot_hasil(uji, ringkasan, ambang):
    jam = uji["jam_sejak_awal"]
    fig, (ax, band) = plt.subplots(
        2, 1, sharex=True, figsize=(10, 4.9),
        gridspec_kw={"height_ratios": [5, 1]}, layout="constrained",
    )
    fig.suptitle("Uji Isolation Forest · NASA IMS Test 2, Bearing 1", fontweight="bold")
    # Pecah garis skor agar grafik tidak menyambung melewati jeda.
    kelompok = (uji["timestamp"].diff().dt.total_seconds() > JEDA_MAKS_MENIT * 60).cumsum()
    for index, data in uji.groupby(kelompok):
        ax.plot(data["jam_sejak_awal"], data["skor_anomali"], color="#176781",
                marker=".", markersize=2.5, linewidth=1, label="Skor anomali" if index == 0 else None)
    ax.axhline(ambang, color="#996127", linestyle="--", linewidth=1.2,
               label=f"Ambang {ambang:.5f}")
    band.hlines(0, jam.iloc[0], jam.iloc[-1], color="#e4eaf0", linewidth=6)
    for item in ringkasan.itertuples():
        band.plot([item.awal_alarm_jam, item.akhir_alarm_jam], [0, 0],
                  color="#b34e32", linewidth=7, solid_capstyle="butt")
        band.scatter(item.awal_alarm_jam, 0, color="#b34e32", s=19, zorder=3)
    if not ringkasan.empty:
        pertama = ringkasan.iloc[0]
        awal = pertama["awal_alarm_jam"]
        ax.axvline(awal, color="#b34e32", linewidth=1, alpha=0.85,
                   label=f"Alarm pertama (jam ke-{awal:.2f})")
    ax.set_ylabel("Skor anomali")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="best", frameon=False)
    band.set_yticks([0], ["Alarm aktif"])
    band.set_ylim(-0.5, 0.5)
    band.tick_params(axis="y", length=0)
    band.set_xlabel("Jam sejak rekaman pertama")
    for panel in (ax, band):
        panel.spines[["top", "right"]].set_visible(False)
    band.spines["left"].set_visible(False)
    fig.savefig(OUTPUT_FOLDER / "grafik_uji_ims_test3.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
