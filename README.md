# Deteksi Anomali pada sinyal getaran bearring mesin menggunakan isolation forest dan ambang rms
Merancang model yang mampu mendeteksi adanya anomali pada sinyal getaran bearing mesin dan menunjukan alarm peringatan 
# Sumber Data
Data yang digunakan adalah data IMS dari NASA yaitu dataset sinyal getaran (vibration) yang dikumpulkan oleh NSF I/UCR Center for Intelligent Maintenance Systems (IMS) di University of Cincinnati untuk keperluan riset deteksi dini kerusakan bantalan (bearing fault diagnosis) dan prediksi sisa umur pakai (Remaining Useful Life / RUL).
Data mentah kemudian diekstrak menjadi dataset yang sudah dilengkapi fitur pelatihan untuk model.
Data yang digunakan untuk model hanya data test ke 2 dan 3.
## Dataset hasil ekstraksi : 
* [Data set test 2(`Data/dataset_ims_test2.csv`)](Data/dataset_ims_test2.csv)
* [Data set test 3(`Data/dataset_ims_test3.csv`)](Data/dataset_ims_test3.csv)
# Kode pemograman
* [Kode Pelatihan(`Kode/latih_isolation_forest_ims.py`)](Kode/latih_isolation_forest_ims.py)
* [Kode Pengujian(`Kode/uji_isolation_forest_ims.py`)](Kode/uji_isolation_forest_ims.py)
# Hasil Pengujian
![hasil uji  ims test 2](Hasil/hasil_uji_ims_test2/grafik_uji_ims_test2.png)
![hasil uji  ims test 3](Hasil/hasil_uji_ims_test3/grafik_uji_ims_test3.png)
