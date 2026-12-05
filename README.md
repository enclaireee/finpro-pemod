# Klasifikasi Ekspresi Wajah dari Video: BPNN Vektor, BPNN Matriks, dan CNN

Proyek Akhir Mata Kuliah **Pemodelan dan Pembelajaran Mesin**.

| No | Nama | NPM |
|:--:|------|:---:|
| 1 | Muhammad Fatih Zamzami | 2406404075 |
| 2 | Aqiilah Safaraz Pambudi | 2406431422 |
| 3 | Sydney Prima Utami Puteri | 2406408256 |
| 4 | Muhammad Raffi Alvizam | 2406485886 |

## Ringkasan

Membandingkan tiga model untuk mengklasifikasikan 5 ekspresi wajah dari frame video:

- **BPNN vektor** (NumPy dari nol), update bobot per sampel
- **BPNN matriks** (NumPy dari nol), update bobot per mini-batch 32
- **CNN** (PyTorch), 3 blok konvolusi dengan augmentasi

Evaluasi memakai `GroupKFold` berbasis orang (4 fold) dengan validasi bersarang untuk memilih learning rate dan jumlah epoch.

## Hasil

| Model | Akurasi test |
|-------|:---:|
| CNN | **0,668** (macro-F1 0,658) |
| BPNN matriks | 0,461 |
| BPNN vektor | 0,441 |
| Baseline | 0,218 |

BPNN matriks memberi akurasi setara BPNN vektor, tetapi sekitar 28× lebih cepat per epoch.

## Menjalankan

```bash
uv sync
uv run jupyter notebook finpro.ipynb
```

Semua kode dan output ada di [`finpro.ipynb`](finpro.ipynb). Dataset tidak disertakan di repositori ini.
