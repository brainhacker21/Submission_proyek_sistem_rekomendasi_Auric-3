# Laporan Proyek Machine Learning - Auric

## Domain Proyek
Industri anime terus berkembang pesat, dengan banyaknya judul baru yang membuat pemilihan anime sesuai preferensi pengguna menjadi tantangan. Dengan machine learning, Content-Based Filtering dapat digunakan untuk memberikan rekomendasi anime berdasarkan kesamaan konten, seperti genre, rating, dan demografi, yang membantu pengguna menemukan anime yang mereka sukai dengan lebih efisien. Untuk meningkatkan akurasi rekomendasi, penting untuk menyesuaikan sistem dengan preferensi pengguna. Mengapa ini diperlukan adalah karena tanpa feedback eksplisit dari pengguna, model hanya mengandalkan data konten yang terbatas. Bagaimana ini dilakukan adalah dengan mengumpulkan user feedback untuk memberikan rekomendasi yang lebih personal. Selain itu, genre preferences juga penting agar rekomendasi lebih sesuai dengan selera individu, sambil memastikan keberagaman pilihan. Pendekatan ini, menggunakan Content-Based Filtering, akan membuat sistem lebih relevan dan meningkatkan pengalaman pengguna .

Referensi: [Daftar anime](https://www.kaggle.com/datasets/angadchau/anime-dataset/data)

## Business Understanding

### Problem Statements

Menjelaskan pernyataan masalah latar belakang:
- Bagaimana cara memberikan rekomendasi anime yang relevan berdasarkan atribut seperti genre, umur , dan demografi audiens?
- Bagaimana menggunakan data yang tersedia untuk membangun sistem rekomendasi anime yang mampu memberikan hasil yang tepat untuk pengguna berdasarkan kesamaan konten antar anime?

### Goals

Menjelaskan tujuan dari pernyataan masalah:
- Menggunakan atribut seperti genre, rating, umur, dan demografi untuk membangun model rekomendasi yang akurat.
- Mengimplementasikan Content-Based Filtering menggunakan Cosine Similarity untuk menghitung kemiripan antar anime dan memberikan rekomendasi yang relevan kepada pengguna.

 ### Solution statements
- Menerapkan Content-Based Filtering menggunakan tfidf-vectorizer untuk mengonversi teks dalam kolom Tags menjadi vektor dan menghitung kemiripan antar item menggunakan Cosine Similarity.
- Melakukan evaluasi untuk memastikan bahwa sistem rekomendasi menghasilkan hasil yang relevan dan sesuai dengan preferensi pengguna.

## Data Understanding
Dalam proyek ini menggunakan dataset bernama anime.csv yang mengenai anime. Dataset ini dapat diakses dengan mengunduhnya melalui link yang bersedia di [kaggle](https://www.kaggle.com/datasets/angadchau/anime-dataset/data)

### Jumlah Data
Dataset ini terdiri dari 2000 baris dan 11 kolom.

### Kondisi Data
Missing Values: Berdasarkan pemeriksaan, ada nilai yang hilang dalam dataset ini yaitu 21 data Rating, 168 data Genre, 1116 data Demographics, dan 6 data Age.
Duplikat: Dataset ini juga tidak mengandung duplikat. Semua entri adalah unik.

### Variabel-variabel pada Anime dataset adalah sebagai berikut:
- Name of the anime: Nama anime.
- Rating: Rating atau penilaian anime (misalnya, dalam rentang 1-10).
- Ranking: Peringkat anime berdasarkan popularitas atau penilaian.
- Followers: Jumlah pengikut atau penggemar anime.
- Type: Jenis anime (misalnya, TV, Movie, OVA, dll.).
- Episodes: Jumlah episode anime.
- License: Perusahaan atau pihak yang memiliki lisensi distribusi anime.
- Study: Studio yang memproduksi anime.
- Genre: Genre anime (misalnya, Aksi, Drama, Petualangan, dll.).
- Demographics: Demografi yang disasar oleh anime (misalnya, Shounen, Seinen, dll.).
- Age: Kategori usia yang disarankan untuk menonton anime (misalnya, R - 17+, PG-13).

## Data Preparation
Proses persiapan data yang dilakukan yaitu:

1. Drop Missing Value
Menghapus Data yang Hilang: Proses penghapusan data yang hilang untuk memastikan bahwa dataset yang digunakan tidak mengandung data yang hilang. Ini penting agar model tidak terpengaruh oleh data yang hilang, yang bisa menyebabkan hasil yang tidak akurat.

2. Mengecek Kembali Missing Values
Mengecek Missing Value: Setelah melakukan penghapusan data yang hilang, kita pastikan bahwa tidak ada lagi missing values pada dataset.

3. Membuat Kolom 'Tags'
Membuat Kolom Baru 'Tags': Kolom 'Tags' dibuat dengan menggabungkan kolom Genre, Demographics, dan Age. Hal ini bertujuan untuk menyediakan informasi yang lebih komprehensif mengenai setiap anime berdasarkan karakteristik yang relevan.

4. Rename Columns
Mengganti Nama Kolom: Pada tahap ini, kita mengganti nama kolom Name of the anime menjadi Name untuk mempermudah pengolahan data selanjutnya.

5. Feature Selection (Pemilihan Fitur)
Pemilihan Fitur: Pada tahap ini, kita memilih fitur yang relevan untuk digunakan dalam analisis lebih lanjut. Dalam proyek ini, fitur yang dipilih adalah ‘Name’, ‘Genre’, ‘Demographics’, ‘Age’, dan ‘Tags’.

6. Persiapan data
Persiapan data untuk mengonversikan data series menjadi list menggunakan tolist(): Jika ada kolom yang berbentuk Series atau kolom lainnya yang perlu dikonversikan menjadi format list, langkah ini diperlukan agar data dapat diproses lebih lanjut.

7. Membuat dictionary
Membuat Dictionary untuk Pasangan Key-Value pada Data: Membuat dictionary untuk pasangan key-value pada data anime_name, tags_anime, dan rating_anime yang telah kita siapkan sebelumnya, agar mempermudah pemetaan data untuk rekomendasi lebih lanjut.

## Modeling
Model yang digunakan dalam proyek ini adalah Content-Based Filtering, dengan teknik dasar sebagai berikut:
1. Content-Based Filtering
#### Pembahasan Cara Kerja:
**Content-Based Filtering** adalah pendekatan dalam sistem rekomendasi yang memberikan rekomendasi berdasarkan kesamaan konten antara item yang sudah disukai oleh pengguna dengan item lainnya yang memiliki atribut serupa. Dalam proyek ini, sistem merekomendasikan anime berdasarkan kesamaan **genre**, **rating**, **demographics**, dan **tags** yang dimiliki oleh anime.

Pendekatan ini bekerja dengan mengonversi teks yang terdapat pada kolom **Tags** menjadi representasi numerik menggunakan **tfidf-vectorizer**. Kemudian, **Cosine Similarity** digunakan untuk menghitung kemiripan antar anime berdasarkan vektor fitur yang dihasilkan oleh **tfidf-vectorizer**.
Pembahasan Parameter:
1. **tfidf-vectorizer**
    - Tidak memerlukan parameter tambahan.
2. **Cosine Similarity**:
    - Tidak memerlukan parameter tambahan.

#### Kelebihan/Kekurangan:
**Kelebihan**:
- **Content-Based Filtering** memberikan rekomendasi yang sangat relevan berdasarkan preferensi pengguna tanpa memerlukan data dari pengguna lain.
- Cocok untuk item yang memiliki atribut yang jelas dan dapat dikelompokkan berdasarkan fitur konten yang terlihat (seperti anime dengan genre atau rating).

**Kekurangan**:
- Dapat menghasilkan rekomendasi yang terlalu mirip, sehingga kurang memberikan variasi dalam pilihan.
- Tidak dapat memberikan rekomendasi berdasarkan interaksi sosial antar pengguna atau preferensi pengguna lain.

Hasil Top-n Rekomendasi: 
| Name                                | Tags                                               | Rating |
|-------------------------------------|----------------------------------------------------|--------|
| Enen no Shouboutai: Ni no Shou      | Action, Supernatural, Shounen                      | 9.996  |
| Heppoko Jikken Animation Excel♥Saga | Comedy, Sci-Fi, Shounen                            | 9.982  |
| Shingeki no Kyojin Season 3         | Action, Drama, Fantasy, Mystery, Shounen           | 9.967  |
| One Piece Film: Gold                | Action, Adventure, Comedy, Drama, Fantasy, Shounen | 9.961  |
| Initial D First Stage               | Action, Drama, Sports, Seinen                      | 9.957  |
| Ghost Hunt                          | Horror, Mystery, Supernatural, Shoujo              | 9.952  |
| Karneval (TV)                       | Action, Fantasy, Mystery, Sci-Fi, Josei            | 9.951  |
| Hajime no Ippo: Champion Road       | Comedy, Sports, Shounen                            | 9.946  |
| Bleach Movie 1: Memories of Nobody  | Action, Adventure, Comedy, Supernatural, Shounen   | 9.944  |
| Prison School: Mad Wax              | Comedy, Romance, Ecchi, Seinen                     | 9.933  |

## Evaluation
Hasil evaluasi menunjukkan bahwa Content-Based Filtering dengan Cosine Similarity dan tfidf-vectorizer bekerja efektif dalam memberikan rekomendasi anime yang relevan. Berdasarkan metrik evaluasi yang diperoleh, 

Hasil Metrik Evaluasi
```
Precision@5: 0.60
```
Precision mengukur akurasi rekomendasi yang diberikan oleh model. Dalam hal ini, Precision@5 sebesar 0.60 berarti 60% dari lima rekomendasi teratas adalah relevan dengan preferensi pengguna.
```
Recall@5: 1.00
```
Recall mengukur kemampuan model dalam menemukan semua rekomendasi yang relevan. Dengan Recall@5 sebesar 1.00, model berhasil menemukan semua anime yang relevan dalam lima rekomendasi teratas.

Model Content-Based Filtering dengan Cosine Similarity memberikan rekomendasi yang relevan berdasarkan atribut seperti genre, rating, dan demografi, sesuai dengan problem statement yang ditetapkan. Model ini berhasil membangun rekomendasi yang akurat dengan menghitung kemiripan antar anime menggunakan Cosine Similarity, memberikan hasil yang sesuai dengan preferensi pengguna. Solusi yang diterapkan, yaitu penggunaan tfidf-vectorizer dan Cosine Similarity, berdampak positif dengan meningkatkan relevansi rekomendasi yang diberikan, memastikan bahwa anime yang direkomendasikan sesuai dengan preferensi pengguna. Secara keseluruhan, model Content-Based Filtering dengan Cosine Similarity terbukti efektif dalam memberikan rekomendasi yang akurat dan relevan, dengan hasil evaluasi yang menunjukkan kualitas yang baik dalam hal Precision dan Recall. Rekomendasi untuk pengguna Boku no Hero Academia: Sukue! Kyuujo Kunren! didasarkan pada rating tinggi antara 9.93 hingga 9.99, dengan anime seperti Enen no Shouboutai: Ni no Shou dan Heppoko Jikken Animation Excel♥Saga sebagai pilihan utama. Semua anime yang direkomendasikan mendapatkan rating tinggi, menandakan kualitas pilihan yang dihargai oleh penggemar.