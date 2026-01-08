Bu proje, bankacılık sistemlerinde anomali tespiti için geliştirilmiş, Nesne Yönelimli Programlama (OOP) prensiplerine ve sorumlulukların ayrılması (Separation of Concerns) ilkesine dayalı modüler bir mimariye sahiptir.

 Mimari yapı; çıkarım motoru, gelişmiş özellik mühendisliği katmanı ve SQLite tabanlı değişmez (immutable) denetim kayıtları tutan kalıcı veri katmanı olarak yapılandırılmıştır. 
 
 Veri işleme aşamasında, finansal tutarlar üzerindeki yüksek varyansı gidermek için logaritmik ölçeklendirme (X′=ln(1+X)) uygulanırken; zamansal (night_tx) ve davranışsal (velocity_1h, account_age_days) özellikler türetilerek modelin girdi matrisi zenginleştirilmiştir.
 
Düşük gecikme ve yüksek açıklanabilirlik sunan Logistic Regression algoritması, dengesiz veri setlerini kompanse etmek adına balanced sınıf ağırlıklarıyla optimize edilmiş ve yapılan testlerde 0.9720 AUC-ROC skoruna ulaşarak yüksek bir ayrıştırma performansı sergilemiştir.

Python 3.9+, Pandas, NumPy ve Scikit-learn ekosistemi üzerinde inşa edilen bu sistem; sentetik veri üretiminden (data_generator.py), model eğitimine (train.py) ve canlı çıkarım süreçlerine (main.py) kadar uçtan uca tam bir makine öğrenmesi boru hattı (pipeline) sunmaktadır.

Kısacası bu bankacılık dunyasindaki fraud yakalama sisteminin bir simulasyonu halidir.