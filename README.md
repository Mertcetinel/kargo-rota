# Kargo Rota Optimizasyonu

Yapay zeka arama algoritmalarını karşılaştırmak için hazırladığım çok duraklı kargo dağıtım simülasyonu. 5 paralel sokak ve toplam 25 evden oluşan ağırlıklı bir graf üzerinde seçilen teslimat noktalarına göre rotayı hesaplar ve arayüzde adım adım gösterir.

## Genel Yapı

- Harita, yatay sokak bağlantıları ve belirli evler arasındaki dikey ara sokaklardan oluşan 5x5'lik bir mahalle ağıdır.
- Başlangıç noktası ve dağıtım yapılacak evler (1'den 24'e kadar) sol menüden manuel ya da rastgele seçilebilir.
- Seçilen algoritmaya göre her teslimat etabı hesaplanır; toplam yol maliyeti, geçilen ev sayısı ve incelenen düğüm sayısı sağ panelde listelenir.
- Rota oluşturulduktan sonra kamyonun hareketi kaydırıcı ile adım adım incelenebilir veya animasyon olarak oynatılabilir.

## Kullanılan Algoritmalar

- A* (`g(n) + h(n)`)
- Uniform Cost Search (UCS)
- Greedy Best-First Search
- Breadth-First Search (BFS)
- Depth-First Search (DFS)

## Kurulum ve Çalıştırma

Gerekli kütüphaneleri yükleyin:

```bash
pip install streamlit matplotlib
```

Uygulamayı çalıştırın:

```bash
streamlit run yzmProje.py
```
