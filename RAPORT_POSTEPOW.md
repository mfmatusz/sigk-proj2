# Raport z postępów prac – SIGK Projekt 2: Syntezator ekspozycji

**Tryb realizacji:** Projekt zespołowy
**Cel projektu:** Wygenerowanie obrazów o różnych ekspozycjach (-2.7 EV oraz +2.7 EV) z pojedynczego obrazu wejściowego (0 EV) LDR, w celu późniejszego złożenia ich w obraz HDR przy użyciu algorytmu Debeveca.

Poniższy raport dokumentuje dotychczasowy nakład pracy, zidentyfikowane problemy techniczne oraz wdrożone rozwiązania i eksperymenty.

---

## 1. Analiza i parsowanie zbioru danych HDR-Eye

Początkowym i największym wyzwaniem okazało się poprawne załadowanie danych treningowych. Według założeń, dla każdej sceny z katalogu `Bracketed_images` należało wyodrębnić sekwencję o zmiennej ekspozycji.
*   **Problem brakujących metadanych:** Przeprowadziliśmy skrypt diagnostyczny sprawdzający EXIF datasetu. Z ~33 dostępnych zestawów scen, okazuje się, że 17 z nich zostało udostępnionych bez zapisanych informacji EXIF (tag `33434` – `ExposureTime`), mają usunięte flagi (pliki typu `_crop.jpg`).
*   **Rozwiązanie w DataLoaderze:** W pliku objęliśmy logiczną blokadą wczytywanie tzw. uszkodzonych ujęć. W rezultacie do uczenia wykorzystujemy **16 fizycznie poprawnych i pełnych scen**, natomiast do testów pozostały nam **3 pełnoprawne sceny walidacyjne (C40, C41, C43)** dla których `HDRDataset` w locie analizuje EXIF i sortuje zdjęcia. Skrajne sceny testowe (C42, C44, C45, C46) usunięto z ewaluacji przez tożsamy błąd brakujących atrybutów sprzętowych.
*   **Matematyka selekcji trójek (Triplets):** Aby uniezależnić rozwiązanie od nazw plików, zaimplementowaliśmy logikę wyznaczającą różnicę EV na podstawie wzoru z fizyki optycznej: $EV\_diff = \log_2(target\_exp / base\_exp)$. Dzięki temu model bezbłędnie paruje wejściowe widoki $0~EV$ (referencyjna jasność, środkowe zdjęcie sekwencji) z celami dokładnie oscylującymi wokół $-2.7~EV$ i $+2.7~EV$.

## 2. Preprocessing, ograniczenia OOM i straty EXIF

Duża rozdzielczość oryginalnych zdjęć prowokowała szybkie zapychanie VRAM karty graficznej (błędy Out-of-Memory / RuntimeError podczas konwolucji za pomocą DirectML).
*   **Problem z EXIF w OpenCV:** Napisaliśmy skrypt `preprocess_dataset.py`, zmniejszający obrazy w taki sposób, aby ich dłuższy bok wynosił np. `max_size=1024`. Wstępnie użyto bilblioteki **OpenCV**, jednak zidentyfikowaliśmy szybko, że `cv2.imwrite()` automatycznie pozbawia obrazy nadpisanych ukrytych informacji EXIF. 
*   **Implementacja PIL:** Aby to naprawić, przeszliśmy częściowo na bibliotekę przestrzeni wejściowych `PIL.Image`, wykorzystując polecenie zapisywania ze specyfikacją flag `exif=img.info`. 

## 3. Przetwarzanie łatek (Patch-based training) i augmentacja

16 kadrów testowych to stanowczo za mało, by wyuczyć w pełni splotową sieć łączenia map cech. Stworzyliśmy zatem potężny moduł rozszerzający ten limit:
*   **Random Crop i parametryzacja wejścia:** W trybie treningowym nałożono flagę `use_random_crop=True`, wykorzystując np. `patch_size=256` lub `patch_size=128`. Sieć neuronowa ze 1024x1024 kadrów potrafi losować setki różnorodnych kwadratów różniących się skrajnie ułożeniem punktów świetlnych.
*   **Augmentacja:** W module ładowania uzupełniono randomowe flippy horyzontalne/wertykalne oraz obroty o `90/180/270` stopni, wprowadzając zadowalające wymuszenie nauki nowych zjawisk geometrycznych dla sieci. Ewaluacja odrzuca mechanizm losowości (`deterministic=True`).

## 4. Architektura sieci Pytorch – U-Net i "Supertensor"

Wykorzystana jest architektura w pełni konwolucyjna oparta o U-Net. 
*   Sieć pobiera tensor $C=3$, a zwraca tzw. "supertensor" wielokanałowy ($C=6$). Zamiast trenować dwie osobne sieci, łączymy docelowe obrazy w jeden 6-kanałowy blok (podzakresy `[:3]` dla niedoświetlenia oraz `[3:6]` dla prześwietlenia). Takie podejście pozwala m.in. na wspólne obliczanie metryk PSNR i Loss oraz jednoczesną, niezwykle szybką optymalizację obu warunków natężenia światła analizowanych na tej samej wiedzy enkodera.
*   Zidentyfikowaliśmy i rozwiązaliśmy problem kształtowania wymiarów przed główną instrukcją `torch.cat()` na szczeblu podnoszenia rozdzielczości przez upsampling (dekoder), posiłkując się elastycznymi metodami dopełniania (`F.pad`). Uniezależniło to model od ewentualnego włożenia nieregularnych geometrycznie pełnych kadrów do potoku testowego.

## 5. Przeciwdziałanie zjawisku Overfittingu ze względu na wolumen danych

Dla `batch_size=4` proces odnotowywał `4 iteracje` na epokę, natomiast dla `batch_size=10` zaledwie `2 iteracje` (przez fizyczny próg 16 scen, o których była mowa wcześniej). Ponieważ ilość materiału wejściowego jest wąska, model zaczął przeuczać się z upływem pierwszej 100-tki epok (wymowny nagły rozjazd metryki straty (loss) na zbiorze testowym w logach treningowych).

Podjęte eksperymenty dostrajające:
1.  **Manipulacja Learning Rate:** Trwa badanie niższych kroków optymalizacji rzędu `1e-5`. Wprowadzono też wskaźniki zapisywania najlepszej obiektywnie wagi jako w pliku wzorcowym `exposure_best.pth`.
2.  **Kary wagowe (L2 / Weight decay):** Zainicjowaliśmy w adam optimizer pozycję `weight_decay=1e-5`, uspokajając tym samym drgania modelu rzeźbiącego się ściśle na pamięć na treningowych teksturach.
3.  **Korelacja Patch i Batch:** Mniejszy obniżony crop (`patch_size=128`) pozwala modelowi wymusić mocniejszą lokalną generalizację. Testujemy stosunek powiększania paczek uczenia `batch_size=10` dla niższych `patch_size`, w poszukiwaniu optymalnych uogólnień gradientowych dla ewaluacji testowej.
4.  **Ograniczenia architektury i Overfitting (Rozwiązanie blokady ewaluacyjnej - do dalszych badań):** W związku ze "ścianą" ewaluacyjną w postaci PSNR ok. ~15-18 dB i overfittingiem na zaledwie 16 dostarczonych scenach z EXIF, zidentyfikowaliśmy architekturę modelu jako zbyt pojemną. Główny U-Net zbudowany jest domyślnie z ponad 30 milionów parametrów, co w zestawieniu z mikroskopijnym datasetem powoduje trywialne "pamięciowe" douczanie kadrów po stronie sieci. Z braku czasu na prowadzenie ponownych, długotrwałych eksperymentów od zera nie modyfikowaliśmy fizycznej topologii naszego modelu badawczego, jednak mocno rekomendujemy rozwiązanie do wdrożenia na przyszłość: użycie koncepcji "Lekkich Warstw" (redukcja kanałów w głąb: od 32 do 512, zamiast od 64 do 1024) wraz z głęboką regularzycją Dropout2D (na poziomie 0.2 - 0.3) powstrzymałoby architekturę przed bezpośrednim zapamiętaniem zjawisk, wymuszając lepszą optyczną estymację.

## 6. Potok Ewaluacyjny i Rekonstrukcja HDR

Ustanowiliśmy jasny podział logiki między potokiem treningowym a docelową aplikacją HDR. 
Sieć neuronowa w procesie weryfikacji walidacyjnej jest odpowiedzialna **wyłącznie za precyzyjną, syntetyczną zmianę naświetlenia** na zadanym obrazie LDR. Model nie zajmuje się sam w sobie odgadywaniem 32-bitowej głębi pikseli.

Dopiero niezależny skrypt ewaluacyjny docelowego post-processingu (moduł `evaluate.py`):
1. Rozdziela obiecujący 6-kanałowy wyjściowy "supertensor", jaki po feed-forward wypluwa model U-Net, na dwie klasyczne klatki wymiarowania `[B, 3, H, W]`.
2. Pobiera oryginalny obraz 0 EV i odtwarza dokładne tablice czasów naświetlania (które wcześniej z wielkim skutkiem zaczytaliśmy z metadanych `EXIF`).
3. Przekazuje takie "trzy fizyczne zdjęcia" bezpośrednio do fuzji budującej, wykorzystującej potężny **Algorytm Debeveca z przestrzeni Open Computer Vision** (`cv2.createMergeDebevec()`).
4. Algorytm Debeveca generuje nam absolutnie realny model przestrzeni w postacie jednego pliku `.hdr`, dla którego możemy wreszcie wykonywać obiektywny pomiar wskaźników fizycznych (Dynamic Range) ze zdekodowanej jasności i przesyłać je do bazy raportów w plikach `.csv`.

## 7. Wyniki końcowe (Ewaluacja 16 -> 3 sceny testowe)

Zakończyliśmy proces optymalizacji i oceniliśmy model w jego obecnym stanie, badając metryki jakości rekonstrukcji wejściowych składowych (PSNR i LPIPS) oraz rzeczywisty odzysk przestrzeni tonalnej HDR.

Tabela wyników z pliku `results/tables/tab1_quality.csv` dokumentująca średnie błędy składowych z wygenerowanego zbioru testowego (sceny C40, C41 i C43):

| Metoda       | PSNR  | LPIPS |
|:-------------|:------|:------|
| underexposed | 15.78 | 0.555 |
| overexposed  | 18.60 | 0.573 |

Wyniki rekonstrukcji z algorytmu Debeveca z pliku `results/tables/tab2_dynamic_range.csv`:

| Obraz | Dynamic Range Original | Dynamic Range New |
|:------|:-----------------------|:------------------|
| C40   | 18.74                  | 3.89              |
| C41   | 19.67                  | 4.27              |
| C43   | 24.89                  | 3.87              |

**Podsumowanie wyników:** Pomimo prawidłowo skonstruowanego potoku danych uwzględniającego poprawne ekstrakcje tagów sprzętowych (EXIF), niska jakość PSNR na wygenerowanych ekspozycjach powodowana overfittingiem rzutuje na ogromny kompromis jasności przy scaleniu algorytmem z OpenCV. Finalnie zrekonstruowane struktury charakteryzują się bardzo wąskim zakresem dynamicznym (ok. 4 EV), gdzie w przypadku fizycznych kadrów HDR-Eye wynosił on średnio ok. 20 EV. Aby te parametry wzrosły obiektywnie do fizycznych propozycji testowych, PSNR składowych musiałby znacznie przekraczać 23 dB.

*Załączone wycinki generacyjne z folderu `results/images/`:*
- Analiza wizualna dla sekwencji [C40](results/images/C40_montage.png)
- Analiza wizualna dla sekwencji [C41](results/images/C41_montage.png)
- Analiza wizualna dla sekwencji [C43](results/images/C43_montage.png)

(Wizualizacje stanowią sklejenie uzyskanych ekspozycji z modelem i dowodzą wyolbrzymienia rozbieżności tonalnych generowanych przez przeuczoną na bazowych próbkach sieć).
