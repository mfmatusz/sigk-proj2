# SIGK – Projekt 2: Syntezator ekspozycji

**Autor specyfikacji:** Łukasz Dąbała  
**Tryb realizacji:** zespołowy (2 osoby)  
**Punktacja:** `x × 12 pkt` (gdzie `x` = liczba osób; każdy może zdobyć maks. 12 pkt)

---

## Kryteria oceny

| Kryterium | Punkty |
|-----------|--------|
| Działanie programu – realizacja funkcji | 8 pkt |
| Dokumentacja eksperymentów i wizualizacja wyników | 4 pkt |

> Projekt uznaje się za oddany w momencie **prezentacji prowadzącemu**.

---

## Cel projektu

Stworzyć sieć neuronową (Python + PyTorch), która z **pojedynczego obrazu LDR** wygeneruje dwa obrazy:

- **niedoświetlony** (`EV = −2.7`)
- **prześwietlony** (`EV = +2.7`)

Następnie z oryginalnego obrazu LDR oraz dwóch wygenerowanych złożyć obraz **HDR** przy użyciu **algorytmu Debeveca** (OpenCV).

> ⚠️ Do rekonstrukcji HDR należy odczytać **czasy naświetlenia z metadanych (EXIF)** pliku obrazu.

---

## Dataset

Zbiór danych: **HDR-Eye** (EPFL MMSPG)  
🔗 https://www.epfl.ch/labs/mmspg/downloads/hdr-eye/

- Interesujący folder: `images/`
  - **Bracketed images** – zdjęcia źródłowe z różnym czasem naświetlania
  - **LDR** → wejście potoku przetwarzania
  - **HDR** → wyjście potoku przetwarzania

**Zdjęcia testowe:** `C40` – `C46`

🔗 Link do zbioru na Google Drive:  
https://drive.google.com/file/d/1bxr7TyHEznXid7gOksk2n2M79wp2iThz/view

---

## Metryki

### Obrazy z różną ekspozycją
Dla wygenerowanych obrazów niedoświetlonego i prześwietlonego:
- **PSNR**
- **LPIPS**

### Złożony obraz HDR
Po rekonstrukcji HDR:
- Zmierzyć **zakres dynamiczny** złożonego pliku
- Porównać z **oryginalnym HDR**

---

## Pomocnicze fragmenty kodu

```python
import cv2
import numpy as np
from numpy import ndarray
import matplotlib.pyplot as plt
from PIL import Image
from PIL.ExifTags import TAGS


def read_hdr(image_path: str) -> ndarray:
    """Wczytuje obraz HDR i konwertuje do układu RGB."""
    hdr_image = cv2.imread(
        filename=image_path,
        flags=cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR
    )
    hdr_image = cv2.cvtColor(hdr_image, cv2.COLOR_BGR2RGB)
    return hdr_image


def get_exif(image_path: str) -> dict:
    """
    Odczytuje metadane obrazu.
    Interesujące pola: 'ExposureTime', 'FNumber'
    """
    image = Image.open(image_path)
    info = image._getexif()
    if info is None:
        raise ValueError(f"Missing metadata for image {image_path}")
    exif_data = {}
    for tag, value in info.items():
        decoded = TAGS.get(tag)
        if not decoded:
            continue
        exif_data[decoded] = value
    return exif_data


def _calculate_luminance(hdr_image):
    return (0.2126 * hdr_image[:, :, 0] +
            0.7152 * hdr_image[:, :, 1] +
            0.0722 * hdr_image[:, :, 2])


def _filter_pixels(luminance, epsilon):
    return luminance[luminance > epsilon]


def measure_ev_range(hdr_image, epsilon=1e-6) -> float:
    """Mierzy zakres dynamiczny pliku HDR."""
    valid_pixels = _filter_pixels(
        luminance=_calculate_luminance(hdr_image),
        epsilon=epsilon
    )
    luminance_max = np.max(valid_pixels)
    luminance_min = np.min(valid_pixels)
    return np.log2(luminance_max / luminance_min)


def tone_map_reinhard(hdr_image: ndarray) -> ndarray:
    """Tonemapping operatorem Reinharda."""
    tonemap_operator = cv2.createTonemapReinhard(
        gamma=2.2,
        intensity=0.0,
        light_adapt=0.0,
        color_adapt=0.0
    )
    result = tonemap_operator.process(src=hdr_image)
    return result


HDR_PATH = "path_to_hdr"
LDR_PATH = "path_to_jpg"

if __name__ == "__main__":
    # Wczytaj obraz LDR i wyświetl metadane
    metadata = get_exif(LDR_PATH)
    print(f"Exposure Time: {metadata.get('ExposureTime')}")
    print(f"FNumber: {metadata.get('FNumber')}")

    # Wczytaj obraz HDR i oblicz zakres dynamiczny
    hdr_img = read_hdr(HDR_PATH)
    print(f"Data type: {hdr_img.dtype}")
    print(f"Range: {hdr_img.min()} do {hdr_img.max()}")
    print(f"Dynamic Range: {measure_ev_range(hdr_img)}")

    # Tonemapping i wizualizacja
    gamma_corrected = tone_map_reinhard(hdr_img)
    plt.imshow(gamma_corrected)
    plt.show()
```

---

## Wymagane wyniki

Oprócz wizualizacji wygenerowanych obrazów należy przedstawić wyniki w dwóch tabelach.

### Tabela 1 – Jakość obrazów z różną ekspozycją (C40–C46, uśrednione)

| Metoda | PSNR | LPIPS |
|--------|------|-------|
| underexposed | — | — |
| overexposed | — | — |

### Tabela 2 – Zakres dynamiczny HDR (per obraz)

| Obraz | Dynamic Range Original | Dynamic Range New |
|-------|------------------------|-------------------|
| C40 | — | — |
| C41 | — | — |
| C42 | — | — |
| C43 | — | — |
| C44 | — | — |
| C45 | — | — |
| C46 | — | — |
