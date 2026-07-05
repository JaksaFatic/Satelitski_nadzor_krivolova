"""
RLE (Run-Length Encoding) za Airbus maske.

Airbus dataset označava svaki brod RLE stringom u CSV-u. Format:
niz parova "start duzina start duzina ...", gdje su pikseli numerisani
1-indeksirano i u KOLONA-major redoslijedu (odozgo nadolje, pa slijeva
nadesno). Zato na kraju radimo transponovanje (.T).

Jedna slika može imati više redova u CSV-u (jedan red = jedan brod).
Prazne slike imaju NaN u koloni sa maskom.
"""

import numpy as np


def rle_decode(mask_rle: str, shape: tuple[int, int] = (768, 768)) -> np.ndarray:
    """
    Dekodira jedan RLE string u binarnu masku (0/1).

    Args:
        mask_rle: RLE string, npr. "1 3 10 5"
        shape: (visina, sirina) izlazne maske

    Returns:
        np.ndarray oblika `shape`, tip uint8, gdje je 1 = brod.
    """
    if not isinstance(mask_rle, str) or mask_rle.strip() == "":
        return np.zeros(shape, dtype=np.uint8)

    s = mask_rle.split()
    starts = np.asarray(s[0::2], dtype=int) - 1  # RLE je 1-indeksiran
    lengths = np.asarray(s[1::2], dtype=int)
    ends = starts + lengths

    img = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for lo, hi in zip(starts, ends):
        img[lo:hi] = 1

    # Kolona-major -> transponuj da dobiješ ispravnu orijentaciju
    return img.reshape(shape).T


def masks_to_single(rle_list: list[str], shape: tuple[int, int] = (768, 768)) -> np.ndarray:
    """
    Spaja više RLE maski (više brodova na istoj slici) u jednu masku.
    Korisno za semantičku segmentaciju gdje nas zanima samo brod/more.
    """
    combined = np.zeros(shape, dtype=np.uint8)
    for rle in rle_list:
        combined |= rle_decode(rle, shape)
    return combined


def rle_encode(mask: np.ndarray) -> str:
    """
    Kodira binarnu masku nazad u RLE string (npr. za slanje predikcija na Kaggle).
    Inverzna operacija od rle_decode.
    """
    pixels = mask.T.flatten()
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(x) for x in runs)


if __name__ == "__main__":
    # Brzi test: enkodiraj pa dekodiraj i provjeri da se poklapa
    demo = np.zeros((10, 10), dtype=np.uint8)
    demo[2:5, 3:6] = 1
    encoded = rle_encode(demo)
    decoded = rle_decode(encoded, shape=(10, 10))
    assert np.array_equal(demo, decoded), "RLE round-trip ne radi!"
    print("RLE round-trip OK")
    print("Enkodirano:", encoded)
