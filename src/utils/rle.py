import numpy as np


def rle_decode(mask_rle: str, shape: tuple[int, int] = (768, 768)) -> np.ndarray:
    if not isinstance(mask_rle, str) or mask_rle.strip() == "":
        return np.zeros(shape, dtype=np.uint8)

    s = mask_rle.split()
    starts = np.asarray(s[0::2], dtype=int) - 1  
    lengths = np.asarray(s[1::2], dtype=int)
    ends = starts + lengths

    img = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for lo, hi in zip(starts, ends):
        img[lo:hi] = 1

    return img.reshape(shape).T


def masks_to_single(rle_list: list[str], shape: tuple[int, int] = (768, 768)) -> np.ndarray:
    combined = np.zeros(shape, dtype=np.uint8)
    for rle in rle_list:
        combined |= rle_decode(rle, shape)
    return combined


def rle_encode(mask: np.ndarray) -> str:
    pixels = mask.T.flatten()
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(x) for x in runs)


if __name__ == "__main__":
    demo = np.zeros((10, 10), dtype=np.uint8)
    demo[2:5, 3:6] = 1
    encoded = rle_encode(demo)
    decoded = rle_decode(encoded, shape=(10, 10))
    assert np.array_equal(demo, decoded), "RLE round-trip ne radi!"
    print("RLE round-trip OK")
    print("Enkodirano:", encoded)
