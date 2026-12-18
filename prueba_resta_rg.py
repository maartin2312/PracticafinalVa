"""Prueba exploratoria: resta del canal verde al canal rojo (R - G) sobre la ROI
del disco optico para evaluar su efecto sobre las venas.

Uso:
    python prueba_resta_rg.py
"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt

from main import ROI_SIZE, calcular_limites_roi, localizar_disco_optico


# --- Parametros ajustables ---
IMAGE_ID = "g0017"
IMAGE_PATH = Path(f"dataset_split/train/Images/{IMAGE_ID}.jpg")
MASK_PATH = Path(f"dataset_split/train/Masks/{IMAGE_ID}.png")


def main() -> None:
    # 1. Cargar imagen RGB y mascara real
    imagen_bgr = cv2.imread(str(IMAGE_PATH), cv2.IMREAD_COLOR)
    if imagen_bgr is None:
        raise FileNotFoundError(f"No se pudo cargar la imagen: {IMAGE_PATH}")

    mascara_gt = cv2.imread(str(MASK_PATH), cv2.IMREAD_GRAYSCALE)
    if mascara_gt is None:
        raise FileNotFoundError(f"No se pudo cargar la mascara: {MASK_PATH}")

    imagen_rgb = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB)
    canal_r, canal_g, _ = cv2.split(imagen_rgb)

    # 2. Localizar disco optico y recortar la misma ROI que en main.py
    cx, cy = localizar_disco_optico(imagen_rgb)
    alto, ancho = canal_r.shape
    x1, y1, x2, y2 = calcular_limites_roi(cx, cy, alto, ancho, ROI_SIZE)

    roi_rgb = imagen_rgb[y1:y2, x1:x2]
    roi_r = canal_r[y1:y2, x1:x2]
    roi_g = canal_g[y1:y2, x1:x2]
    roi_gt = mascara_gt[y1:y2, x1:x2]

    # 3. Resta al canal rojo del canal verde: R - G
    # cv2.subtract satura en 0 si G > R (evita desbordamiento uint8)
    resta_rg = cv2.subtract(roi_r, roi_g)

    # Version normalizada a [0, 255] para ver bien todo el contraste de la resta
    resta_rg_norm = cv2.normalize(resta_rg, None, 0, 255, cv2.NORM_MINMAX)

    # 4. Mostrar comparativa en un unico plot (sin guardar archivos)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f"Prueba resta R - G sobre ROI ({IMAGE_PATH.name})", fontsize=14)

    axes[0, 0].imshow(roi_rgb)
    axes[0, 0].set_title("1. ROI Original RGB")

    axes[0, 1].imshow(roi_r, cmap="gray")
    axes[0, 1].set_title("2. ROI Canal R")

    axes[0, 2].imshow(roi_g, cmap="gray")
    axes[0, 2].set_title("3. ROI Canal G")

    axes[1, 0].imshow(resta_rg, cmap="gray", vmin=0, vmax=255)
    axes[1, 0].set_title("4. Resta R - G (escala real 0-255)")

    axes[1, 1].imshow(resta_rg_norm, cmap="gray")
    axes[1, 1].set_title("5. Resta R - G (normalizada 0-255)")

    axes[1, 2].imshow(roi_gt, cmap="gray", vmin=0, vmax=2)
    axes[1, 2].set_title(f"6. Mask real ({MASK_PATH.name} - Ground Truth)")

    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
