"""Pipeline actual sobre la ROI del disco optico (train):
1. Localizacion aproximada del disco optico y recorte de ROI.
2. Extraccion del canal R y deteccion de venas mediante Black-Hat sobre G.
3. Limpieza selectiva de venas en R y comparacion frente al ground truth.

Uso:
    python main.py
"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


# --- Parametros ajustables ---
IMAGE_ID = "g0017"
IMAGE_PATH = Path(f"dataset_split/train/Images/{IMAGE_ID}.jpg")
MASK_PATH = Path(f"dataset_split/train/Masks/{IMAGE_ID}.png")
ROI_SIZE = 600  # Tamano de la ROI cuadrada en pixeles

GAUSSIAN_KSIZE = 101  # Tamano impar del filtro gaussiano para suavizar brillos pequenos
GAUSSIAN_SIGMA = 25  # Desviacion tipica del filtro gaussiano
FRACCION_UMBRAL_INTENSIDAD = 0.90  # Umbral de intensidad relativo al maximo (90%)

K_CLOSE = 41  # Tamano del kernel eliptico para cerrar venas en R (cierre selectivo)
K_BLACKHAT = 21  # Tamano del kernel eliptico para detectar venas en G
PERCENTIL_VENAS = 90  # Percentil para umbralizar la mascara de venas


def localizar_disco_optico(imagen_rgb: np.ndarray) -> tuple[int, int]:
    """Estima el centro (cx, cy) del disco optico mediante umbralizacion por intensidad."""
    # Usamos la intensidad en escala de grises (evita reflejos rojizos/naranjas del canal R)
    intensidad = cv2.cvtColor(imagen_rgb, cv2.COLOR_RGB2GRAY)
    intensidad_suavizada = cv2.GaussianBlur(
        intensidad, (GAUSSIAN_KSIZE, GAUSSIAN_KSIZE), sigmaX=GAUSSIAN_SIGMA
    )

    # Umbralizacion por intensidad respecto al brillo maximo de la imagen suavizada
    umbral_intensidad = float(intensidad_suavizada.max()) * FRACCION_UMBRAL_INTENSIDAD
    _, mascara_brillo = cv2.threshold(
        intensidad_suavizada, umbral_intensidad, 255, cv2.THRESH_BINARY
    )

    # Seleccionamos la componente conexa que contiene el pico de mayor intensidad
    num_labels, labels, _, centroids = cv2.connectedComponentsWithStats(mascara_brillo)
    if num_labels <= 1:
        cy, cx = np.unravel_index(
            np.argmax(intensidad_suavizada), intensidad_suavizada.shape
        )
        return int(cx), int(cy)

    mejor_label = max(
        range(1, num_labels),
        key=lambda lbl: float(intensidad_suavizada[labels == lbl].max()),
    )
    cx, cy = centroids[mejor_label]
    return int(round(cx)), int(round(cy))


def calcular_limites_roi(
    cx: int, cy: int, alto: int, ancho: int, roi_size: int
) -> tuple[int, int, int, int]:
    """Devuelve (x1, y1, x2, y2) de una ROI cuadrada sin salirse de los bordes."""
    lado = min(roi_size, alto, ancho)
    mitad = lado // 2
    x1 = max(0, min(cx - mitad, ancho - lado))
    y1 = max(0, min(cy - mitad, alto - lado))
    return x1, y1, x1 + lado, y1 + lado


def limpiar_venas_selectivo(
    canal: np.ndarray, mascara_venas: np.ndarray, ksize: int = K_CLOSE
) -> np.ndarray:
    """Reemplaza solo los pixeles de venas por su cierre morfologico."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    canal_cierre = cv2.morphologyEx(canal, cv2.MORPH_CLOSE, kernel)
    resultado = canal.copy()
    resultado[mascara_venas > 0] = canal_cierre[mascara_venas > 0]
    return resultado


def main() -> None:
    # 1. Cargar imagen RGB y su mascara real (ground truth)
    imagen_bgr = cv2.imread(str(IMAGE_PATH), cv2.IMREAD_COLOR)
    if imagen_bgr is None:
        raise FileNotFoundError(f"No se pudo cargar la imagen: {IMAGE_PATH}")

    mascara_gt = cv2.imread(str(MASK_PATH), cv2.IMREAD_GRAYSCALE)
    if mascara_gt is None:
        raise FileNotFoundError(f"No se pudo cargar la mascara: {MASK_PATH}")

    imagen_rgb = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB)
    canal_r, canal_g, _ = cv2.split(imagen_rgb)

    # 2. Localizar disco optico por umbralizacion de intensidad y recortar ROI
    cx, cy = localizar_disco_optico(imagen_rgb)
    alto, ancho = canal_r.shape
    x1, y1, x2, y2 = calcular_limites_roi(cx, cy, alto, ancho, ROI_SIZE)

    imagen_con_roi = imagen_rgb.copy()
    cv2.rectangle(imagen_con_roi, (x1, y1), (x2, y2), (0, 255, 0), thickness=12)
    cv2.circle(imagen_con_roi, (cx, cy), radius=20, color=(0, 255, 0), thickness=-1)

    roi_rgb = imagen_rgb[y1:y2, x1:x2]
    roi_r = canal_r[y1:y2, x1:x2]
    roi_g = canal_g[y1:y2, x1:x2]
    roi_gt = mascara_gt[y1:y2, x1:x2]

    # 3. Detectar venas con Black-Hat sobre G y limpiarlas selectivamente en R
    kernel_bh = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (K_BLACKHAT, K_BLACKHAT))
    blackhat_g = cv2.morphologyEx(roi_g, cv2.MORPH_BLACKHAT, kernel_bh)
    umbral_venas = np.percentile(blackhat_g, PERCENTIL_VENAS)
    mascara_venas = (blackhat_g > umbral_venas).astype(np.uint8) * 255

    r_limpio = limpiar_venas_selectivo(roi_r, mascara_venas, ksize=K_CLOSE)

    # 4. Unico plot con todos los pasos hasta ahora y el Ground Truth al lado
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f"Pipeline actual vs Ground Truth ({IMAGE_PATH.name})", fontsize=14)

    axes[0, 0].imshow(imagen_con_roi)
    axes[0, 0].set_title("1. Localización disco y ROI")

    axes[0, 1].imshow(roi_rgb)
    axes[0, 1].set_title("2. ROI Original RGB")

    axes[0, 2].imshow(roi_r, cmap="gray")
    axes[0, 2].set_title("3. ROI Canal R")

    axes[1, 0].imshow(mascara_venas, cmap="gray")
    axes[1, 0].set_title(f"4. Máscara de venas (Black-Hat G, k={K_BLACKHAT})")

    axes[1, 1].imshow(r_limpio, cmap="gray")
    axes[1, 1].set_title(f"5. Canal R limpio (cierre selectivo k={K_CLOSE})")

    axes[1, 2].imshow(roi_gt, cmap="gray", vmin=0, vmax=2)
    axes[1, 2].set_title(f"6. Mask real ({MASK_PATH.name} - Ground Truth)")

    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
