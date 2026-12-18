"""Pipeline de localización y segmentación del disco óptico y la copa.
1. Localizacion aproximada del disco optico por umbralizacion de intensidad y recorte de ROI.
2. Extraccion del canal R y deteccion de venas mediante Black-Hat sobre G.
3. Limpieza selectiva de venas en R (cierre morfologico k=41) y relleno del borde negro FOV.
4. Recentrado y radio inicial adaptativo mediante Otsu morfologico con validacion anatomica.
5. Segmentación del disco mediante snake exterior.
6. Segmentación de la copa mediante limpieza de vasos en verde y snake expansivo.

Uso:
    python main.py
"""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.segmentation import active_contour

from segmentacion_copa import cdr_vertical, segmentar_copa, segmentar_copa_snake


# --- Parametros ajustables ---
IMAGE_ID = "g0017"
IMAGE_PATH = Path(f"dataset_split/train/Images/{IMAGE_ID}.jpg")
MASK_PATH = Path(f"dataset_split/train/Masks/{IMAGE_ID}.png")
ROI_SIZE = 600  # Tamano de la ROI cuadrada en pixeles

# Localizacion inicial del disco (umbralizacion por intensidad en escala de grises)
GAUSSIAN_KSIZE = 101
GAUSSIAN_SIGMA = 25
FRACCION_UMBRAL_INTENSIDAD = 0.90

# Deteccion y limpieza selectiva de venas
K_BLACKHAT = 21       # Kernel eliptico para Black-Hat sobre el canal G
PERCENTIL_VENAS = 90  # Percentil para umbralizar la mascara de venas
K_CLOSE = 41          # Kernel eliptico para cerrar venas en R

# Relleno del borde negro del campo de vision (FOV)
FOV_UMBRAL_NEGRO = 5  # Pixeles <= 5 se consideran fuera del ojo (fondo negro FOV)
FOV_DILATE_KSIZE = 9  # Dilatacion para eliminar tambien la franja de transicion

# Recentrado adaptativo con Otsu morfologico (con validacion anatomica)
OTSU_BLUR_KSIZE = 21
OTSU_MORPH_KSIZE = 15
OTSU_AREA_MIN = 5000
OTSU_RADIO_MIN = 90.0
OTSU_RADIO_MAX = 195.0
OTSU_SHIFT_MAX = 80.0
SNAKE_MARGEN_RADIO = 25.0  # Margen exterior respecto al radio estimado por Otsu
SNAKE_RADIO_MIN = 155.0
SNAKE_RADIO_MAX = 215.0
SNAKE_RADIO_DEFAULT = 205.0

# Modelo deformable (Snake de Kass contrayendo desde fuera)
SNAKE_N_PUNTOS = 120
SNAKE_BLUR_SIGMA = 10
SNAKE_ALPHA = 0.002   # Elasticidad (contraccion suave)
SNAKE_BETA = 25.0     # Rigidez (curva suave y ovalada)
SNAKE_W_LINE = -12.0  # Repulsion frente al interior brillante (evita colarse a la copa)
SNAKE_W_EDGE = 300.0  # Atraccion al gradiente del borde del disco
SNAKE_GAMMA = 0.01
SNAKE_MAX_ITER = 400


def localizar_disco_optico(imagen_rgb: np.ndarray) -> tuple[int, int]:
    """Estima el centro (cx, cy) del disco optico mediante umbralizacion por intensidad."""
    intensidad = cv2.cvtColor(imagen_rgb, cv2.COLOR_RGB2GRAY)
    intensidad_suavizada = cv2.GaussianBlur(
        intensidad, (GAUSSIAN_KSIZE, GAUSSIAN_KSIZE), sigmaX=GAUSSIAN_SIGMA
    )

    umbral_intensidad = float(intensidad_suavizada.max()) * FRACCION_UMBRAL_INTENSIDAD
    _, mascara_brillo = cv2.threshold(
        intensidad_suavizada, umbral_intensidad, 255, cv2.THRESH_BINARY
    )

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


def rellenar_borde_fov(canal: np.ndarray) -> np.ndarray:
    """Rellena los pixeles negros fuera del ojo (FOV) con la mediana de la retina valida.

    Evita que el salto brusco de 0 a retina genere un borde artificial que atraiga al Snake.
    """
    mascara_fov = canal <= FOV_UMBRAL_NEGRO
    if not np.any(mascara_fov):
        return canal.copy()

    kernel = np.ones((FOV_DILATE_KSIZE, FOV_DILATE_KSIZE), dtype=np.uint8)
    mascara_fov_dil = cv2.dilate(mascara_fov.astype(np.uint8), kernel) > 0
    validos = canal[~mascara_fov_dil]
    if validos.size == 0:
        return canal.copy()

    salida = canal.copy()
    salida[mascara_fov_dil] = int(np.median(validos))
    return salida


def estimar_inicializacion_disco(
    r_sin_fov: np.ndarray, centro_roi: tuple[int, int]
) -> tuple[float, float, float, np.ndarray, bool]:
    """Recalcula el centro y radio inicial del disco usando Otsu sobre r_limpio sin venas.

    Aplica validacion anatomica (tamano y desplazamiento razonables): si Otsu se fusiona
    con el fondo por iluminacion irregular, mantiene el centro de la ROI y radio por defecto.
    """
    r_suave = cv2.GaussianBlur(r_sin_fov, (OTSU_BLUR_KSIZE, OTSU_BLUR_KSIZE), sigmaX=5)
    _, mask_otsu = cv2.threshold(r_suave, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    k_morph = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (OTSU_MORPH_KSIZE, OTSU_MORPH_KSIZE)
    )
    mask_otsu = cv2.morphologyEx(mask_otsu, cv2.MORPH_OPEN, k_morph)
    mask_otsu = cv2.morphologyEx(mask_otsu, cv2.MORPH_CLOSE, k_morph)

    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask_otsu)
    rcx, rcy = float(centro_roi[0]), float(centro_roi[1])

    if num_labels <= 1:
        return rcx, rcy, SNAKE_RADIO_DEFAULT, mask_otsu, False

    candidatos = [
        lbl for lbl in range(1, num_labels) if stats[lbl, cv2.CC_STAT_AREA] >= OTSU_AREA_MIN
    ]
    if not candidatos:
        candidatos = list(range(1, num_labels))

    mejor = min(
        candidatos,
        key=lambda lbl: float(np.hypot(centroids[lbl][0] - rcx, centroids[lbl][1] - rcy)),
    )
    cx_d, cy_d = float(centroids[mejor][0]), float(centroids[mejor][1])
    r_eq = float(np.sqrt(stats[mejor, cv2.CC_STAT_AREA] / np.pi))
    desplazamiento = float(np.hypot(cx_d - rcx, cy_d - rcy))

    if OTSU_RADIO_MIN <= r_eq <= OTSU_RADIO_MAX and desplazamiento <= OTSU_SHIFT_MAX:
        r_init = float(np.clip(r_eq + SNAKE_MARGEN_RADIO, SNAKE_RADIO_MIN, SNAKE_RADIO_MAX))
        return cx_d, cy_d, r_init, mask_otsu, True

    return rcx, rcy, SNAKE_RADIO_DEFAULT, mask_otsu, False


def deformar_snake(
    r_sin_fov: np.ndarray, init: np.ndarray, *, w_line: float = SNAKE_W_LINE
) -> np.ndarray:
    """Ajusta una curva inicial cerrada al canal rojo preprocesado."""
    r_norm = cv2.normalize(r_sin_fov.astype(np.float32), None, 0.0, 1.0, cv2.NORM_MINMAX)
    r_suave = np.clip(cv2.GaussianBlur(r_norm, (0, 0), sigmaX=SNAKE_BLUR_SIGMA), 0.0, 1.0)
    return active_contour(
        r_suave,
        init,
        alpha=SNAKE_ALPHA,
        beta=SNAKE_BETA,
        w_line=w_line,
        w_edge=SNAKE_W_EDGE,
        gamma=SNAKE_GAMMA,
        max_num_iter=SNAKE_MAX_ITER,
        boundary_condition="periodic",
    )


def segmentar_disco_snake(
    r_limpio: np.ndarray, centro_roi: tuple[int, int]
) -> dict:
    """Segmenta el disco entero mediante relleno FOV + recentrado validado + Snake (w=-12)."""
    alto, ancho = r_limpio.shape

    r_sin_fov = rellenar_borde_fov(r_limpio)
    cx_d, cy_d, r_init, mask_otsu, recentrado_ok = estimar_inicializacion_disco(
        r_sin_fov, centro_roi
    )

    angulos = np.linspace(0, 2 * np.pi, SNAKE_N_PUNTOS, endpoint=False)
    init = np.column_stack([
        np.clip(cy_d + r_init * np.sin(angulos), 5, alto - 6),
        np.clip(cx_d + r_init * np.cos(angulos), 5, ancho - 6),
    ])
    snake = deformar_snake(r_sin_fov, init)

    # Rellenamos el disco entero con valor 1 (gris en escala vmin=0, vmax=2 del Ground Truth)
    mascara_disco = np.zeros((alto, ancho), dtype=np.uint8)
    pts_xy = np.round(snake[:, ::-1]).astype(np.int32)
    cv2.fillPoly(mascara_disco, [pts_xy], 1)

    return {
        "r_sin_fov": r_sin_fov,
        "mask_otsu": mask_otsu,
        "centro_init": (cx_d, cy_d),
        "r_init": r_init,
        "recentrado_ok": recentrado_ok,
        "init": init,
        "snake": snake,
        "mascara_disco": mascara_disco,
    }


def calcular_dice_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> tuple[float, float]:
    """Calcula Dice e IoU entre dos mascaras binarias del disco."""
    pred = pred_mask > 0
    gt = gt_mask > 0
    interseccion = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    suma = pred.sum() + gt.sum()

    dice = (2.0 * interseccion / suma) if suma > 0 else 0.0
    iou = (interseccion / union) if union > 0 else 0.0
    return float(dice), float(iou)


def ejecutar_pipeline_disco(imagen_rgb: np.ndarray) -> dict:
    """Ejecuta el pipeline completo de localizacion y segmentacion del disco sobre una imagen RGB."""
    canal_r, canal_g, _ = cv2.split(imagen_rgb)

    # Localizacion aproximada del disco y recorte de ROI
    cx, cy = localizar_disco_optico(imagen_rgb)
    alto, ancho = canal_r.shape
    x1, y1, x2, y2 = calcular_limites_roi(cx, cy, alto, ancho, ROI_SIZE)

    imagen_con_roi = imagen_rgb.copy()
    cv2.rectangle(imagen_con_roi, (x1, y1), (x2, y2), (0, 255, 0), thickness=12)
    cv2.circle(imagen_con_roi, (cx, cy), radius=20, color=(0, 255, 0), thickness=-1)

    roi_rgb = imagen_rgb[y1:y2, x1:x2]
    roi_r = canal_r[y1:y2, x1:x2]
    roi_g = canal_g[y1:y2, x1:x2]

    # Deteccion de venas con Black-Hat sobre G y limpieza selectiva en R
    kernel_bh = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (K_BLACKHAT, K_BLACKHAT))
    blackhat_g = cv2.morphologyEx(roi_g, cv2.MORPH_BLACKHAT, kernel_bh)
    mascara_venas = (blackhat_g > np.percentile(blackhat_g, PERCENTIL_VENAS)).astype(np.uint8) * 255
    r_limpio = limpiar_venas_selectivo(roi_r, mascara_venas, ksize=K_CLOSE)

    # Segmentacion del disco entero con relleno FOV + recentrado validado + Snake (w=-12)
    centro_en_roi = (cx - x1, cy - y1)
    res_snake = segmentar_disco_snake(r_limpio, centro_en_roi)

    return {
        "centro_img": (cx, cy),
        "roi_box": (x1, y1, x2, y2),
        "imagen_con_roi": imagen_con_roi,
        "roi_rgb": roi_rgb,
        "roi_r": roi_r,
        "roi_g": roi_g,
        "mascara_venas": mascara_venas,
        "r_limpio": r_limpio,
        **res_snake,
    }


def ejecutar_pipeline(imagen_rgb: np.ndarray, *, copa_elipse: bool = False) -> dict:
    """Predice disco y copa y calcula el CDR vertical a partir de la imagen."""
    disco = ejecutar_pipeline_disco(imagen_rgb)
    if copa_elipse:
        copa = segmentar_copa(disco["roi_g"], disco["mascara_disco"])
    else:
        copa = segmentar_copa_snake(disco["roi_g"], disco["mascara_disco"], disco["mascara_venas"])
    cdr = cdr_vertical(copa["mascara_copa"], disco["mascara_disco"])
    return {**disco, **copa, "cdr": cdr}


def main() -> None:
    parser = argparse.ArgumentParser(description="Segmenta el disco y la copa en una retinografía.")
    parser.add_argument("--imagen", type=Path, help="retinografía de entrada")
    parser.add_argument("--mascara", type=Path, help="referencia opcional para calcular Dice e IoU")
    parser.add_argument("--copa-elipse", action="store_true", help="usa la alternativa de Otsu y elipse")
    args = parser.parse_args()
    ruta_imagen = args.imagen or IMAGE_PATH
    ruta_gt = args.mascara
    if ruta_gt is None and args.imagen is None and MASK_PATH.is_file():
        ruta_gt = MASK_PATH

    imagen_bgr = cv2.imread(str(ruta_imagen), cv2.IMREAD_COLOR)
    if imagen_bgr is None:
        raise FileNotFoundError(f"No se pudo cargar la imagen: {ruta_imagen}")

    imagen_rgb = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB)
    res = ejecutar_pipeline(imagen_rgb, copa_elipse=args.copa_elipse)

    segmentacion = res["mascara_disco"] + res["mascara_copa"].astype(np.uint8)
    titulo_resultado = "Disco y copa estimados"
    titulo_gt = "Sin máscara de referencia"
    roi_gt = np.zeros_like(segmentacion)
    cdr = res["cdr"]
    cdr_texto = f"{cdr:.3f}" if cdr is not None else "no disponible"
    metodo_copa = "Otsu y elipse" if args.copa_elipse else "Snake expansivo"
    print(f"{ruta_imagen.name} | {metodo_copa} | CDR vertical estimado = {cdr_texto}")

    x1, y1, x2, y2 = res["roi_box"]
    if ruta_gt is not None:
        mascara_gt = cv2.imread(str(ruta_gt), cv2.IMREAD_GRAYSCALE)
        if mascara_gt is None:
            raise FileNotFoundError(f"No se pudo cargar la máscara: {ruta_gt}")
        if mascara_gt.shape != imagen_rgb.shape[:2]:
            raise ValueError(f"La máscara y la imagen tienen tamaños distintos: {ruta_gt}")
        roi_gt = mascara_gt[y1:y2, x1:x2]
        titulo_gt = "Máscara de referencia"
        estimada = np.zeros_like(mascara_gt)
        estimada[y1:y2, x1:x2] = segmentacion
        dice_disco, iou_disco = calcular_dice_iou(estimada > 0, mascara_gt > 0)
        dice_copa, iou_copa = calcular_dice_iou(estimada == 2, mascara_gt == 2)
        cdr_gt = cdr_vertical(mascara_gt == 2, mascara_gt > 0)
        print(f"Disco | Dice = {dice_disco:.3f} | IoU = {iou_disco:.3f}")
        print(f"Copa  | Dice = {dice_copa:.3f} | IoU = {iou_copa:.3f}")
        if cdr_gt is not None:
            print(f"CDR vertical de referencia = {cdr_gt:.3f}")
            if cdr is not None:
                print(f"Error absoluto del CDR = {abs(cdr - cdr_gt):.3f}")
        titulo_resultado += f"\nDice disco {dice_disco:.3f} · copa {dice_copa:.3f}"

    estado_rec = "Otsu validado" if res["recentrado_ok"] else "centro ROI (fallback)"

    # Visualizaciones intermedias
    vis_otsu = cv2.cvtColor(res["mask_otsu"], cv2.COLOR_GRAY2RGB)
    cx_i, cy_i = int(round(res["centro_init"][0])), int(round(res["centro_init"][1]))
    cv2.circle(vis_otsu, (cx_i, cy_i), radius=8, color=(255, 60, 60), thickness=-1)
    cv2.circle(
        vis_otsu, (cx_i, cy_i), radius=int(round(res["r_init"])), color=(255, 60, 60), thickness=2
    )

    r_con_snake = cv2.cvtColor(res["r_sin_fov"], cv2.COLOR_GRAY2RGB)
    pts_init = np.round(res["init"][:, ::-1]).astype(np.int32)
    pts_final = np.round(res["snake"][:, ::-1]).astype(np.int32)
    cv2.polylines(r_con_snake, [pts_init], isClosed=True, color=(255, 60, 60), thickness=2)
    cv2.polylines(r_con_snake, [pts_final], isClosed=True, color=(0, 255, 0), thickness=3)

    paneles_disco = (
        ("Localización y ROI", res["imagen_con_roi"], {}),
        ("ROI original", res["roi_rgb"], {}),
        ("Canal rojo", res["roi_r"], {}),
        ("Máscara de venas", res["mascara_venas"], {}),
        ("Rojo limpio y relleno del FOV", res["r_sin_fov"], {}),
        (f"Inicialización del disco\n{estado_rec}, r={res['r_init']:.0f}px", vis_otsu, {}),
        ("Snake del disco", r_con_snake, {}),
    )
    if args.copa_elipse:
        umbral = res["umbral_copa"] if res["umbral_copa"] is not None else "—"
        paneles_copa = (
            ("Verde con cierre", res["verde_cerrado"], {}),
            (f"Copa por Otsu · umbral {umbral}", res["copa_otsu"], {}),
            ("Copa trasladada al centro del disco", res["copa_recentrada"], {}),
        )
    else:
        verde_disco = np.where(res["mascara_disco"] > 0, res["roi_g"], 0)
        semilla_copa = cv2.cvtColor(res["mask_otsu_copa"], cv2.COLOR_GRAY2RGB)
        copa_con_venas = cv2.cvtColor(res["g_en_disco"], cv2.COLOR_GRAY2RGB)
        copa_con_venas[res["venas_en_disco"]] = (220, 55, 55)
        contornos_rgb = res["roi_rgb"].copy()
        cv2.polylines(contornos_rgb, [pts_final], True, (0, 255, 0), 3)
        if res["snake_copa"].size:
            pts_semilla = np.rint(res["init_copa"][:, ::-1]).astype(np.int32)
            pts_copa = np.rint(res["snake_copa"][:, ::-1]).astype(np.int32)
            cv2.polylines(semilla_copa, [pts_semilla], True, (255, 60, 60), 2)
            cv2.polylines(copa_con_venas, [pts_copa], True, (0, 255, 255), 3)
            cv2.polylines(contornos_rgb, [pts_copa], True, (0, 255, 255), 3)
        paneles_copa = (
            ("Verde dentro del disco", verde_disco, {}),
            ("Verde con relleno de vasos y cierre", res["g_en_disco"], {}),
            ("Brillo y distancia al borde", res["mapa_copa"], {}),
            ("Otsu y semilla de la copa", semilla_copa, {}),
            ("Snake de la copa sobre los vasos", copa_con_venas, {}),
            ("Contornos del disco y la copa", contornos_rgb, {}),
        )
    paneles = paneles_disco + paneles_copa + (
        (titulo_resultado, segmentacion, {"vmin": 0, "vmax": 2}),
        (titulo_gt, roi_gt, {"vmin": 0, "vmax": 2}),
    )
    columnas = len(paneles) // 3
    fig, axes = plt.subplots(3, columnas, figsize=(4 * columnas, 11))
    fig.suptitle(f"{ruta_imagen.name} · Disco óptico y copa · CDR {cdr_texto}", fontsize=15)
    for ax, (titulo, imagen, opciones) in zip(axes.flat, paneles):
        ax.imshow(imagen, cmap="gray", **opciones)
        ax.set_title(titulo)
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


if __name__ == "__main__":
    main()
