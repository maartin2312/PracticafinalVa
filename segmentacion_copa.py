"""Segmentación de la copa a partir del canal verde y el disco predicho."""

import cv2
import numpy as np
from scipy.interpolate import RectBivariateSpline


# Parámetros de la variante de snake expansivo.
COPA_VENA_AREA_MIN = 120
COPA_VENA_DILATE_K = 5
COPA_INPAINT_RADIO = 9
COPA_K_CLOSE = 55
COPA_PESO_DIST = 0.35
COPA_SNAKE_PUNTOS = 80
COPA_RADIO_SEMILLA = 25.0
COPA_SNAKE_ALPHA = 0.005
COPA_SNAKE_BETA = 20.0
COPA_SNAKE_W_EDGE = 6.0
COPA_SNAKE_BALLOON = 3.0
COPA_EMPUJE_VENA = 0.8
COPA_DIST_MIN_CRUCE = 0.25
COPA_SNAKE_GAMMA = 0.01
COPA_SNAKE_MAX_ITER = 180


def extraer_copa_otsu(intensidad, disco, semilla, zona_histograma=None):
    """Calcula el umbral en la zona elegida y lo aplica dentro del disco."""
    muestra = disco if zona_histograma is None else zona_histograma
    pixeles_disco = intensidad[muestra].reshape(-1, 1)
    if not pixeles_disco.size:
        return None, np.zeros_like(disco, dtype=bool)
    umbral, _ = cv2.threshold(pixeles_disco, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    clara = disco & (intensidad > umbral)
    _, etiquetas = cv2.connectedComponents(clara.astype(np.uint8), connectivity=8)
    return int(umbral), (etiquetas == etiquetas[semilla]) & clara


def centroide(mascara):
    momento = cv2.moments(mascara.astype(np.uint8), binaryImage=True)
    if not momento["m00"]:
        return None
    return np.array([momento["m10"], momento["m01"]]) / momento["m00"]


def recentrar(copa, disco, destino):
    """Traslada la máscara manteniendo su forma y limitándola al disco."""
    origen = centroide(copa)
    if origen is None or destino is None:
        return np.zeros_like(disco, dtype=bool)
    dx, dy = destino - origen
    matriz = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    trasladada = cv2.warpAffine(
        copa.astype(np.uint8), matriz, disco.shape[::-1], flags=cv2.INTER_NEAREST,
    )
    return (trasladada > 0) & disco


def otsu_verde_con_cierre(verde, disco):
    """Atenúa vasos en el verde y obtiene la componente clara de la semilla."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    verde_cerrado = cv2.morphologyEx(verde, cv2.MORPH_CLOSE, kernel)
    suave = cv2.GaussianBlur(verde_cerrado, (0, 0), sigmaX=4)
    _, _, _, (sx, sy) = cv2.minMaxLoc(suave, mask=disco.astype(np.uint8))
    umbral, copa = extraer_copa_otsu(suave, disco, (sy, sx))
    return verde_cerrado, umbral, copa


def elipse_centrada(copa, disco, centro):
    """Conserva el área de la copa y la orientación de sus ejes principales."""
    filas, columnas = np.nonzero(copa)
    if not filas.size or centro is None:
        return np.zeros_like(disco, dtype=bool)
    radio = np.sqrt(filas.size / np.pi)
    rotacion = np.eye(2)
    proporcion = 1.0
    if filas.size > 1:
        coordenadas = np.column_stack((columnas, filas))
        varianzas, rotacion = np.linalg.eigh(np.cov(coordenadas.T, bias=True))
        proporcion = np.sqrt(max(varianzas[1], 1) / max(varianzas[0], 1))

    y, x = np.ogrid[:copa.shape[0], :copa.shape[1]]
    dx, dy = x - centro[0], y - centro[1]
    menor = radio / np.sqrt(proporcion)
    mayor = radio * np.sqrt(proporcion)
    distancia = ((dx * rotacion[0, 0] + dy * rotacion[1, 0]) / menor) ** 2
    distancia += ((dx * rotacion[0, 1] + dy * rotacion[1, 1]) / mayor) ** 2

    # Reducir uniformemente la elipse si de otro modo cruzaría el borde del disco.
    borde_exterior = distancia[~disco].min(initial=np.inf)
    return distancia < borde_exterior if borde_exterior <= 1 else distancia <= 1


def segmentar_copa(verde, mascara_disco):
    """Devuelve las etapas de Otsu, recentrado y ajuste elíptico sin referencia."""
    disco = mascara_disco > 0
    verde_cerrado, umbral, otsu = otsu_verde_con_cierre(verde, disco)
    centro = centroide(disco)
    recentrada = recentrar(otsu, disco, centro)
    return {
        "verde_cerrado": verde_cerrado,
        "umbral_copa": umbral,
        "copa_otsu": otsu,
        "copa_recentrada": recentrada,
        "mascara_copa": elipse_centrada(recentrada, disco, centro),
    }


def preparar_venas_en_disco(
    mascara_venas: np.ndarray, disc_bool: np.ndarray
) -> np.ndarray:
    """Filtra motas pequenas de la mascara de venas dentro del disco y dilata ligeramente."""
    venas_disco = np.where(disc_bool, mascara_venas, 0).astype(np.uint8)
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(venas_disco)
    limpia = np.zeros_like(venas_disco)
    for lbl in range(1, num_l):
        if stats[lbl, cv2.CC_STAT_AREA] >= COPA_VENA_AREA_MIN:
            limpia[labels == lbl] = 255
    k_dil = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (COPA_VENA_DILATE_K, COPA_VENA_DILATE_K)
    )
    return cv2.dilate(limpia, k_dil) > 0


def inpaint_venas_en_disco(
    roi_g: np.ndarray, venas_bool: np.ndarray, disc_bool: np.ndarray
) -> np.ndarray:
    """Rellena las venas en el canal G mediante inpainting recortado a la caja del disco."""
    ys, xs = np.where(disc_bool)
    if ys.size == 0 or not np.any(venas_bool):
        return roi_g.copy()
    y1, y2 = max(0, int(ys.min()) - 15), min(roi_g.shape[0], int(ys.max()) + 16)
    x1, x2 = max(0, int(xs.min()) - 15), min(roi_g.shape[1], int(xs.max()) + 16)

    sub_g = roi_g[y1:y2, x1:x2]
    sub_mask = venas_bool[y1:y2, x1:x2].astype(np.uint8) * 255
    salida = roi_g.copy()
    salida[y1:y2, x1:x2] = cv2.inpaint(
        sub_g, sub_mask, inpaintRadius=COPA_INPAINT_RADIO, flags=cv2.INPAINT_TELEA
    )
    return salida


def segmentar_copa_snake(
    roi_g: np.ndarray, mascara_disco: np.ndarray, mascara_venas: np.ndarray
) -> dict:
    """Segmenta la copa optica paso a paso DENTRO de la mascara del disco ya calculada:
    1. Filtrado de la mascara de venas en el disco, inpainting y cierre morfologico en G.
    2. Normalizacion interna y combinacion con distancia al borde del disco.
    3. Otsu dentro del disco para hallar la zona mas brillante y lanzar la semilla.
    4. Snake expansivo con cruce de venas restringido al interior del disco.
    """
    alto, ancho = roi_g.shape
    disc_bool = mascara_disco > 0
    if not disc_bool.any() or min(alto, ancho) < 3:
        vacia = np.zeros_like(roi_g)
        curva = np.empty((0, 2), dtype=float)
        return {
            "venas_en_disco": vacia.astype(bool),
            "g_en_disco": vacia,
            "mapa_copa": vacia.astype(float),
            "mask_otsu_copa": vacia,
            "centro_copa_init": None,
            "thr_otsu_copa": None,
            "init_copa": curva,
            "snake_copa": curva,
            "mascara_copa": vacia,
        }

    # Paso 1: Limpiar venas reales en el disco (inpainting + cierre morfologico) y recortar al disco
    venas_en_disco = preparar_venas_en_disco(mascara_venas, disc_bool)
    g_inpaint = inpaint_venas_en_disco(roi_g, venas_en_disco, disc_bool)

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (COPA_K_CLOSE, COPA_K_CLOSE))
    g_limpio = cv2.morphologyEx(g_inpaint, cv2.MORPH_CLOSE, k_close)
    g_suave = cv2.GaussianBlur(g_limpio, (15, 15), sigmaX=4)

    g_en_disco = np.zeros_like(g_suave)
    g_en_disco[disc_bool] = g_suave[disc_bool]

    # Paso 2: Normalizar el brillo SOLO con el rango interno del disco + distancia al borde
    vals = g_suave[disc_bool].astype(np.float64)
    vmin, vmax = float(np.percentile(vals, 2)), float(np.percentile(vals, 99.5))
    if vmax <= vmin:
        vmax = vmin + 1.0
    g_norm = np.clip((g_suave.astype(np.float64) - vmin) / (vmax - vmin), 0.0, 1.0)
    g_norm[~disc_bool] = 0.0

    dist = cv2.distanceTransform(disc_bool.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float64)
    dist_norm = dist / max(1e-6, float(dist.max()))
    mapa_copa = (1.0 - COPA_PESO_DIST) * g_norm + COPA_PESO_DIST * dist_norm
    mapa_copa[~disc_bool] = 0.0

    # Paso 3: Otsu estrictamente dentro del disco para localizar la zona mas brillante (semilla)
    vals_u8 = np.clip(mapa_copa[disc_bool] * 255.0, 0, 255).astype(np.uint8)
    thr_otsu_u8, _ = cv2.threshold(
        vals_u8.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    thr_otsu = thr_otsu_u8 / 255.0

    mask_otsu_copa = ((mapa_copa >= thr_otsu) & disc_bool).astype(np.uint8) * 255
    num_l, _, stats, centroids = cv2.connectedComponentsWithStats(mask_otsu_copa)
    if num_l > 1:
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        cx_c, cy_c = float(centroids[best][0]), float(centroids[best][1])
    else:
        ys, xs = np.where(disc_bool)
        cx_c, cy_c = float(xs.mean()), float(ys.mean())

    # Paso 4: Snake expansivo con cruce de venas (en el interior seguro del disco)
    mapa_suave = cv2.GaussianBlur(mapa_copa, (0, 0), sigmaX=6)
    gx = cv2.Sobel(mapa_suave, cv2.CV_64F, 1, 0, ksize=3) / 4.0
    gy = cv2.Sobel(mapa_suave, cv2.CV_64F, 0, 1, ksize=3) / 4.0
    edge = np.hypot(gx, gy)
    edge[~disc_bool] = 0.0
    edge /= max(1e-6, float(np.percentile(edge[disc_bool], 99.0)))

    intp_e = RectBivariateSpline(np.arange(ancho), np.arange(alto), edge.T, kx=2, ky=2, s=0)
    intp_i = RectBivariateSpline(np.arange(ancho), np.arange(alto), mapa_suave.T, kx=2, ky=2, s=0)

    # Zona donde permitimos cruzar venas sin salirse hacia el borde externo del disco
    zona_cruce_venas = venas_en_disco & (dist_norm >= COPA_DIST_MIN_CRUCE)

    angulos = np.linspace(0, 2 * np.pi, COPA_SNAKE_PUNTOS, endpoint=False)
    x = np.clip(cx_c + COPA_RADIO_SEMILLA * np.cos(angulos), 5, ancho - 6).astype(np.float64)
    y = np.clip(cy_c + COPA_RADIO_SEMILLA * np.sin(angulos), 5, alto - 6).astype(np.float64)
    init_copa = np.column_stack([y.copy(), x.copy()])

    eye_n = np.eye(COPA_SNAKE_PUNTOS, dtype=np.float64)
    a = np.roll(eye_n, -1, axis=0) + np.roll(eye_n, -1, axis=1) - 2.0 * eye_n
    b = (
        np.roll(eye_n, -2, axis=0)
        + np.roll(eye_n, -2, axis=1)
        - 4.0 * np.roll(eye_n, -1, axis=0)
        - 4.0 * np.roll(eye_n, -1, axis=1)
        + 6.0 * eye_n
    )
    inv = np.linalg.inv(-COPA_SNAKE_ALPHA * a + COPA_SNAKE_BETA * b + COPA_SNAKE_GAMMA * eye_n)

    for _ in range(COPA_SNAKE_MAX_ITER):
        tx = np.roll(x, -1) - np.roll(x, 1)
        ty = np.roll(y, -1) - np.roll(y, 1)
        norma = np.hypot(tx, ty) + 1e-8
        nx, ny = ty / norma, -tx / norma

        presion = COPA_SNAKE_BALLOON * (intp_i(x, y, grid=False) - thr_otsu)
        fx_e = COPA_SNAKE_W_EDGE * intp_e(x, y, dx=1, grid=False)
        fy_e = COPA_SNAKE_W_EDGE * intp_e(x, y, dy=1, grid=False)

        # Si un nodo cae sobre una vena, mantener empuje ponderado por |nx| para cruzar el tronco
        # vascular vertical sin deslizarse hacia arriba/abajo por las venas de los polos (CDR)
        yi = np.clip(np.round(y).astype(int), 0, alto - 1)
        xi = np.clip(np.round(x).astype(int), 0, ancho - 1)
        en_vena = zona_cruce_venas[yi, xi]
        if np.any(en_vena):
            peso_h = np.abs(nx[en_vena])
            empuje = COPA_EMPUJE_VENA * peso_h
            presion[en_vena] = np.maximum(presion[en_vena], empuje)
            atenuacion_borde = np.clip(1.0 - peso_h, 0.0, 1.0)
            fx_e[en_vena] *= atenuacion_borde
            fy_e[en_vena] *= atenuacion_borde

        fx = fx_e + presion * nx
        fy = fy_e + presion * ny

        xn = inv @ (COPA_SNAKE_GAMMA * x + fx)
        yn = inv @ (COPA_SNAKE_GAMMA * y + fy)

        dx = 1.5 * np.tanh((xn - x) / 1.5)
        dy = 1.5 * np.tanh((yn - y) / 1.5)
        x = np.clip(x + dx, 2, ancho - 3)
        y = np.clip(y + dy, 2, alto - 3)

        if np.max(np.abs(dx) + np.abs(dy)) < 0.05:
            break

    snake_copa = np.column_stack([y, x])
    mascara_copa = np.zeros((alto, ancho), dtype=np.uint8)
    cv2.fillPoly(mascara_copa, [np.round(snake_copa[:, ::-1]).astype(np.int32)], 1)
    # Restriccion anatomica: la copa siempre queda contenida dentro del disco
    mascara_copa &= disc_bool.astype(np.uint8)

    return {
        "venas_en_disco": venas_en_disco,
        "g_en_disco": g_en_disco,
        "mapa_copa": mapa_copa,
        "mask_otsu_copa": mask_otsu_copa,
        "centro_copa_init": (cx_c, cy_c),
        "thr_otsu_copa": thr_otsu,
        "init_copa": init_copa,
        "snake_copa": snake_copa,
        "mascara_copa": mascara_copa,
    }


def altura(mascara):
    filas = np.flatnonzero(mascara.any(axis=1))
    return int(filas[-1] - filas[0] + 1) if filas.size else 0


def cdr_vertical(copa, disco):
    alto_copa, alto_disco = altura(copa), altura(disco)
    return alto_copa / alto_disco if alto_copa and alto_disco else None
