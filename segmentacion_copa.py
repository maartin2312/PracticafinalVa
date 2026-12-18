"""Segmentación de la copa a partir del canal verde y el disco predicho."""

import cv2
import numpy as np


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


def altura(mascara):
    filas = np.flatnonzero(mascara.any(axis=1))
    return int(filas[-1] - filas[0] + 1) if filas.size else 0


def cdr_vertical(copa, disco):
    alto_copa, alto_disco = altura(copa), altura(disco)
    return alto_copa / alto_disco if alto_copa and alto_disco else None
