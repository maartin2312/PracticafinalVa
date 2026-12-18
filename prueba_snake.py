"""Compara el círculo de Hough con un contorno activo para el disco óptico."""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.segmentation import (
    active_contour,
    inverse_gaussian_gradient,
    morphological_geodesic_active_contour,
)

from main import ROI_SIZE, calcular_limites_roi, localizar_disco_optico


TRAIN_DIR = Path(__file__).resolve().parent / "dataset_split" / "train"
WORK_SIZE = 300


def elegir_por_sectores(suave, candidatos):
    """Prioriza círculos con tramos de borde repartidos por el perímetro."""
    bordes = cv2.Canny(suave, 27, 55) > 0
    grad_x = cv2.Sobel(suave, cv2.CV_32F, 1, 0)
    grad_y = cv2.Sobel(suave, cv2.CV_32F, 0, 1)
    magnitud = np.hypot(grad_x, grad_y)
    sectores, muestras = 16, 12
    angulos = np.linspace(0, 2 * np.pi, sectores * muestras, endpoint=False)
    coseno, seno = np.cos(angulos), np.sin(angulos)
    tolerancia = np.arange(-4, 5)[:, None]
    alto, ancho = suave.shape

    def apoyo(circulo):
        cx, cy, radio = circulo
        radios = radio + tolerancia
        xs = np.rint(cx + radios * coseno).astype(int)
        ys = np.rint(cy + radios * seno).astype(int)
        dentro = (xs >= 0) & (xs < ancho) & (ys >= 0) & (ys < alto)
        xs, ys = np.clip(xs, 0, ancho - 1), np.clip(ys, 0, alto - 1)
        # En un borde circular, el gradiente apunta aproximadamente en dirección radial.
        radial = np.abs(grad_x[ys, xs] * coseno + grad_y[ys, xs] * seno)
        alineado = radial >= 0.75 * magnitud[ys, xs]
        apoyado = np.any(dentro & bordes[ys, xs] & alineado, axis=0)
        por_sector = apoyado.reshape(sectores, muestras).mean(axis=1)
        return np.count_nonzero(por_sector >= 0.25), por_sector.mean()

    return max(candidatos, key=apoyo)


def segmentar_disco(rojo, centro, umbral_hough=25, por_sectores=False):
    """Devuelve las máscaras del círculo inicial y del snake, o None si falla Hough."""
    reducido = cv2.resize(rojo, (WORK_SIZE, WORK_SIZE), interpolation=cv2.INTER_AREA)
    suave = cv2.GaussianBlur(reducido, (5, 5), sigmaX=1)
    circulos = cv2.HoughCircles(
        suave, cv2.HOUGH_GRADIENT, dp=1.2, minDist=12,
        param1=55, param2=umbral_hough, minRadius=45, maxRadius=122,
    )
    if circulos is None:
        return None, None

    escala = rojo.shape[0] / WORK_SIZE
    cx, cy = centro
    candidatos = [
        circulo for circulo in circulos[0]
        if np.hypot(circulo[0] * escala - cx, circulo[1] * escala - cy) <= 100
    ]
    if not candidatos:
        return None, None
    inicial = elegir_por_sectores(suave, candidatos) if por_sectores else candidatos[0]

    x, y, radio = inicial
    angulos = np.linspace(0, 2 * np.pi, 160, endpoint=False)
    puntos = np.column_stack((y + radio * np.sin(angulos), x + radio * np.cos(angulos)))
    # skimage representa los puntos como (fila, columna).
    contorno = active_contour(
        suave.astype(np.float64) / 255, puntos,
        alpha=0.006, beta=5, w_line=0, w_edge=4, gamma=0.05,
        max_num_iter=300, convergence=0.04, boundary_condition="periodic",
    )

    circulo = np.zeros(rojo.shape, dtype=np.uint8)
    centro_x, centro_y, radio_roi = np.rint(inicial * escala).astype(int)
    cv2.circle(circulo, (centro_x, centro_y), radio_roi, 1, thickness=cv2.FILLED)
    snake = np.zeros_like(circulo)
    vertices = np.rint(contorno[:, ::-1] * escala).astype(np.int32)
    cv2.fillPoly(snake, [vertices], 1)
    return circulo.astype(bool), snake.astype(bool)


def expandir_desde_centro(rojo, centro):
    """Infla una semilla circular desde el centro del localizador."""
    lado = 200
    reducido = cv2.resize(rojo, (lado, lado), interpolation=cv2.INTER_AREA)
    bordes = inverse_gaussian_gradient(reducido.astype(np.float64) / 255, alpha=150, sigma=5)

    escala = lado / rojo.shape[0]
    centro_reducido = tuple(round(coordenada * escala) for coordenada in centro)
    semilla = np.zeros(reducido.shape, dtype=np.uint8)
    cv2.circle(semilla, centro_reducido, 15, 1, thickness=cv2.FILLED)

    mascara = morphological_geodesic_active_contour(
        bordes, 60, init_level_set=semilla, smoothing=2, threshold=0.5, balloon=1,
    )
    tamano_roi = rojo.shape[::-1]
    semilla = cv2.resize(semilla, tamano_roi, interpolation=cv2.INTER_NEAREST)
    mascara = cv2.resize(mascara.astype(np.uint8), tamano_roi, interpolation=cv2.INTER_NEAREST)
    return semilla.astype(bool), mascara.astype(bool)


def metricas(mascara, referencia):
    dice = 2 * np.count_nonzero(mascara & referencia) / (mascara.sum() + referencia.sum())
    filas = np.flatnonzero(mascara.any(axis=1))
    if not filas.size:
        return float(dice), None
    filas_gt = np.flatnonzero(referencia.any(axis=1))
    error_altura = abs((filas[-1] - filas[0]) - (filas_gt[-1] - filas_gt[0]))
    return float(dice), int(error_altura)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imagen", metavar="ID", help="muestra los contornos de una imagen de train")
    metodo = parser.add_mutually_exclusive_group()
    metodo.add_argument("--expandir", action="store_true", help="prueba la expansión sin Hough")
    metodo.add_argument("--sectores", action="store_true", help="elige el círculo con apoyo de borde por sectores")
    parser.add_argument("--umbral-hough", type=float, default=25, metavar="VOTOS",
                        help="umbral del acumulador para el círculo inicial (por defecto: 25)")
    args = parser.parse_args()
    if not np.isfinite(args.umbral_hough) or args.umbral_hough <= 0:
        parser.error("--umbral-hough debe ser un número positivo")
    rutas = sorted((TRAIN_DIR / "Images").glob("*.jpg"))
    if args.imagen:
        rutas = [ruta for ruta in rutas if ruta.stem == args.imagen]
    if not rutas:
        parser.error("no se encontraron imágenes de train para la selección")

    resultados = []
    sin_circulo = []
    if args.expandir:
        print("Imagen | Dice expansión | Error de altura (px)")
    else:
        print(f"Umbral de Hough (param2): {args.umbral_hough:g}")
        if args.sectores:
            print("Selección del círculo por apoyo de borde en 16 sectores")
        print("Imagen | Dice Hough | Dice snake | Error de altura Hough y snake (px)")
    for ruta in rutas:
        imagen = cv2.imread(str(ruta))
        gt = cv2.imread(str(TRAIN_DIR / "Masks" / f"{ruta.stem}.png"), cv2.IMREAD_GRAYSCALE)
        if imagen is None or gt is None:
            raise RuntimeError(f"No se pudo leer la imagen o la máscara de {ruta.stem}")
        rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
        cx, cy = localizar_disco_optico(rgb)
        x1, y1, x2, y2 = calcular_limites_roi(cx, cy, *gt.shape, ROI_SIZE)
        roi = rgb[y1:y2, x1:x2]
        referencia = gt > 0
        centro = (cx - x1, cy - y1)
        inicial, snake = (
            expandir_desde_centro(roi[:, :, 0], centro) if args.expandir
            else segmentar_disco(roi[:, :, 0], centro, umbral_hough=args.umbral_hough,
                                 por_sectores=args.sectores)
        )
        if args.expandir:
            prediccion = np.zeros_like(referencia)
            prediccion[y1:y2, x1:x2] = snake
            dice, altura = metricas(prediccion, referencia)
            resultados.append((dice, altura))
            print(f"{ruta.stem} | {dice:.3f} | {altura if altura is not None else 'sin altura'}")
        elif inicial is None:
            sin_circulo.append(ruta.stem)
            print(f"{ruta.stem} | sin círculo inicial")
        else:
            prediccion = np.zeros_like(referencia)
            prediccion[y1:y2, x1:x2] = inicial
            dice_hough, altura_hough = metricas(prediccion, referencia)
            prediccion[y1:y2, x1:x2] = snake
            dice_snake, altura_snake = metricas(prediccion, referencia)
            resultados.append((dice_hough, dice_snake, altura_hough, altura_snake))
            print(f"{ruta.stem} | {dice_hough:.3f} | {dice_snake:.3f} | {altura_hough} | {altura_snake}")

        if args.imagen:
            fig, ax = plt.subplots(figsize=(7, 7))
            ax.imshow(roi)
            for mascara, color, etiqueta in (
                (referencia[y1:y2, x1:x2], "cyan", "Referencia"),
                (inicial, "yellow", "Semilla" if args.expandir else "Hough"),
                (snake, "magenta", "Snake expansivo" if args.expandir else "Snake"),
            ):
                if mascara is not None and mascara.any():
                    ax.contour(mascara, levels=[0.5], colors=[color])
                    ax.plot([], [], color=color, label=etiqueta)
            ax.legend()
            ax.set_title(ruta.stem)
            ax.axis("off")
            fig.tight_layout()
            plt.show()

    if args.expandir:
        alturas = [altura for _, altura in resultados if altura is not None]
        print(f"ROI procesadas: {len(rutas)}. Con máscara: {len(alturas)}.")
        print(f"Dice medio global: {np.mean([dice for dice, _ in resultados]):.3f}")
        if alturas:
            print(f"Error medio de altura: {np.mean(alturas):.1f} px")
    elif resultados:
        valores = np.asarray(resultados)
        dice_global = valores[:, :2].sum(axis=0) / len(rutas)
        altura_pareada = valores[:, 2:].mean(axis=0)
        diferencia = valores[:, 1] - valores[:, 0]
        print(f"ROI procesadas: {len(rutas)}. Con círculo inicial: {len(resultados)}.")
        print(f"Dice medio global (Hough, snake): {dice_global[0]:.3f}, {dice_global[1]:.3f}")
        print(f"Error medio de altura en pares: {altura_pareada[0]:.1f}, {altura_pareada[1]:.1f} px")
        print(f"Dice mejora en {sum(diferencia > 0)} y empeora en {sum(diferencia < 0)} imágenes.")
    if sin_circulo:
        print("Sin inicialización:", ", ".join(sin_circulo))


if __name__ == "__main__":
    main()
