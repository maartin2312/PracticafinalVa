"""Compara dos inicializaciones del snake para segmentar el disco en train."""

import argparse

import cv2
import matplotlib.pyplot as plt
import numpy as np

from prueba_snake import (
    ROI_SIZE,
    TRAIN_DIR,
    calcular_limites_roi,
    expandir_desde_centro,
    localizar_disco_optico,
    metricas,
    segmentar_disco,
)


def centro_brillante(rojo, centro):
    """Busca un máximo suavizado cerca del centro estimado por el localizador."""
    suave = cv2.GaussianBlur(rojo, (0, 0), sigmaX=16)
    busqueda = np.zeros(rojo.shape, dtype=np.uint8)
    cv2.circle(busqueda, centro, 120, 1, thickness=cv2.FILLED)
    _, _, _, posicion = cv2.minMaxLoc(suave, mask=busqueda)
    return posicion


def contraste_del_borde(suave, mascara):
    """Mide cuánto más brillante es el interior inmediato que el exterior."""
    if mascara is None or not mascara.any():
        return -np.inf
    binaria = mascara.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    interior = mascara & (cv2.erode(binaria, kernel) == 0)
    exterior = ~mascara & (cv2.dilate(binaria, kernel) != 0)
    if not interior.any() or not exterior.any():
        return -np.inf
    return float(suave[interior].mean() - suave[exterior].mean())


def mostrar(nombre, roi, referencia, semilla, candidatos, dice, elegido):
    fig, ejes = plt.subplots(1, 3, figsize=(12, 4))
    for eje, titulo, mascara, color in zip(
        ejes, ("Referencia", "Snake con Hough 22", "Snake desde el máximo"),
        (referencia, *candidatos), ("cyan", "yellow", "magenta"),
    ):
        eje.imshow(roi)
        if mascara is not None and mascara.any():
            eje.contour(mascara, levels=[0.5], colors=[color])
        eje.set_title(titulo)
        eje.axis("off")
    ejes[2].contour(semilla, levels=[0.5], colors=["yellow"], linestyles="dashed")
    ejes[1].set_title(f"Snake con Hough 22 · Dice {dice[0]:.3f}")
    ejes[2].set_title(f"Snake desde el máximo · Dice {dice[1]:.3f}")
    fig.suptitle(f"{nombre} · Selección por contraste: {elegido}")
    fig.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imagen", metavar="ID", help="muestra la comparación para una imagen de train")
    args = parser.parse_args()
    rutas = sorted((TRAIN_DIR / "Images").glob("*.jpg"))
    if args.imagen:
        rutas = [ruta for ruta in rutas if ruta.stem == args.imagen]
    if not rutas:
        parser.error("no se encontraron imágenes de train para la selección")

    resultados = []
    nombres = ("Hough", "expansión")
    print("Imagen | Dice Hough+snake | Dice expansión | Elegido por contraste | Dice elegido | Mayor Dice")
    for ruta in rutas:
        bgr = cv2.imread(str(ruta))
        gt = cv2.imread(str(TRAIN_DIR / "Masks" / f"{ruta.stem}.png"), cv2.IMREAD_GRAYSCALE)
        if bgr is None or gt is None:
            raise RuntimeError(f"No se pudo leer la imagen o la máscara de {ruta.stem}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        cx, cy = localizar_disco_optico(rgb)
        x1, y1, x2, y2 = calcular_limites_roi(cx, cy, *gt.shape, ROI_SIZE)
        roi = rgb[y1:y2, x1:x2]
        rojo = roi[:, :, 0]
        centro = (cx - x1, cy - y1)

        _, hough = segmentar_disco(rojo, centro, umbral_hough=22)
        semilla, expansion = expandir_desde_centro(rojo, centro_brillante(rojo, centro))
        candidatos = (hough, expansion)
        suave = cv2.GaussianBlur(rojo, (0, 0), sigmaX=4)
        elegido = int(np.argmax([contraste_del_borde(suave, mascara) for mascara in candidatos]))

        referencia = gt > 0
        dice = []
        errores = []
        for mascara in candidatos:
            prediccion = np.zeros_like(referencia)
            if mascara is not None:
                prediccion[y1:y2, x1:x2] = mascara
            valor, altura = metricas(prediccion, referencia)
            dice.append(valor)
            errores.append(altura)
        mejor = int(np.argmax(dice))
        resultados.append((dice, errores, elegido, mejor))
        print(f"{ruta.stem} | {dice[0]:.3f} | {dice[1]:.3f} | "
              f"{nombres[elegido]} | {dice[elegido]:.3f} | {dice[mejor]:.3f}")

        if args.imagen:
            mostrar(ruta.stem, roi, referencia[y1:y2, x1:x2], semilla, candidatos, dice, nombres[elegido])

    print(f"Imágenes evaluadas: {len(resultados)}")
    for nombre, indices in (
        ("Hough + snake", [0] * len(resultados)),
        ("Expansión desde máximo", [1] * len(resultados)),
        ("Selección por contraste", [fila[2] for fila in resultados]),
        ("Máximo Dice con referencia", [fila[3] for fila in resultados]),
    ):
        valores = [fila[0][i] for fila, i in zip(resultados, indices)]
        alturas = [fila[1][i] for fila, i in zip(resultados, indices) if fila[1][i] is not None]
        error = f"{np.mean(alturas):.1f} px ({len(alturas)} imágenes)" if alturas else "sin máscaras"
        print(f"{nombre} | Dice medio {np.mean(valores):.3f} | Error medio de altura {error}")
    print(f"Expansión elegida por contraste: {sum(fila[2] for fila in resultados)}")
    print(f"Expansión con mayor Dice: {sum(fila[3] for fila in resultados)}")


if __name__ == "__main__":
    main()
