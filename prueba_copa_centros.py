"""Compara el centrado de la copa con información de la retinografía."""

import cv2
import numpy as np

from main import calcular_dice_iou, ejecutar_pipeline_disco
from prueba_copa import TRAIN_DIR, buscar_circulo_copa, extraer_copa_otsu_interior
from segmentacion_copa import altura, centroide, otsu_verde_con_cierre, recentrar


def centro_contraste_local(rojo_limpio, disco):
    """Localiza un máximo de contraste local en la parte interior del disco."""
    chico = cv2.GaussianBlur(rojo_limpio.astype(np.float32), (0, 0), sigmaX=4)
    fondo = cv2.GaussianBlur(rojo_limpio.astype(np.float32), (0, 0), sigmaX=40)
    radio_disco = np.sqrt(np.count_nonzero(disco) / np.pi)
    margen = max(1, round(0.30 * radio_disco))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margen + 1,) * 2)
    interior = cv2.erode(disco.astype(np.uint8), kernel)
    if not interior.any():
        return centroide(disco)
    _, _, _, posicion = cv2.minMaxLoc(chico - fondo, mask=interior)
    return np.asarray(posicion, dtype=float)


def predecir_copas(resultado):
    """Genera todos los candidatos a partir de la imagen y el disco predicho."""
    disco = resultado["mascara_disco"] > 0
    rojo_limpio = resultado["r_limpio"]
    verde = resultado["roi_g"]
    if not disco.any():
        vacia = np.zeros_like(disco)
        return {
            "Otsu interior rojo": vacia, "Rojo al centro del disco": vacia,
            "Rojo al centro de Hough": vacia, "Rojo al máximo de contraste": vacia,
            "Otsu verde con cierre": vacia, "Verde al centro del disco": vacia,
        }

    _, copa_roja = extraer_copa_otsu_interior(rojo_limpio, disco)
    centro_disco = centroide(disco)
    reducida, circulo = buscar_circulo_copa(verde, disco)
    centro_hough = None
    if circulo is not None:
        centro_hough = np.asarray(circulo[:2]) * (verde.shape[0] / reducida.shape[0])

    _, _, copa_verde = otsu_verde_con_cierre(verde, disco)

    return {
        "Otsu interior rojo": copa_roja,
        "Rojo al centro del disco": recentrar(copa_roja, disco, centro_disco),
        "Rojo al centro de Hough": recentrar(copa_roja, disco, centro_hough),
        "Rojo al máximo de contraste": recentrar(copa_roja, disco, centro_contraste_local(rojo_limpio, disco)),
        "Otsu verde con cierre": copa_verde,
        "Verde al centro del disco": recentrar(copa_verde, disco, centro_disco),
    }


def main():
    rutas = sorted((TRAIN_DIR / "Images").glob("*.jpg"))
    if not rutas:
        raise RuntimeError(f"No se encontraron imágenes en {TRAIN_DIR / 'Images'}")
    resultados = {}
    for ruta in rutas:
        bgr = cv2.imread(str(ruta))
        if bgr is None:
            raise RuntimeError(f"No se pudo leer {ruta.name}")
        resultado = ejecutar_pipeline_disco(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        candidatos = predecir_copas(resultado)

        # La referencia entra únicamente después de terminar las predicciones.
        gt = cv2.imread(str(TRAIN_DIR / "Masks" / f"{ruta.stem}.png"), cv2.IMREAD_GRAYSCALE)
        if gt is None:
            raise RuntimeError(f"No se pudo leer la máscara de {ruta.stem}")
        x1, y1, x2, y2 = resultado["roi_box"]
        referencia = gt == 2
        centro_ref = centroide(referencia) - (x1, y1)
        cdr_real = altura(referencia) / altura(gt > 0)
        altura_disco = altura(resultado["mascara_disco"])
        print(ruta.stem, end="")
        for nombre, copa in candidatos.items():
            prediccion = np.zeros_like(referencia)
            prediccion[y1:y2, x1:x2] = copa
            dice, _ = calcular_dice_iou(prediccion, referencia)
            centro = centroide(copa)
            error_centro = float(np.linalg.norm(centro - centro_ref)) if centro is not None else None
            error_cdr = abs(altura(copa) / altura_disco - cdr_real) if centro is not None else None
            resultados.setdefault(nombre, []).append((dice, error_centro, error_cdr))
            print(f" | {nombre}: {dice:.3f}", end="")
        print()

    print("Método | Dice medio | Error mediano de centro (px) | Error medio de CDR | Copas")
    for nombre, filas in resultados.items():
        centros = [fila[1] for fila in filas if fila[1] is not None]
        cdr = [fila[2] for fila in filas if fila[2] is not None]
        error_centro = f"{np.median(centros):.1f}" if centros else "—"
        error_cdr = f"{np.mean(cdr):.3f}" if cdr else "—"
        print(f"{nombre} | {np.mean([fila[0] for fila in filas]):.3f} | {error_centro} | "
              f"{error_cdr} | {len(centros)}/{len(rutas)}")


if __name__ == "__main__":
    main()
