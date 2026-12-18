"""Evalúa por lotes la localización, la segmentación y el CDR vertical."""

import argparse
import csv
from pathlib import Path
from statistics import mean, median

import cv2
import numpy as np

from main import calcular_dice_iou, ejecutar_pipeline
from segmentacion_copa import cdr_vertical, centroide


EXTENSIONES_IMAGEN = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
COLUMNAS = (
    "imagen", "metodo", "cobertura_roi", "error_centro_px", "dice_disco",
    "iou_disco", "dice_copa", "iou_copa", "cdr_estimado", "cdr_referencia", "error_cdr",
)


def indexar_archivos(carpeta):
    if not carpeta.is_dir():
        raise ValueError(f"No existe la carpeta {carpeta}")
    archivos = {}
    for ruta in sorted(carpeta.iterdir()):
        if ruta.is_file() and ruta.suffix.lower() in EXTENSIONES_IMAGEN:
            if ruta.stem in archivos:
                raise ValueError(f"Hay dos archivos con el identificador {ruta.stem} en {carpeta}")
            archivos[ruta.stem] = ruta
    return archivos


def medir(resultado, referencia, identificador, metodo):
    disco_real, copa_real = referencia > 0, referencia == 2
    x1, y1, x2, y2 = resultado["roi_box"]
    zona = np.s_[y1:y2, x1:x2]
    mascara_estimada = np.zeros_like(referencia)
    mascara_estimada[zona] = resultado["mascara_disco"] + resultado["mascara_copa"].astype(np.uint8)

    centro_real = centroide(disco_real)
    cobertura, error_centro = None, None
    if centro_real is not None:
        cobertura = float(disco_real[zona].sum() / disco_real.sum())
        error_centro = float(np.linalg.norm(np.asarray(resultado["centro_img"]) - centro_real))
    dice_disco, iou_disco = calcular_dice_iou(mascara_estimada > 0, disco_real)
    dice_copa, iou_copa = calcular_dice_iou(mascara_estimada == 2, copa_real)
    cdr_real = cdr_vertical(copa_real, disco_real)
    cdr = resultado["cdr"]

    return {
        "imagen": identificador,
        "metodo": metodo,
        "cobertura_roi": cobertura,
        "error_centro_px": error_centro,
        "dice_disco": dice_disco,
        "iou_disco": iou_disco,
        "dice_copa": dice_copa,
        "iou_copa": iou_copa,
        "cdr_estimado": cdr,
        "cdr_referencia": cdr_real,
        "error_cdr": abs(cdr - cdr_real) if cdr is not None and cdr_real is not None else None,
    }


def formato(valor):
    if valor is None:
        return "—"
    return f"{valor:.4f}" if isinstance(valor, float) else str(valor)


def mostrar_resultados(filas, metodo):
    print(f"\nMétodo: {metodo} | Imágenes: {len(filas)}")
    print(" | ".join(COLUMNAS))
    for fila in filas:
        print(" | ".join(formato(fila[campo]) for campo in COLUMNAS))
    coberturas = [fila["cobertura_roi"] for fila in filas if fila["cobertura_roi"] is not None]
    centros = [fila["error_centro_px"] for fila in filas if fila["error_centro_px"] is not None]
    errores_cdr = [fila["error_cdr"] for fila in filas if fila["error_cdr"] is not None]
    print(f"ROI con disco completo: {coberturas.count(1.0)}/{len(coberturas)}")
    print(f"Error mediano de centro: {formato(median(centros) if centros else None)} px")
    for nombre in ("disco", "copa"):
        dice = mean(fila[f"dice_{nombre}"] for fila in filas)
        iou = mean(fila[f"iou_{nombre}"] for fila in filas)
        print(f"{nombre.capitalize()} | Dice medio: {formato(dice)} | IoU medio: {formato(iou)}")
    print(f"MAE del CDR: {formato(mean(errores_cdr) if errores_cdr else None)} "
          f"({len(errores_cdr)}/{len(filas)} imágenes con CDR evaluable)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="carpeta que contiene Images/ y Masks/")
    parser.add_argument("--metodo", choices=("snake", "elipse", "ambos"), default="snake")
    parser.add_argument("--csv", type=Path, help="guarda las métricas por imagen en este archivo")
    args = parser.parse_args()

    try:
        imagenes = indexar_archivos(args.dataset / "Images")
        mascaras = indexar_archivos(args.dataset / "Masks")
        if not imagenes:
            raise ValueError(f"No se encontraron imágenes en {args.dataset / 'Images'}")
        faltantes = imagenes.keys() - mascaras.keys()
        if faltantes:
            raise ValueError(f"Faltan máscaras para: {', '.join(sorted(faltantes))}")
    except ValueError as error:
        parser.error(str(error))

    metodos = ("snake", "elipse") if args.metodo == "ambos" else (args.metodo,)
    resultados = {metodo: [] for metodo in metodos}
    for identificador, ruta in imagenes.items():
        bgr = cv2.imread(str(ruta), cv2.IMREAD_COLOR)
        if bgr is None:
            parser.error(f"No se pudo leer la imagen {ruta}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        predicciones = {
            metodo: ejecutar_pipeline(rgb, copa_elipse=(metodo == "elipse")) for metodo in metodos
        }
        referencia = cv2.imread(str(mascaras[identificador]), cv2.IMREAD_GRAYSCALE)
        if referencia is None or referencia.shape != rgb.shape[:2]:
            parser.error(f"Máscara ilegible o de tamaño distinto: {mascaras[identificador]}")
        if np.any(~np.isin(referencia, (0, 1, 2))):
            parser.error(f"La máscara debe usar 0=fondo, 1=anillo y 2=copa: {mascaras[identificador]}")
        for metodo, prediccion in predicciones.items():
            resultados[metodo].append(medir(prediccion, referencia, identificador, metodo))

    for metodo, filas in resultados.items():
        mostrar_resultados(filas, metodo)
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", encoding="utf-8", newline="") as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS)
            escritor.writeheader()
            for filas in resultados.values():
                escritor.writerows(filas)
        print(f"Resultados por imagen guardados en {args.csv}")


if __name__ == "__main__":
    main()
