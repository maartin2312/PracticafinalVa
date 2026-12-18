"""Compara métodos de segmentación de la copa en las imágenes de train."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from skimage.segmentation import active_contour, watershed

from main import SNAKE_N_PUNTOS, SNAKE_W_LINE, calcular_dice_iou, deformar_snake, ejecutar_pipeline_disco
from segmentacion_copa import altura, extraer_copa_otsu


TRAIN_DIR = Path(__file__).resolve().parent / "dataset_split" / "train"
TOLERANCIA_CRECIMIENTO = 15
FRACCION_MARGEN_OTSU = 0.15
VECINDAD_8 = np.ones((3, 3), dtype=np.uint8)


def extraer_copa_otsu_interior(canal_rojo, disco):
    """Excluye una franja periférica al calcular el histograma de Otsu."""
    intensidad = cv2.GaussianBlur(canal_rojo, (0, 0), sigmaX=4)
    disco_binario = disco.astype(np.uint8)
    distancia = cv2.distanceTransform(disco_binario, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    zona_histograma = disco & (distancia >= FRACCION_MARGEN_OTSU * distancia.max())
    _, _, _, (sx, sy) = cv2.minMaxLoc(intensidad, mask=disco_binario)
    return extraer_copa_otsu(intensidad, disco, (sy, sx), zona_histograma)


def refinar_copa_otsu(r_sin_fov, copa_otsu, disco, *, w_line=SNAKE_W_LINE, limite=None):
    """Usa el perímetro real de la máscara de Otsu como curva inicial."""
    contornos, _ = cv2.findContours(
        copa_otsu.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE,
    )
    if not contornos:
        return copa_otsu
    puntos = max(contornos, key=cv2.contourArea).reshape(-1, 2).astype(float)
    if len(puntos) < 3 or cv2.contourArea(puntos.astype(np.float32)) == 0:
        return copa_otsu
    cerrado = np.vstack((puntos, puntos[0]))
    segmentos = np.linalg.norm(np.diff(cerrado, axis=0), axis=1)
    distancias = np.concatenate(([0.0], np.cumsum(segmentos)))
    muestras = np.linspace(0, distancias[-1], SNAKE_N_PUNTOS, endpoint=False)
    # El contorno de OpenCV está en (x, y) y el snake recibe (fila, columna).
    init = np.column_stack((
        np.interp(muestras, distancias, cerrado[:, 1]),
        np.interp(muestras, distancias, cerrado[:, 0]),
    ))
    snake = deformar_snake(r_sin_fov, init, w_line=w_line)
    if limite is not None:
        desplazamiento = snake - init
        distancia = np.linalg.norm(desplazamiento, axis=1, keepdims=True)
        snake = init + desplazamiento * (limite / np.maximum(distancia, limite))
    mascara = np.zeros_like(disco, dtype=np.uint8)
    vertices = np.rint(snake[:, ::-1]).astype(np.int32)
    cv2.fillPoly(mascara, [vertices], 1)
    return (mascara > 0) & disco


def suavizar_mascara_copa(copa, disco):
    """Cierra muescas, rellena agujeros y abre salientes pequeños."""
    cierre = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    apertura = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    cerrada = cv2.morphologyEx(copa.astype(np.uint8), cv2.MORPH_CLOSE, cierre)
    contornos, _ = cv2.findContours(cerrada, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rellena = np.zeros_like(cerrada)
    cv2.drawContours(rellena, contornos, -1, 1, thickness=cv2.FILLED)
    abierta = cv2.morphologyEx(rellena, cv2.MORPH_OPEN, apertura)
    return (abierta > 0) & disco


def extraer_copa_crecimiento(intensidad, disco, semilla):
    """Añade vecinos conectados que se mantienen cerca de la media regional."""
    region = np.zeros(disco.shape, dtype=np.uint8)
    region[semilla] = 1
    suma = int(intensidad[semilla])
    total = 1
    while True:
        frontera = (cv2.dilate(region, VECINDAD_8) > 0) & (region == 0) & disco
        limite_inferior = suma / total - TOLERANCIA_CRECIMIENTO
        limite_superior = suma / total + TOLERANCIA_CRECIMIENTO
        vecinos = frontera & (intensidad >= limite_inferior) & (intensidad <= limite_superior)
        cantidad = int(np.count_nonzero(vecinos))
        if not cantidad:
            return region.astype(bool)
        region[vecinos] = 1
        total += cantidad
        suma += int(intensidad[vecinos].sum())


def extraer_copa_watershed(intensidad, disco):
    """Separa copa y anillo con dos marcadores y el gradiente de intensidad."""
    distancia = cv2.distanceTransform(disco.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    radio = distancia.max()
    interior = distancia >= 0.20 * radio
    _, _, _, (sx, sy) = cv2.minMaxLoc(intensidad, mask=interior.astype(np.uint8))
    pixeles_disco = intensidad[disco]
    claros = interior & (intensidad >= np.percentile(pixeles_disco, 90))
    claros[sy, sx] = True
    _, etiquetas = cv2.connectedComponents(claros.astype(np.uint8), connectivity=8)
    marcador_copa = etiquetas == etiquetas[sy, sx]

    periferia = disco & (distancia <= 0.14 * radio)
    marcador_anillo = periferia & (intensidad <= np.median(pixeles_disco))
    if not marcador_anillo.any():
        marcador_anillo = periferia
    if not marcador_anillo.any():
        return np.zeros_like(disco)

    marcadores = np.zeros(disco.shape, dtype=np.int32)
    marcadores[marcador_copa] = 1
    marcadores[marcador_anillo] = 2
    grad_x = cv2.Sobel(intensidad, cv2.CV_32F, 1, 0)
    grad_y = cv2.Sobel(intensidad, cv2.CV_32F, 0, 1)
    gradiente = np.hypot(grad_x, grad_y)
    regiones = watershed(gradiente, marcadores, mask=disco, connectivity=2)
    return regiones == 1


def buscar_circulo_copa(canal, disco):
    """Devuelve la imagen suavizada y el círculo válido en coordenadas reducidas."""
    lado = 300
    reducido = cv2.resize(canal, (lado, lado), interpolation=cv2.INTER_AREA)
    suave = cv2.GaussianBlur(reducido, (5, 5), sigmaX=1)
    disco_pequeno = cv2.resize(
        disco.astype(np.uint8), (lado, lado), interpolation=cv2.INTER_NEAREST,
    )
    momentos = cv2.moments(disco_pequeno, binaryImage=True)
    area = momentos["m00"]
    radio_disco = np.sqrt(area / np.pi)
    if radio_disco < 10:
        return suave, None
    centro_disco = np.array([momentos["m10"], momentos["m01"]]) / area

    circulos = cv2.HoughCircles(
        suave, cv2.HOUGH_GRADIENT, dp=1.2, minDist=12, param1=55, param2=20,
        minRadius=round(0.22 * radio_disco), maxRadius=round(0.95 * radio_disco),
    )
    if circulos is None:
        return suave, None

    for x, y, radio in circulos[0]:
        if np.linalg.norm(np.array([x, y]) - centro_disco) > 0.60 * radio_disco:
            continue
        inicial_pequena = np.zeros_like(disco_pequeno)
        cv2.circle(inicial_pequena, (round(float(x)), round(float(y))),
                   round(float(radio)), 1, thickness=cv2.FILLED)
        if np.count_nonzero(inicial_pequena & disco_pequeno) >= 0.97 * inicial_pequena.sum():
            return suave, (x, y, radio)
    return suave, None


def extraer_copa_hough_snake(canal, disco):
    """Busca un círculo de copa dentro del disco y refina el contorno."""
    suave, circulo = buscar_circulo_copa(canal, disco)
    if circulo is None:
        return np.zeros_like(disco), np.zeros_like(disco)

    x, y, radio = circulo
    escala = canal.shape[0] / suave.shape[0]
    angulos = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    puntos = np.column_stack((y + radio * np.sin(angulos), x + radio * np.cos(angulos)))
    contorno = active_contour(
        suave.astype(np.float64) / 255, puntos,
        alpha=0.006, beta=5, w_line=0, w_edge=4, gamma=0.05,
        max_num_iter=300, convergence=0.04, boundary_condition="periodic",
    )

    hough = np.zeros(disco.shape, dtype=np.uint8)
    cv2.circle(hough, (round(float(x * escala)), round(float(y * escala))),
               round(float(radio * escala)), 1, thickness=cv2.FILLED)
    snake = np.zeros_like(hough)
    vertices = np.rint(contorno[:, ::-1] * escala).astype(np.int32)
    cv2.fillPoly(snake, [vertices], 1)
    return hough.astype(bool) & disco, snake.astype(bool) & disco


def ajustar_copa_casi_circular(mascara, disco):
    """Ajusta una elipse conservando el área y limitando la proporción entre ejes."""
    contornos, _ = cv2.findContours(
        mascara.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE,
    )
    if not contornos:
        return mascara
    borde = max(contornos, key=cv2.contourArea)
    area = cv2.contourArea(borde)
    if len(borde) < 5 or area == 0:
        return mascara
    centro, diametros, angulo = cv2.fitEllipse(borde)
    eje_a, eje_b = diametros
    if eje_a > eje_b:
        eje_a, eje_b = eje_b, eje_a
        angulo += 90
    proporcion = min(eje_b / max(eje_a, 1), 1.25)
    radio_equivalente = np.sqrt(area / np.pi)
    semiejes = (
        max(1, round(float(radio_equivalente / np.sqrt(proporcion)))),
        max(1, round(float(radio_equivalente * np.sqrt(proporcion)))),
    )
    ajustada = np.zeros_like(disco, dtype=np.uint8)
    cv2.ellipse(ajustada, tuple(round(v) for v in centro), semiejes,
                angulo, 0, 360, 1, thickness=cv2.FILLED)
    return (ajustada > 0) & disco


def extraer_copa_hough_brillo(g, rojo_limpio, disco, percentil):
    """Usa el centro de Hough para elegir una región brillante y deformarla."""
    reducido, circulo = buscar_circulo_copa(g, disco)
    vacia = np.zeros_like(disco)
    if circulo is None:
        return None, (vacia, vacia, vacia)
    x, y, radio = np.asarray(circulo) * (g.shape[0] / reducido.shape[0])
    intensidad = cv2.GaussianBlur(rojo_limpio, (0, 0), sigmaX=4)
    umbral = int(np.ceil(np.percentile(intensidad[disco], percentil)))
    brillante = disco & (intensidad >= umbral)

    filas, columnas = np.where(brillante)
    distancias = (filas - y) ** 2 + (columnas - x) ** 2
    indice = np.argmin(distancias)
    if distancias[indice] > radio ** 2:
        return umbral, (vacia, vacia, vacia)
    _, etiquetas = cv2.connectedComponents(brillante.astype(np.uint8), connectivity=8)
    inicial = etiquetas == etiquetas[filas[indice], columnas[indice]]
    snake = refinar_copa_otsu(rojo_limpio, inicial, disco, w_line=0, limite=15)
    circular = ajustar_copa_casi_circular(snake, disco)
    return umbral, (inicial, snake, circular)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    metodo = parser.add_mutually_exclusive_group()
    metodo.add_argument("--watershed", action="store_true",
                        help="compara Otsu con watershed con marcadores")
    metodo.add_argument("--otsu-interior", action="store_true",
                        help="compara Otsu base con Otsu sobre el rojo limpio y el histograma interior")
    metodo.add_argument("--hough-snake", action="store_true",
                        help="compara Otsu con Hough y snake sobre el verde")
    metodo.add_argument("--otsu-snake", action="store_true",
                        help="inicializa el snake del disco con el contorno de Otsu interior")
    metodo.add_argument("--comparar-vasos", action="store_true",
                        help="compara por separado morfología, snake limitado y limpieza de vasos")
    metodo.add_argument("--hough-brillo", action="store_true",
                        help="combina centro de Hough, umbral de brillo, snake y forma casi circular")
    parser.add_argument("--percentil-brillo", type=float, default=60, metavar="P",
                        help="percentil del rojo para --hough-brillo (por defecto: 60)")
    args = parser.parse_args()
    if not 0 <= args.percentil_brillo <= 100:
        parser.error("--percentil-brillo debe estar entre 0 y 100")
    rutas = sorted((TRAIN_DIR / "Images").glob("*.jpg"))
    if not rutas:
        raise RuntimeError(f"No se encontraron imágenes en {TRAIN_DIR / 'Images'}")

    if args.hough_brillo:
        nombres = ("Otsu interior", "Brillo desde Hough", "Snake", "Elipse casi circular")
    elif args.comparar_vasos:
        nombres = ("Otsu interior original", "Morfología", "Snake limitado", "Limpieza de vasos")
    elif args.otsu_snake:
        nombres = ("Otsu", "Otsu interior", "Otsu interior + snake")
    elif args.hough_snake:
        nombres = ("Otsu", "Otsu interior", "Hough", "Hough + snake")
    elif args.otsu_interior:
        nombres = ("Otsu", "Otsu interior")
    else:
        nombres = ("Otsu", "Watershed" if args.watershed else "Crecimiento")
    resultados = {nombre: [] for nombre in nombres}
    umbrales = []
    if "Crecimiento" in nombres:
        print(f"Crecimiento: tolerancia de ±{TOLERANCIA_CRECIMIENTO} niveles de gris")
    if args.hough_brillo:
        print(f"Percentil de brillo en el disco: {args.percentil_brillo:g}")
        columna_umbral = "Umbral Otsu interior → brillo"
    elif args.comparar_vasos:
        columna_umbral = "Umbral rojo original → limpio"
    else:
        columna_umbral = "Umbral Otsu base → interior" if "Otsu interior" in nombres else "Umbral Otsu"
    encabezado = ["Imagen", columna_umbral, *(f"Dice {nombre}" for nombre in nombres),
                  "CDR real", *(f"CDR {nombre}" for nombre in nombres)]
    print(" | ".join(encabezado))
    for ruta in rutas:
        bgr = cv2.imread(str(ruta))
        gt = cv2.imread(str(TRAIN_DIR / "Masks" / f"{ruta.stem}.png"), cv2.IMREAD_GRAYSCALE)
        if bgr is None or gt is None:
            raise RuntimeError(f"No se pudo leer la imagen o la máscara de {ruta.stem}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        salida = ejecutar_pipeline_disco(rgb)
        disco = salida["mascara_disco"] > 0
        x1, y1, x2, y2 = salida["roi_box"]
        referencia_copa = gt == 2
        cdr_real = altura(referencia_copa) / altura(gt > 0)
        umbral = None
        umbral_interior = None
        mascaras = (np.zeros_like(disco),) * len(nombres)
        alto_disco = altura(disco)
        if alto_disco and args.hough_brillo:
            umbral, otsu = extraer_copa_otsu_interior(salida["r_limpio"], disco)
            umbral_interior, etapas = extraer_copa_hough_brillo(
                salida["roi_g"], salida["r_limpio"], disco, args.percentil_brillo,
            )
            mascaras = (otsu, *etapas)
            umbrales.append(umbral)
        elif alto_disco and args.comparar_vasos:
            rojo = salida["roi_r"]
            umbral, otsu = extraer_copa_otsu_interior(rojo, disco)
            morfologia = suavizar_mascara_copa(otsu, disco)
            snake = refinar_copa_otsu(rojo, otsu, disco, w_line=0, limite=15)
            umbral_interior, otsu_limpio = extraer_copa_otsu_interior(salida["r_limpio"], disco)
            mascaras = (otsu, morfologia, snake, otsu_limpio)
            umbrales.append(umbral)
        elif alto_disco:
            intensidad = cv2.GaussianBlur(salida["roi_r"], (0, 0), sigmaX=4)
            disco_binario = disco.astype(np.uint8)
            _, _, _, (sx, sy) = cv2.minMaxLoc(intensidad, mask=disco_binario)
            semilla = (sy, sx)
            umbral, otsu = extraer_copa_otsu(intensidad, disco, semilla)
            if args.otsu_snake:
                umbral_interior, otsu_interior = extraer_copa_otsu_interior(salida["r_limpio"], disco)
                snake = refinar_copa_otsu(salida["r_sin_fov"], otsu_interior, disco)
                mascaras = (otsu, otsu_interior, snake)
            elif args.hough_snake:
                umbral_interior, otsu_interior = extraer_copa_otsu_interior(salida["r_limpio"], disco)
                hough, snake = extraer_copa_hough_snake(salida["roi_g"], disco)
                mascaras = (otsu, otsu_interior, hough, snake)
            elif args.otsu_interior:
                umbral_interior, copa_alternativa = extraer_copa_otsu_interior(salida["r_limpio"], disco)
                mascaras = (otsu, copa_alternativa)
            elif args.watershed:
                copa_alternativa = extraer_copa_watershed(intensidad, disco)
                mascaras = (otsu, copa_alternativa)
            else:
                copa_alternativa = extraer_copa_crecimiento(intensidad, disco, semilla)
                mascaras = (otsu, copa_alternativa)
            umbrales.append(umbral)

        dice_imagen = []
        cdr_imagen = []
        for metodo, copa in zip(resultados, mascaras):
            prediccion = np.zeros_like(referencia_copa)
            prediccion[y1:y2, x1:x2] = copa
            dice, _ = calcular_dice_iou(prediccion, referencia_copa)
            alto_copa = altura(copa)
            cdr = alto_copa / alto_disco if alto_copa and alto_disco else None
            error_cdr = abs(cdr - cdr_real) if cdr is not None else None
            resultados[metodo].append((dice, error_cdr))
            dice_imagen.append(f"{dice:.3f}")
            cdr_imagen.append(f"{cdr:.3f}" if cdr is not None else "—")
        umbral_visible = str(umbral) if umbral is not None else "—"
        if umbral_interior is not None:
            umbral_visible += f" → {umbral_interior}"
        print(f"{ruta.stem} | {umbral_visible} | "
              f"{' | '.join(dice_imagen)} | {cdr_real:.3f} | {' | '.join(cdr_imagen)}")

    if umbrales:
        print(f"Umbral de Otsu: mínimo {min(umbrales)}, mediana {np.median(umbrales):g}, máximo {max(umbrales)}")
    for metodo, filas in resultados.items():
        errores = [error for _, error in filas if error is not None]
        dice_medio = np.mean([dice for dice, _ in filas])
        mae = f"{np.mean(errores):.3f}" if errores else "—"
        print(f"{metodo} | Dice medio {dice_medio:.3f} | Error medio CDR {mae} | CDR en {len(errores)}/{len(rutas)}")


if __name__ == "__main__":
    main()
