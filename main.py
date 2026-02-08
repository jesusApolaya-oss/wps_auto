import os
import sys
import zipfile
import tempfile
import threading
import logging
from concurrent.futures import ThreadPoolExecutor
import unicodedata

import flet as ft
import pandas as pd
from PIL import Image


# ----------------------------
# Logging
# ----------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("UnifiedApp")


# ----------------------------
# Utilidades
# ----------------------------
def app_dir() -> str:
    """Carpeta real donde está el .exe o el .py."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def open_folder(path: str):
    try:
        if not os.path.exists(path):
            return False
        if os.name == "nt":
            os.startfile(path)  # type: ignore
        elif sys.platform == "darwin":
            os.system(f'open "{path}"')
        else:
            os.system(f'xdg-open "{path}"')
        return True
    except Exception:
        return False


def safe_mkdir(path: str):
    os.makedirs(path, exist_ok=True)
    return path


def run_in_thread(fn, on_error=None):
    """Ejecuta fn() en un hilo para no bloquear la UI."""
    def _wrap():
        try:
            fn()
        except Exception as e:
            logger.exception("Error en hilo")
            if on_error:
                on_error(e)

    threading.Thread(target=_wrap, daemon=True).start()


def fast_count_csv_rows(path: str) -> int:
    """Conteo rápido de filas de un CSV (sin parsear con pandas)."""
    try:
        with open(path, "rb") as f:
            lines = 0
            for _ in f:
                lines += 1
        return max(0, lines - 1)
    except Exception:
        try:
            df = pd.read_csv(path, sep=None, engine="python")
        except Exception:
            df = pd.read_csv(path, sep=";")
        return int(len(df))


def read_csv_auto(path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path, sep=None, engine="python")
    except Exception:
        return pd.read_csv(path, sep=";")


# ========= NUEVO: Normalización robusta de encabezados (Imágenes) =========
def _norm_col(s: str) -> str:
    """
    Normaliza nombre de columna:
    - quita BOM
    - strip
    - lower
    - quita acentos
    - colapsa espacios
    """
    s = str(s).replace("\ufeff", "").strip().lower()
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    s = " ".join(s.split())
    return s


def load_images_file(images_path: str) -> pd.DataFrame:
    """
    Carga archivo de imágenes (CSV/Excel) y devuelve DataFrame con columnas EXACTAS:
      - 'SKU'
      - 'Imágenes'
    Soporta variantes: Imágenes/Imagenes, BOM, encoding latin1/utf-8-sig, espacios invisibles, etc.
    """
    if images_path.lower().endswith(".csv"):
        last_err = None
        df = None
        for enc in ("utf-8-sig", "utf-8", "latin1"):
            try:
                df = pd.read_csv(images_path, sep=None, engine="python", encoding=enc)
                break
            except Exception as e:
                last_err = e
        if df is None:
            raise last_err
    else:
        df = pd.read_excel(images_path)

    # limpiar headers
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]

    # mapa normalizado -> nombre real
    col_map = {_norm_col(c): c for c in df.columns}

    # candidatos comunes
    sku_candidates = ["sku", "codigo sku", "cod sku", "codigosku", "codigo_sku"]
    img_candidates = [
        "imagenes", "imágenes", "imagen", "img", "image", "images",
        "url imagen", "urls imagenes", "url imagenes", "imagenes url"
    ]

    sku_real = next((col_map.get(_norm_col(x)) for x in sku_candidates if _norm_col(x) in col_map), None)
    img_real = next((col_map.get(_norm_col(x)) for x in img_candidates if _norm_col(x) in col_map), None)

    if not sku_real or not img_real:
        cols_debug = "\n".join([f"- {c}" for c in df.columns[:120]])
        raise ValueError(
            "No pude detectar columnas de SKU/Imágenes en el archivo.\n\n"
            f"Detectado SKU: {sku_real}\nDetectado Imágenes: {img_real}\n\n"
            "Columnas leídas (primeras 120):\n" + cols_debug
        )

    out = df[[sku_real, img_real]].copy()
    out.columns = ["SKU", "Imágenes"]
    out["SKU"] = out["SKU"].astype(str).str.replace("\ufeff", "").str.strip()
    out["Imágenes"] = out["Imágenes"].astype(str).str.strip()
    return out


# ----------------------------
# MÓDULO 1: Imágenes
# ----------------------------
def resize_image(img: Image.Image, output_size=(1000, 1000)) -> Image.Image:
    aspect_ratio = img.width / img.height
    if aspect_ratio > 1:
        new_width = output_size[0]
        new_height = int(new_width / aspect_ratio)
    else:
        new_height = output_size[1]
        new_width = int(new_height * aspect_ratio)

    img_resized = img.resize((new_width, new_height), Image.LANCZOS)
    background = Image.new("RGB", output_size, (255, 255, 255))
    offset = ((output_size[0] - new_width) // 2, (output_size[1] - new_height) // 2)
    background.paste(img_resized, offset)
    return background


def process_image(image_path: str, output_folder: str, output_format: str, output_size=(1000, 1000)) -> str | None:
    try:
        with Image.open(image_path) as img:
            img_resized = resize_image(img, output_size)
            base_name = os.path.basename(image_path)
            out_path = os.path.join(output_folder, base_name)

            fmt = output_format.lower().strip()
            if fmt == "jpg":
                img_resized.save(out_path, "JPEG")
            elif fmt == "png":
                img_resized.save(out_path, "PNG")
            elif fmt == "webp":
                img_resized.save(out_path, "WEBP")
            else:
                raise ValueError(f"Formato no soportado: {output_format}")

        return out_path
    except Exception as e:
        logger.error(f"Error procesando {image_path}: {e}")
        return None


def collect_images_from_dir(folder: str, codes: list[str]) -> list[str]:
    hits = []
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")):
                if any(f.startswith(code) for code in codes):
                    hits.append(os.path.join(root, f))
    return hits


def extract_zip_to_temp(zip_path: str) -> str:
    temp_dir = tempfile.mkdtemp(prefix="imgzip_")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(temp_dir)
    return temp_dir


# ----------------------------
# MÓDULO 3: Plantilla FNB
# ----------------------------
FNB_COLUMN_ORDER = [
    "ID", "Tipo", "SKU", "Nombre", "Publicado", "¿Está destacado?", "Visibilidad en el catálogo",
    "Descripción corta", "Descripción", "Día en que empieza el precio rebajado",
    "Día en que termina el precio rebajado", "Estado del impuesto", "Clase de impuesto", "¿Existencias?",
    "Inventario", "Cantidad de bajo inventario", "¿Permitir reservas de productos agotados?",
    "¿Vendido individualmente?", "Peso (kg)", "Longitud (cm)", "Anchura (cm)", "Altura (cm)",
    "¿Permitir valoraciones de clientes?", "Nota de compra", "Precio rebajado", "Precio normal",
    "Categorías", "Etiquetas", "Clase de envío", "Imágenes", "Límite de descargas",
    "Días de caducidad de la descarga", "Superior", "Productos agrupados", "Ventas dirigidas",
    "Ventas cruzadas", "URL externa", "Texto del botón", "Posición", "Nombre del atributo 1",
    "Valor(es) del atributo 1", "Atributo visible 1", "Atributo global 1", "Nombre del atributo 2",
    "Valor(es) del atributo 2", "Atributo visible 2", "Atributo global 2", "Nombre del atributo 3",
    "Valor(es) del atributo 3", "Atributo visible 3", "Atributo global 3", "Nombre del atributo 4",
    "Valor(es) del atributo 4", "Atributo visible 4", "Atributo global 4", "Nombre del atributo 5",
    "Valor(es) del atributo 5", "Atributo visible 5", "Atributo global 5", "Nombre del atributo 6",
    "Valor(es) del atributo 6", "Atributo visible 6", "Atributo global 6", "Nombre del atributo 7",
    "Valor(es) del atributo 7", "Atributo visible 7", "Atributo global 7", "Nombre del atributo 8",
    "Valor(es) del atributo 8", "Atributo visible 8", "Atributo global 8"
]


def apply_fnb_filters(df: pd.DataFrame, canales_a_eliminar: list[str] | None = None) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip()

    if "ESTADO DEL PRODUCTO" in df.columns:
        df = df[df["ESTADO DEL PRODUCTO"] != "DESACTIVO"]

    if "CATEGORIA REAL" in df.columns:
        categorias_a_eliminar = [
            "MOTOS", "MOTOS ELECTRICAS",
            "MATERIALES Y ACABADOS DE CONSTRUCCIÓN", "MUEBLES"
        ]
        df = df[~df["CATEGORIA REAL"].isin(categorias_a_eliminar)]

    if "BaseImag." in df.columns:
        condicion = (df["BaseImag."].isna()) | (df["BaseImag."] == "") | (df["BaseImag."] == "#N/D")
        df = df[~condicion]

    if "PRECIO" in df.columns:
        df["PRECIO"] = pd.to_numeric(df["PRECIO"], errors="coerce")

    if canales_a_eliminar and "CANAL" in df.columns:
        df = df[~df["CANAL"].isin(canales_a_eliminar)]

    return df


def build_fnb_template(df: pd.DataFrame, canales_a_eliminar: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    warnings = []
    df = apply_fnb_filters(df, canales_a_eliminar)

    plantilla = pd.DataFrame()

    mapeo = {
        "CODIGO SKU": "SKU",
        "PRODUCTO": "Nombre",
        "PRECIO": "Precio normal",
        "CATEGORIA REAL": "Categorías",
        "PROVEEDOR": "Valor(es) del atributo 1",
        "MARCA": "Valor(es) del atributo 6",
        "TIPO PRODUCTO": "Valor(es) del atributo 8",
    }

    for o, p in mapeo.items():
        if o in df.columns:
            plantilla[p] = df[o]
        else:
            warnings.append(f"Columna '{o}' no encontrada (se dejará vacío '{p}').")
            plantilla[p] = ""

    plantilla["ID"] = "9999"

    if "CARACTERISTICAS" in df.columns:
        plantilla["Descripción"] = df["CARACTERISTICAS"]
        plantilla["Descripción corta"] = ""
    else:
        plantilla["Descripción"] = ""
        plantilla["Descripción corta"] = ""
        warnings.append("No existe 'CARACTERISTICAS'; Descripción y Descripción corta vacías.")

    for col in ["Inventario", "Cantidad de bajo inventario", "Peso (kg)", "Longitud (cm)", "Anchura (cm)", "Altura (cm)"]:
        plantilla[col] = ""

    plantilla["Valor(es) del atributo 3"] = df["CATEGORIA REAL"] if "CATEGORIA REAL" in df.columns else ""
    plantilla["Valor(es) del atributo 4"] = df["CODIGO PROVEEDOR"] if "CODIGO PROVEEDOR" in df.columns else ""
    plantilla["Valor(es) del atributo 5"] = df["CATALOGO"] if "CATALOGO" in df.columns else ""
    plantilla["Valor(es) del atributo 7"] = df["TIPO"] if "TIPO" in df.columns else ""

    if all(c in plantilla.columns for c in ["Valor(es) del atributo 1", "Valor(es) del atributo 6", "Valor(es) del atributo 8"]):
        plantilla["Etiquetas"] = (
            plantilla["Valor(es) del atributo 1"].astype(str) + ", " +
            plantilla["Valor(es) del atributo 6"].astype(str) + ", " +
            plantilla["Valor(es) del atributo 8"].astype(str)
        )
    else:
        plantilla["Etiquetas"] = ""
        warnings.append("No se pudo construir 'Etiquetas' por falta de columnas.")

    plantilla["Posición"] = 0
    plantilla["Nombre del atributo 2"] = "MODELO"
    plantilla["Atributo visible 2"] = 0
    plantilla["Atributo global 2"] = 0
    plantilla["Valor(es) del atributo 2"] = ""

    fijos = {
        "Tipo": "simple",
        "Publicado": "1",
        "¿Está destacado?": "0",
        "Visibilidad en el catálogo": "visible",
        "Estado del impuesto": "taxable",
        "¿Existencias?": "1",
        "¿Permitir reservas de productos agotados?": "0",
        "¿Vendido individualmente?": "0",
        "¿Permitir valoraciones de clientes?": "0",
        "Nombre del atributo 1": "PROVEEDOR",
        "Atributo visible 1": "1",
        "Atributo global 1": "0",
        "Nombre del atributo 3": "CATEGORIA PRODUCTO",
        "Atributo visible 3": "1",
        "Atributo global 3": "0",
        "Nombre del atributo 4": "CODIGO PROVEEDOR",
        "Atributo visible 4": "1",
        "Atributo global 4": "0",
        "Nombre del atributo 5": "CATÁLOGO",
        "Atributo visible 5": "1",
        "Atributo global 5": "0",
        "Nombre del atributo 6": "MARCA",
        "Atributo visible 6": "1",
        "Atributo global 6": "0",
        "Nombre del atributo 7": "TIPO",
        "Atributo visible 7": "1",
        "Atributo global 7": "0",
        "Nombre del atributo 8": "TIPO PRODUCTO",
        "Atributo visible 8": "1",
        "Atributo global 8": "0",
        "Imágenes": "",
        "Día en que empieza el precio rebajado": "",
        "Día en que termina el precio rebajado": "",
        "Clase de impuesto": "",
        "Nota de compra": "",
        "Precio rebajado": "",
        "Clase de envío": "",
        "Límite de descargas": "",
        "Días de caducidad de la descarga": "",
        "Superior": "",
        "Productos agrupados": "",
        "Ventas dirigidas": "",
        "Ventas cruzadas": "",
        "URL externa": "",
        "Texto del botón": "",
    }
    for k, v in fijos.items():
        if k not in plantilla.columns:
            plantilla[k] = v
        else:
            if k in ["Publicado", "Tipo"]:
                plantilla[k] = v

    for col in FNB_COLUMN_ORDER:
        if col not in plantilla.columns:
            plantilla[col] = ""

    return plantilla[FNB_COLUMN_ORDER], warnings

def merge_images_by_sku(plantilla: pd.DataFrame, images_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    warnings = []

    plantilla = plantilla.copy()
    images_df = images_df.copy()

    if "SKU" not in images_df.columns or "Imágenes" not in images_df.columns:
        raise ValueError("El archivo de imágenes debe tener columnas 'SKU' e 'Imágenes'.")

    # Normalizar SKU
    plantilla["SKU"] = plantilla["SKU"].astype(str).str.replace("\ufeff", "").str.strip()
    images_df["SKU"] = images_df["SKU"].astype(str).str.replace("\ufeff", "").str.strip()

    # Merge como tu ejemplo (evita Imágenes_x / Imágenes_y)
    merged = plantilla.merge(
        images_df[["SKU", "Imágenes"]],
        on="SKU",
        how="left",
        suffixes=("", "_nuevo"),
    )

    # Si llegó Imágenes_nuevo, reemplaza Imágenes por esa (si no, deja lo anterior)
    if "Imágenes_nuevo" in merged.columns:
        # Si quieres que SIEMPRE se reemplace: merged["Imágenes"] = merged["Imágenes_nuevo"]
        # Si quieres "si no hay nuevo, conserva": usa combine_first
        merged["Imágenes"] = merged["Imágenes_nuevo"].combine_first(merged["Imágenes"])
        merged.drop(columns=["Imágenes_nuevo"], inplace=True)

    # SKUs sin imagen
    sin_img_df = merged[merged["Imágenes"].isna() | (merged["Imágenes"].astype(str).str.strip() == "")]
    skus_sin_img = sorted(sin_img_df["SKU"].astype(str).unique().tolist())
    if skus_sin_img:
        warnings.append(f"Hay {len(skus_sin_img)} SKU sin imágenes (revisar).")

    # ✅ GARANTÍA: reorden final EXACTO
    for col in FNB_COLUMN_ORDER:
        if col not in merged.columns:
            merged[col] = ""

    merged = merged[FNB_COLUMN_ORDER]

    return merged, warnings, skus_sin_img
# ----------------------------
# APP FLET
# ----------------------------
def main(page: ft.Page):
    page.title = "Suite de Automatización - Imágenes + CSV + Plantilla FNB"
    page.theme_mode = ft.ThemeMode.LIGHT
    page.window_width = 1100
    page.window_height = 760
    page.padding = 18
    page.scroll = ft.ScrollMode.AUTO

    # Salidas fijas en carpeta del programa
    BASE_DIR = app_dir()
    OUT_DIR = safe_mkdir(os.path.join(BASE_DIR, "SALIDAS"))
    IMG_OUT_DIR = safe_mkdir(os.path.join(OUT_DIR, "imagenes_procesadas"))

    state = {
        "img_input": "",
        "img_output_dir": IMG_OUT_DIR,

        "csv_input": "",
        "csv_rows": 0,

        "fnb_excel_input": "",
        "fnb_images_input": "",
        "fnb_canales_disponibles": [],
        "fnb_canales_eliminar": [],
        "fnb_df_min": None,
        "fnb_rows_preview": 0,
        "fnb_skus_sin_img": [],
    }

    def toast(msg: str, ok: bool = True):
        page.snack_bar = ft.SnackBar(content=ft.Text(msg), bgcolor=ft.Colors.GREEN_600 if ok else ft.Colors.RED_600)
        page.snack_bar.open = True
        page.update()

    def set_busy(is_busy: bool):
        page.disabled = is_busy
        page.update()

    pick_file = ft.FilePicker()
    pick_dir = ft.FilePicker()
    page.overlay.extend([pick_file, pick_dir])

    # =========================================================
    # TAB 1: Imágenes
    # =========================================================
    img_input_tf = ft.TextField(label="Entrada (ZIP o carpeta)", read_only=True, expand=True)
    img_codes_tf = ft.TextField(label="Códigos (uno por línea)", multiline=True, min_lines=6, max_lines=8)
    img_format_dd = ft.Dropdown(
        label="Formato",
        value="jpg",
        options=[ft.dropdown.Option("jpg"), ft.dropdown.Option("png"), ft.dropdown.Option("webp")],
        width=200
    )
    img_out_tf = ft.TextField(label="Salida fija", read_only=True, expand=True, value=IMG_OUT_DIR)
    img_progress = ft.ProgressBar(width=500, visible=False)
    img_status = ft.Text("", selectable=True)

    def on_pick_img_input(e: ft.FilePickerResultEvent):
        if e.files:
            state["img_input"] = e.files[0].path
            img_input_tf.value = state["img_input"]
            page.update()

    def pick_img_zip(_):
        pick_file.on_result = on_pick_img_input
        pick_file.pick_files(dialog_title="Selecciona ZIP", allow_multiple=False)

    def pick_img_folder(_):
        def after_dir(ev: ft.FilePickerResultEvent):
            if ev.path:
                state["img_input"] = ev.path
                img_input_tf.value = state["img_input"]
                page.update()
        pick_dir.get_directory_path(dialog_title="Selecciona carpeta de entrada")
        pick_dir.on_result = after_dir

    def run_images():
        if not state["img_input"]:
            toast("Selecciona una entrada (ZIP o carpeta).", ok=False)
            return

        codes = [c.strip() for c in img_codes_tf.value.splitlines() if c.strip()]
        if not codes:
            toast("Ingresa al menos un código.", ok=False)
            return

        fmt = img_format_dd.value or "jpg"
        in_path = state["img_input"]
        out_dir = IMG_OUT_DIR

        img_progress.visible = True
        img_progress.value = None
        img_status.value = "Procesando imágenes..."
        page.update()

        def job():
            set_busy(True)
            processed = 0

            if os.path.isfile(in_path) and in_path.lower().endswith(".zip"):
                temp_dir = extract_zip_to_temp(in_path)
                files = collect_images_from_dir(temp_dir, codes)
            elif os.path.isdir(in_path):
                files = collect_images_from_dir(in_path, codes)
            else:
                raise ValueError("La entrada debe ser un ZIP o una carpeta.")

            if not files:
                raise ValueError("No se encontraron imágenes para esos códigos.")

            with ThreadPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as ex:
                futures = [ex.submit(process_image, fp, out_dir, fmt) for fp in files]
                for f in futures:
                    if f.result():
                        processed += 1

            def ui_done():
                img_progress.visible = False
                img_status.value = f"✅ Listo: {processed} imágenes.\n📁 {out_dir}"
                set_busy(False)
                toast(f"Imágenes procesadas: {processed}")
                page.update()

            page.run_thread(ui_done)

        def on_error(e):
            img_progress.visible = False
            img_status.value = f"❌ Error: {e}"
            set_busy(False)
            toast(f"Error: {e}", ok=False)
            page.update()

        run_in_thread(job, on_error=on_error)

    tab_images = ft.Container(
        padding=16,
        content=ft.Column(
            [
                ft.Text("Imágenes", size=18, weight=ft.FontWeight.BOLD),
                ft.Text("Salida fija: SALIDAS/imagenes_procesadas", color=ft.Colors.GREY_700),
                ft.Divider(),
                ft.Row([img_input_tf, ft.FilledButton("ZIP", on_click=pick_img_zip), ft.OutlinedButton("Carpeta", on_click=pick_img_folder)]),
                img_codes_tf,
                ft.Row([img_format_dd, img_out_tf]),
                ft.Row([ft.FilledButton("Procesar", icon=ft.Icons.PLAY_ARROW, on_click=lambda _: run_images()),
                        ft.OutlinedButton("Abrir carpeta", icon=ft.Icons.FOLDER, on_click=lambda _: open_folder(IMG_OUT_DIR))]),
                img_progress,
                ft.Container(padding=12, border_radius=12, bgcolor=ft.Colors.GREY_100, content=img_status),
            ],
            spacing=12
        )
    )

    # =========================================================
    # TAB 2: CSV (-1) CHUNKS
    # =========================================================
    csv_input_tf = ft.TextField(label="CSV de entrada", read_only=True, expand=True)
    csv_out_tf = ft.TextField(label="Salida fija", read_only=True, expand=True, value=OUT_DIR)
    csv_total_lbl = ft.Text("Total productos a desactivar: 0", weight=ft.FontWeight.BOLD)
    csv_progress = ft.ProgressBar(width=500, visible=False)
    csv_status = ft.Text("", selectable=True)

    def on_pick_csv(e: ft.FilePickerResultEvent):
        if e.files:
            state["csv_input"] = e.files[0].path
            csv_input_tf.value = state["csv_input"]
            state["csv_rows"] = fast_count_csv_rows(state["csv_input"])
            csv_total_lbl.value = f"Total productos a desactivar: {state['csv_rows']}"
            page.update()

    def pick_csv(_):
        pick_file.on_result = on_pick_csv
        pick_file.pick_files(dialog_title="Selecciona CSV", allow_multiple=False, allowed_extensions=["csv"])

    def run_csv():
        if not state["csv_input"]:
            toast("Selecciona un CSV.", ok=False)
            return

        in_path = state["csv_input"]
        out_path = os.path.join(OUT_DIR, "productos_desactivar_-1.csv")

        csv_progress.visible = True
        csv_progress.value = None
        csv_status.value = "Procesando CSV en modo rápido (chunks)..."
        page.update()

        def job():
            set_busy(True)
            reader = pd.read_csv(in_path, sep=None, engine="python", chunksize=200_000)

            first = True
            total = 0
            for chunk in reader:
                chunk["Publicado"] = "-1"
                total += len(chunk)
                chunk.to_csv(out_path, index=False, encoding="utf-8-sig", mode="w" if first else "a", header=first)
                first = False

            def ui_done():
                csv_progress.visible = False
                csv_total_lbl.value = f"Total productos a desactivar: {total}"
                csv_status.value = f"✅ OK\n📦 Total: {total}\n📄 Archivo: {out_path}"
                set_busy(False)
                toast("CSV (-1) generado.")
                page.update()

            page.run_thread(ui_done)

        def on_error(e):
            csv_progress.visible = False
            csv_status.value = f"❌ Error: {e}"
            set_busy(False)
            toast(str(e), ok=False)
            page.update()

        run_in_thread(job, on_error=on_error)

    tab_csv = ft.Container(
        padding=16,
        content=ft.Column(
            [
                ft.Text("CSV (-1)", size=18, weight=ft.FontWeight.BOLD),
                ft.Text("Genera: SALIDAS/productos_desactivar_-1.csv", color=ft.Colors.GREY_700),
                ft.Divider(),
                ft.Row([csv_input_tf, ft.FilledButton("Seleccionar CSV", icon=ft.Icons.UPLOAD_FILE, on_click=pick_csv)]),
                csv_total_lbl,
                csv_out_tf,
                ft.Row([ft.FilledButton("Procesar", icon=ft.Icons.PLAY_ARROW, on_click=lambda _: run_csv()),
                        ft.OutlinedButton("Abrir carpeta", icon=ft.Icons.FOLDER, on_click=lambda _: open_folder(OUT_DIR))]),
                csv_progress,
                ft.Container(padding=12, border_radius=12, bgcolor=ft.Colors.GREY_100, content=csv_status),
            ],
            spacing=12
        )
    )

    # =========================================================
    # TAB 3: FNB (Canales en checklist + tabla SKUs sin imagen)
    # =========================================================
    fnb_excel_tf = ft.TextField(label="Excel origen", read_only=True, expand=True)
    fnb_images_tf = ft.TextField(label="Archivo de imágenes (SKU+Imágenes)", read_only=True, expand=True)
    fnb_out_tf = ft.TextField(label="Salida fija", read_only=True, expand=True, value=OUT_DIR)

    fnb_total_lbl = ft.Text("Total productos a cargar (plantilla final): 0", weight=ft.FontWeight.BOLD)
    fnb_sinimg_lbl = ft.Text("SKUs sin imagen: 0", weight=ft.FontWeight.BOLD)

    canales_list = ft.ListView(height=180, spacing=2, padding=8)
    fnb_progress = ft.ProgressBar(width=500, visible=False)
    fnb_status = ft.Text("", selectable=True)

    sku_table = ft.DataTable(columns=[ft.DataColumn(ft.Text("SKU sin imagen"))], rows=[])
    btn_copiar_skus = ft.OutlinedButton(
        "Copiar SKUs",
        icon=ft.Icons.CONTENT_COPY,
        disabled=True,
        on_click=lambda e: (
            page.set_clipboard("\n".join(state["fnb_skus_sin_img"])),
            toast(f"Copiados {len(state['fnb_skus_sin_img'])} SKUs.")
        )
    )

    def fill_sku_table(skus: list[str]):
        sku_table.rows = [ft.DataRow(cells=[ft.DataCell(ft.Text(s))]) for s in skus[:1000]]
        btn_copiar_skus.disabled = (len(skus) == 0)
        fnb_sinimg_lbl.value = f"SKUs sin imagen: {len(skus)}"
        page.update()

    def rebuild_canales_checklist():
        canales_list.controls.clear()

        def on_change(e, canal: str):
            if e.control.value:
                if canal not in state["fnb_canales_eliminar"]:
                    state["fnb_canales_eliminar"].append(canal)
            else:
                if canal in state["fnb_canales_eliminar"]:
                    state["fnb_canales_eliminar"].remove(canal)

            update_fnb_preview_counts()
            page.update()

        for c in state["fnb_canales_disponibles"]:
            canales_list.controls.append(
                ft.Checkbox(
                    label=str(c),
                    value=(c in state["fnb_canales_eliminar"]),
                    on_change=lambda e, cc=c: on_change(e, cc)
                )
            )

    def update_fnb_preview_counts():
        df_min = state["fnb_df_min"]
        if df_min is None:
            fnb_total_lbl.value = "Total productos a cargar (plantilla final): 0"
            return
        df_filtered = apply_fnb_filters(df_min, state["fnb_canales_eliminar"])
        state["fnb_rows_preview"] = int(len(df_filtered))
        fnb_total_lbl.value = f"Total productos a cargar (plantilla final): {state['fnb_rows_preview']}"

    def on_pick_fnb_excel(e: ft.FilePickerResultEvent):
        if e.files:
            state["fnb_excel_input"] = e.files[0].path
            fnb_excel_tf.value = state["fnb_excel_input"]

            # Preview rápido
            try:
                xls = pd.ExcelFile(state["fnb_excel_input"])
                sheet = xls.sheet_names[0]

                head = pd.read_excel(state["fnb_excel_input"], sheet_name=sheet, nrows=0)
                cols = [c.strip() for c in head.columns.tolist()]

                needed_min = ["ESTADO DEL PRODUCTO", "CATEGORIA REAL", "BaseImag.", "PRECIO", "CANAL", "CODIGO SKU"]
                usecols = [c for c in needed_min if c in cols]

                df_min = pd.read_excel(state["fnb_excel_input"], sheet_name=sheet, usecols=usecols)
                df_min.columns = df_min.columns.str.strip()
                state["fnb_df_min"] = df_min

                if "CANAL" in df_min.columns:
                    state["fnb_canales_disponibles"] = sorted([str(x) for x in df_min["CANAL"].dropna().unique().tolist()])
                else:
                    state["fnb_canales_disponibles"] = []

                state["fnb_canales_eliminar"] = []
                rebuild_canales_checklist()
                update_fnb_preview_counts()

            except Exception as ex:
                toast(f"Error leyendo Excel para canales/preview: {ex}", ok=False)

            page.update()

    def pick_fnb_excel(_):
        pick_file.on_result = on_pick_fnb_excel
        pick_file.pick_files(dialog_title="Selecciona Excel", allow_multiple=False, allowed_extensions=["xlsx", "xls"])

    def on_pick_fnb_images(e: ft.FilePickerResultEvent):
        if e.files:
            state["fnb_images_input"] = e.files[0].path
            fnb_images_tf.value = state["fnb_images_input"]
            page.update()

    def pick_fnb_images(_):
        pick_file.on_result = on_pick_fnb_images
        pick_file.pick_files(dialog_title="Selecciona archivo imágenes", allow_multiple=False, allowed_extensions=["csv", "xlsx", "xls"])

    def run_fnb():
        if not state["fnb_excel_input"]:
            toast("Selecciona el Excel origen.", ok=False)
            return
        if not state["fnb_images_input"]:
            toast("Selecciona el archivo de imágenes.", ok=False)
            return

        excel_path = state["fnb_excel_input"]
        images_path = state["fnb_images_input"]
        out_csv = os.path.join(OUT_DIR, "plantilla_FNB.csv")

        fnb_progress.visible = True
        fnb_progress.value = None
        fnb_status.value = "Procesando FNB (modo rápido)..."
        page.update()

        def job():
            set_busy(True)

            xls = pd.ExcelFile(excel_path)
            sheet = xls.sheet_names[0]

            head = pd.read_excel(excel_path, sheet_name=sheet, nrows=0)
            cols = [c.strip() for c in head.columns.tolist()]

            needed = [
                "ESTADO DEL PRODUCTO", "CATEGORIA REAL", "BaseImag.", "PRECIO", "CANAL",
                "CODIGO SKU", "PRODUCTO", "PROVEEDOR", "MARCA", "TIPO PRODUCTO",
                "CARACTERISTICAS", "CODIGO PROVEEDOR", "CATALOGO", "TIPO"
            ]
            usecols = [c for c in needed if c in cols]

            df = pd.read_excel(excel_path, sheet_name=sheet, usecols=usecols)
            df.columns = df.columns.str.strip()

            plantilla, w1 = build_fnb_template(df, canales_a_eliminar=state["fnb_canales_eliminar"])
            total_final = len(plantilla)

            # ✅ NUEVO: lectura robusta de archivo de imágenes (evita KeyError 'Imágenes')
            dfimg = load_images_file(images_path)

            plantilla2, w2, skus_sin_img = merge_images_by_sku(plantilla, dfimg)
            state["fnb_skus_sin_img"] = skus_sin_img

            plantilla2.to_csv(out_csv, index=False, encoding="utf-8-sig")

            warnings = w1 + w2
            warn_txt = ""
            if warnings:
                warn_txt = "\n\n⚠️ Observaciones:\n- " + "\n- ".join(warnings)

            def ui_done():
                fnb_progress.visible = False
                fnb_total_lbl.value = f"Total productos a cargar (plantilla final): {total_final}"
                fill_sku_table(state["fnb_skus_sin_img"])
                fnb_status.value = f"✅ OK\n📦 Total: {total_final}\n📄 CSV: {out_csv}{warn_txt}"
                set_busy(False)
                toast("Plantilla FNB generada.")
                page.update()

            page.run_thread(ui_done)

        def on_error(e):
            fnb_progress.visible = False
            fnb_status.value = f"❌ Error: {e}"
            set_busy(False)
            toast(str(e), ok=False)
            page.update()

        run_in_thread(job, on_error=on_error)

    tab_fnb = ft.Container(
        padding=16,
        content=ft.Column(
            [
                ft.Text("Plantilla FNB", size=18, weight=ft.FontWeight.BOLD),
                ft.Text("Genera: SALIDAS/plantilla_FNB.csv", color=ft.Colors.GREY_700),
                ft.Divider(),

                ft.Text("1) Excel origen", weight=ft.FontWeight.BOLD),
                ft.Row([fnb_excel_tf, ft.FilledButton("Seleccionar Excel", icon=ft.Icons.UPLOAD_FILE, on_click=pick_fnb_excel)]),

                ft.Row([fnb_total_lbl, ft.Container(width=20), fnb_sinimg_lbl]),

                ft.Text("2) Canales a eliminar (opcional)", weight=ft.FontWeight.BOLD),
                ft.Container(
                    border_radius=12,
                    bgcolor=ft.Colors.GREY_100,
                    padding=8,
                    content=canales_list
                ),

                ft.Text("3) Archivo de imágenes (SKU + Imágenes)", weight=ft.FontWeight.BOLD),
                ft.Row([fnb_images_tf, ft.FilledButton("Seleccionar archivo", icon=ft.Icons.IMAGE_SEARCH, on_click=pick_fnb_images)]),

                fnb_out_tf,

                ft.Row([
                    ft.FilledButton("Procesar", icon=ft.Icons.PLAY_ARROW, on_click=lambda _: run_fnb()),
                    ft.OutlinedButton("Abrir carpeta", icon=ft.Icons.FOLDER, on_click=lambda _: open_folder(OUT_DIR)),
                    btn_copiar_skus,
                ]),

                fnb_progress,

                ft.Text("SKUs sin imagen (vista hasta 1000)", weight=ft.FontWeight.BOLD),
                ft.Container(
                    height=240,
                    padding=8,
                    border_radius=12,
                    bgcolor=ft.Colors.GREY_50,
                    border=ft.border.all(1, ft.Colors.GREY_200),
                    content=ft.ListView(controls=[sku_table], expand=True),
                ),

                ft.Container(padding=12, border_radius=12, bgcolor=ft.Colors.GREY_100, content=fnb_status),
            ],
            spacing=12
        )
    )

    # ----------------------------
    # Layout con Tabs
    # ----------------------------
    header = ft.Row(
        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
        controls=[
            ft.Row(
                spacing=10,
                controls=[
                    ft.Icon(ft.Icons.AUTO_AWESOME, size=24),
                    ft.Text("Suite de Automatización", size=20, weight=ft.FontWeight.BOLD),
                ],
            ),
            ft.TextButton(
                "Desarrollado por: Ing. Jesus Apolaya",
                icon=ft.Icons.LINK,
                on_click=lambda e: page.launch_url("https://www.linkedin.com/in/jesus-apolaya-8814b11b8/"),
            )
        ]
    )

    tabs = ft.Tabs(
        selected_index=1,
        animation_duration=250,
        tabs=[
            ft.Tab(text="Imágenes", icon=ft.Icons.IMAGE, content=tab_images),
            ft.Tab(text="CSV (-1)", icon=ft.Icons.TABLE_VIEW, content=tab_csv),
            ft.Tab(text="Plantilla FNB", icon=ft.Icons.FACT_CHECK, content=tab_fnb),
        ],
        expand=1
    )

    page.add(header, ft.Divider(height=1), tabs)


if __name__ == "__main__":
    ft.app(target=main, view=ft.FLET_APP)
