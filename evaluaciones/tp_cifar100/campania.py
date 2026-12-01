"""Ejecuta una campaña reproducible de entrenamiento y evaluación.

Ejemplos:
  # Primero inspeccionar arquitectura, MACs y RAM (rápido):
  uv run python campania.py --modo rapido

  # Entrenar candidatos, cuantizar y medir en CPU (resultado oficial):
  uv run python campania.py --modo completo --epocas 200

  # Volver a generar la tabla desde los JSON existentes, sin entrenar:
  uv run python campania.py --solo-resumen

El script no usa el test durante el entrenamiento. La única medición sobre el
test es la que realiza evaluar.py al final de cada candidato.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path


RAIZ = Path(__file__).resolve().parent
SALIDAS_DEFAULT = RAIZ / "salidas" / "campania"
CANDIDATOS = {
    "bronce": "candidato_bronce",
    "plata": "candidato_plata",
    "oro": "candidato_oro",
    "oro_capaz": "candidato_oro_capaz",
}


def ejecutar(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, cwd=RAIZ, env=env, check=True)


def leer_json(ruta: Path) -> dict:
    if not ruta.exists():
        return {}
    try:
        return json.loads(ruta.read_text())
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"JSON inválido: {ruta}") from exc


def porcentaje(valor: object) -> str:
    return "" if valor is None else f"{100 * float(valor):.2f}%"


def kb(valor: object) -> str:
    return "" if valor is None else f"{float(valor) / 1024:.1f}"


def escribir_resumen(salidas: Path, filas: list[dict]) -> None:
    """Deja un archivo apto para planilla y otro breve para el informe."""
    salidas.mkdir(parents=True, exist_ok=True)
    columnas = [
        "objetivo", "modelo", "parametros", "macs", "pico_activaciones_bytes",
        "pesos_bytes", "acc_float", "acc_int8", "nivel", "niveles", "compite", "score", "errores",
    ]
    with (salidas / "metricas.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columnas)
        w.writeheader()
        for fila in filas:
            w.writerow({c: fila.get(c, "") for c in columnas})

    lineas = [
        "# Métricas de la campaña", "",
        "Los resultados completos (pesos y accuracy int8) son oficiales sólo si se "
        "generaron con `--modo completo --device cpu`.", "",
        "| Objetivo | Modelo | MACs (M) | Pico (KB) | Pesos (KB) | Float | Int8 | Nivel | Score |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for r in filas:
        score = "" if r.get("score") is None else f"{float(r['score']):.4f}"
        lineas.append(
            f"| {r.get('objetivo', '')} | {r.get('modelo', '')} | "
            f"{float(r.get('macs', 0)) / 1e6:.2f} | {kb(r.get('pico_activaciones_bytes'))} | "
            f"{kb(r.get('pesos_bytes'))} | {porcentaje(r.get('acc_float'))} | "
            f"{porcentaje(r.get('acc_int8'))} | {r.get('nivel') or ''} | "
            f"{score} |"
        )
        if r.get("errores"):
            lineas.append(f"\n  - Error: {'; '.join(r['errores'])}")
    (salidas / "metricas.md").write_text("\n".join(lineas) + "\n")
    print(f"\nResumen: {salidas / 'metricas.csv'}")
    print(f"Informe:  {salidas / 'metricas.md'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modo", choices=("rapido", "completo"), default="rapido")
    ap.add_argument("--epocas", type=int, default=200)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--entrenar-device", choices=("auto", "cpu", "cuda", "mps"), default="auto",
                    help="dispositivo de entrenamiento; en Apple Silicon, auto usa MPS")
    ap.add_argument("--salidas", type=Path, default=SALIDAS_DEFAULT)
    ap.add_argument("--niveles", nargs="+", choices=tuple(CANDIDATOS), default=list(CANDIDATOS))
    ap.add_argument("--sin-kd", action="store_true", help="entrenar sin distillation")
    ap.add_argument("--solo-evaluar", action="store_true", help="usar ONNX existentes, sin entrenar")
    ap.add_argument("--solo-resumen", action="store_true", help="no ejecutar nada; reconstruir la tabla")
    args = ap.parse_args()
    if args.epocas <= 0 or args.bs <= 0:
        ap.error("--epocas y --bs deben ser positivos")

    salidas = args.salidas.resolve()
    salidas.mkdir(parents=True, exist_ok=True)
    filas: list[dict] = []
    teacher = RAIZ / "baseline_resnet56.pth"
    if not args.solo_resumen:
        for objetivo in args.niveles:
            nombre = CANDIDATOS[objetivo]
            onnx = salidas / f"{objetivo}.onnx"
            if not args.solo_evaluar:
                cmd = [sys.executable, "entrenar.py", nombre, "--epocas", str(args.epocas),
                       "--bs", str(args.bs), "--seed", str(args.seed), "--nombre", objetivo,
                       "--salidas", str(salidas), "--device", args.entrenar_device]
                if not args.sin_kd:
                    cmd += ["--teacher", str(teacher)]
                ejecutar(cmd)
            if not onnx.exists():
                raise FileNotFoundError(f"No existe {onnx}; ejecute sin --solo-evaluar primero.")
            resultado = salidas / f"{objetivo}.metricas.json"
            cmd = [sys.executable, "evaluar.py", str(onnx), "--json", str(resultado)]
            if args.modo == "rapido":
                cmd.append("--rapido")
            else:
                cmd += ["--device", args.device]
            env = os.environ.copy()
            env["PYTHONHASHSEED"] = "0"
            ejecutar(cmd, env)

    # El reporte debe conservar los experimentos ya evaluados aunque esta
    # invocación haya trabajado sobre un solo nivel.
    for objetivo in CANDIDATOS:
        r = leer_json(salidas / f"{objetivo}.metricas.json")
        if r:
            r["objetivo"] = objetivo
            filas.append(r)
    escribir_resumen(salidas, filas)


if __name__ == "__main__":
    main()
