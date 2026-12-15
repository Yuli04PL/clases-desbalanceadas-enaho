"""Ejecuta el proyecto completo en orden.  Uso: python run_all.py [--desde 1]"""
import os
import runpy
import sys
import time

os.environ.setdefault("MPLBACKEND", "Agg")   # guarda las figuras sin abrir ventanas
PASOS = ["01_integracion.py", "02_limpieza.py", "03_exploracion.py", "04_modelo_base.py",
         "05_remuestreo_y_pesos.py", "06_umbral.py", "07_fuga_smote.py", "08_evaluacion_final.py",
         "09_robustez.py", "10_puno.py"]
desde = int(sys.argv[sys.argv.index("--desde") + 1]) if "--desde" in sys.argv else 2
for paso in PASOS[desde - 1:]:
    inicio = time.time()
    print(f"\n{'=' * 70}\n▶ {paso}\n{'=' * 70}")
    runpy.run_path(paso, run_name="__main__")
    print(f"✓ {paso} ({time.time() - inicio:.0f} s)")
