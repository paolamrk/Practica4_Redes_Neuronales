## Bitácora de uso de IA — Integrante 1 (Dafne Yazinari Arenas Garduño)

* **Fecha:** 30 de noviembre de 2026
* **Herramienta:** Gemini
* **Registro de consultas de apoyo y depuración:**
  1. **Prompt 1 (Solución de bloqueo de entorno en Windows/OneDrive):** *"Al ejecutar `pip install torch` dentro de mi entorno virtual `.venv` en una carpeta de OneDrive me aparece `Error al ejecutar el programa 'pip.exe': Acceso denegado`. ¿Cómo instalo las dependencias sin conflictos?"*
     * **Resumen de respuesta:** Explicó que OneDrive y la indexación de VS Code bloquean temporalmente los ejecutables `.exe` dentro de `.venv`, recomendando invocar el instalador como módulo mediante `python -m pip install` con la versión ligera de PyTorch para CPU.
     * **Uso y verificación:** Se aplicó el comando `python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` y `matplotlib`, verificando la instalación exitosa con `python cnn_lab_scaffold.py --part data`.
  2. **Prompt 2 (Verificación de dimensiones y cálculo de parámetros en PyTorch):** *"¿Cómo afecta usar `bias=False` cuando `use_bn=True` en `nn.Conv2d` y cómo comprobar con una prueba de cordura en consola que `SimpleCNN` devuelve la forma `(8, 10)` y `105,866` parámetros?"*
     * **Resumen de respuesta:** Aclaró que `BatchNorm2d` ya incluye su propio parámetro desplazable ($\beta$), haciendo redundante el sesgo de la convolución, y proporcionó el comando de una línea con `torch.randn(8, 1, 28, 28)` y `sum(p.numel() for p in model.parameters())`.
     * **Uso y verificación:** Se ejecutó la prueba en terminal obteniendo exactamente `torch.Size([8, 10]) 105866`, coincidiendo con el cálculo hecho a mano capa por capa.
  3. **Prompt 3 (Organización de salidas para múltiples semillas en CLI):** *"El script `cnn_lab_scaffold.py` guarda siempre `03_ablacion_width.json` en `outputs/`. ¿Cómo ejecuto la segunda semilla sin sobrescribir los resultados de la primera?"*
     * **Resumen de respuesta:** Señaló el argumento `--out` definido en `argparse` dentro de `main()` para redirigir los resultados de la segunda semilla a un subdirectorio (`--out outputs/seed7`).
     * **Uso y verificación:** Se ejecutaron las corridas con `--seed 42 --out outputs` y `--seed 7 --out outputs/seed7`, conservando intactos ambos conjuntos de archivos `.json` y `.png`.

### Reflexión Individual (Integrante 1)
Durante el desarrollo de esta práctica, el apoyo de la herramienta de IA resultó especialmente útil en la resolución de problemas de entorno y en la estructuración experimental. En particular, cuando Windows y OneDrive bloquearon la ejecución directa de `pip.exe` dentro del entorno virtual, la sugerencia de invocar `python -m pip` con el índice exclusivo para CPU permitió instalar PyTorch sin descargar paquetes innecesarios de GPU ni mover el repositorio local. Asimismo, el uso del argumento `--out` para separar las ejecuciones de las semillas 42 y 7 evitó que se sobrescribieran los archivos JSON de mis ablaciones.

Por otro lado, detecté una limitación importante al consultar inicialmente la estructura de `SimpleCNN` sin haber revisado a detalle el código base del profesor: una propuesta genérica agrupaba las capas en sub-bloques anidados (`self.block1`, `self.block2`), lo cual habría provocado un fallo en las funciones `plot_filters` y `plot_feature_maps` de `cnn_lab_scaffold.py`, ya que estas esperan que `self.features` sea una secuencia plana donde `self.features[0]` sea directamente la primera capa `nn.Conv2d`. Contrastar la sugerencia con el código fuente me permitió corregir la estructura a tiempo.

Finalmente, el aprendizaje clave que obtuve más allá de la IA fue comprender el costo computacional real de las redes convolucionales: calcular a mano los $105,866$ parámetros y observar en los experimentos de `width` y `kernel` cómo el $95\%$ de los parámetros se concentran en la primera capa lineal tras el `Flatten`, mientras que el tiempo por época depende principalmente de las operaciones de convolución y no solo del conteo total de pesos.
