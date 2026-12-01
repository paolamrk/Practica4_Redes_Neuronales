### Parte 4 — Evaluación final e interpretación

El modelo final se eligió **solo con validación**, a partir de las ganadoras de las 5 familias de la Parte 3. La única que superó a la base con evidencia fue el ancho (32, 64): validación media 0.9092 contra 0.9035 de su base, con 0.14 puntos de variación entre semillas. Kernel 5×5 y BatchNorm empataron dentro del ruido, y dropout y aumento perdieron. Con esa configuración (220,234 parámetros, sin aumento) se entrenó el modelo final 5 épocas (semilla 42) y se evaluó **una sola vez** en la prueba: **exactitud 0.9136**, contra 0.9114 en validación. La diferencia (+0.22 puntos) está dentro del error de muestreo (≈ ±0.3–0.4 puntos). *Comando:* `python cnn_lab_scaffold.py --part interpret --epochs 5`.

| # | Real → Predicha | Errores |
|---|---|---|
| 1 | Camisa → Camiseta | 154 |
| 2 | Camisa → Abrigo | 96 |
| 3 | Camisa → Suéter | 96 |
| 4 | Abrigo → Suéter | 63 |
| 5 | Suéter → Abrigo | 47 |

Los errores se concentran en **Camisa** (62.4 % de acierto, contra 89.6–99.3 % en las demás clases), que a 28×28 se confunde con camisetas, suéteres y abrigos, porque lo que la distingue (botones y cuello) ocupa muy pocos píxeles. Los filtros de la primera capa son detectores de bordes y líneas con distintas orientaciones. En la primera capa, los mapas separan relleno, contorno, suela y fondo; en la segunda, responden a partes más grandes, como la suela, la diagonal de la caña o el talón. La mayoría de los errores revisados son ambiguos incluso para una persona; los errores claros del modelo ignoran detalles finos, como una fila de botones o unos bolsillos. *Figuras:* `04_confusion.png`, `04_filtros.png`, `04_mapas_activacion.png`, `04_errores.png`.

*(Aquí van P4.1–P4.4 de la sección 6, resumidas.)*
