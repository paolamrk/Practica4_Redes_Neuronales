### Familia bn (Jorge)

**Hipótesis.** Esperábamos que BatchNorm acelerara el entrenamiento (validación más alta en la época 1), con una exactitud
final igual o algo mejor, una brecha igual o menor y un costo de +48 parámetros y épocas algo más lentas.

| Variante | Semilla | Parámetros | Val acc | Train acc | Brecha (train−val) | s/época |
|---|---|---|---|---|---|---|
| use_bn=False | 42 | 105,866 | 0.9024 | 0.9122 | +0.0200 | 7.7 |
| use_bn=True | 42 | 105,914 | 0.9072 | 0.9222 | +0.0260 | 8.4 |
| use_bn=False | 7 | 105,866 | 0.9014 | 0.9136 | +0.0122 | 7.2 |
| use_bn=True | 7 | 105,914 | 0.9010 | 0.9209 | +0.0199 | 8.7 |
| **use_bn=False** ← ganadora | media | 105,866 | **0.9019** | 0.9129 | +0.0161 | 7.5 |
| **use_bn=True** | media | 105,914 | **0.9041** | 0.9215 | +0.0229 | 8.5 |

*Comandos:* `python cnn_lab_scaffold.py --part ablation --ablation bn --epochs 4 --seed 42` y `python cnn_lab_scaffold.py --part ablation --ablation bn --epochs 4 --seed 7 --out outputs/seed7`. *Figuras:* `outputs/03_ablacion_bn.png`, `outputs/seed7/03_ablacion_bn.png`.

**Resultado.** BN acelera el inicio (≈ +2 puntos de validación en la época 1), pero al final de 4 épocas el resultado es
un empate dentro del ruido entre semillas, la brecha no baja y cada época es ≈ 25 % más lenta. Mejor media: **use_bn=True** (0.9041). Diferencia contra use_bn=False: +0.22 pts; variación entre semillas: 0.62 pts. → **empate: 'use_bn=True' no supera el ruido → se queda la base**. Ganadora: `use_bn=False`.

*(Aquí van las respuestas P3.1–P3.4 de la sección 4, resumidas.)*

### Resumen de la Parte 3: ganadora de cada familia (solo validación)

| Familia | Responsable | Ganadora (validación) | Val acc media | vs. base | Veredicto |
|---|---|---|---|---|---|
| width | Dafne | `c1=32, c2=64` | 0.9092 | +0.57 pts | el cambio gana con evidencia |
| kernel | Dafne | `k=3` | 0.9035 | +0.00 pts | empate: 'k=5' no supera el ruido → se queda la base |
| bn | Jorge | `use_bn=False` | 0.9019 | +0.00 pts | empate: 'use_bn=True' no supera el ruido → se queda la base |
| dropout | Paola | `p_drop=0.0` | 0.9019 | +0.00 pts | la base gana |
| augment | Paola | `augment=False` | 0.9019 | +0.00 pts | la base gana |

**Modelo final elegido para la Parte 4:** width: c1=32, c2=64 (`{'c1': 32, 'c2': 64}`, augment=False).