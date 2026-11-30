### Familia augment (Paola)

**Hipótesis.** Esperábamos que el aumento (desplazamiento de ±2 px y volteo horizontal con p = 0.5, solo en entrenamiento) redujera la brecha train−val y diera una validación igual o algo mayor, a cambio de un entrenamiento un poco más lento.

| Variante | Semilla | Parámetros | Val acc | Train acc | Brecha (train−val) | s/época |
|---|---|---|---|---|---|---|
| augment=False | 42 | 105,866 | 0.9024 | 0.9122 | +0.0200 | 9.2 |
| augment=True | 42 | 105,866 | 0.8748 | 0.8732 | +0.0044 | 9.7 |
| augment=False | 7 | 105,866 | 0.9014 | 0.9136 | +0.0122 | 9.1 |
| augment=True | 7 | 105,866 | 0.8808 | 0.8695 | -0.0113 | 9.7 |
| **augment=False** ← ganadora | media | 105,866 | **0.9019** | 0.9129 | +0.0161 | 9.2 |
| **augment=True** | media | 105,866 | **0.8778** | 0.8713 | -0.0035 | 9.7 |

*Comandos:* `python cnn_lab_scaffold.py --part ablation --ablation augment --epochs 4 --seed 42` y `python cnn_lab_scaffold.py --part ablation --ablation augment --epochs 4 --seed 7 --out outputs/seed7`. *Figuras:* `outputs/03_ablacion_augment.png`, `outputs/seed7/03_ablacion_augment.png`.

**Resultado.** El aumento redujo la brecha, pero bajó la validación de forma consistente con ambas semillas. Con 4 épocas el modelo base casi no sobreajusta, así que la regularización extra le quita más de lo que le da. Además, el volteo horizontal tiene sentido para la ropa, pero no para el calzado de Fashion-MNIST, que siempre está orientado hacia el mismo lado. Mejor media: **augment=False** (0.9019). Diferencia contra augment=True: +2.41 pts; variación entre semillas: 0.60 pts. → **la base gana**. Ganadora: `augment=False`.

### Familia dropout (Paola)

**Hipótesis.** Esperábamos que, con solo 4 épocas, el dropout redujera la brecha (incluso a valores negativos con p = 0.5) pero solo ralentizara el aprendizaje, sin mejorar la validación, con el mismo costo de inferencia.

| Variante | Semilla | Parámetros | Val acc | Train acc | Brecha (train−val) | s/época |
|---|---|---|---|---|---|---|
| p_drop=0.0 | 42 | 105,866 | 0.9024 | 0.9122 | +0.0200 | 8.7 |
| p_drop=0.3 | 42 | 105,866 | 0.8874 | 0.8903 | +0.0029 | 8.9 |
| p_drop=0.5 | 42 | 105,866 | 0.8880 | 0.8700 | -0.0180 | 9.0 |
| p_drop=0.0 | 7 | 105,866 | 0.9014 | 0.9136 | +0.0122 | 8.9 |
| p_drop=0.3 | 7 | 105,866 | 0.8970 | 0.8914 | -0.0056 | 9.3 |
| p_drop=0.5 | 7 | 105,866 | 0.8892 | 0.8678 | -0.0214 | 9.0 |
| **p_drop=0.0** ← ganadora | media | 105,866 | **0.9019** | 0.9129 | +0.0161 | 8.8 |
| **p_drop=0.3** | media | 105,866 | **0.8922** | 0.8909 | -0.0013 | 9.1 |
| **p_drop=0.5** | media | 105,866 | **0.8886** | 0.8689 | -0.0197 | 9.0 |

*Comandos:* `python cnn_lab_scaffold.py --part ablation --ablation dropout --epochs 4 --seed 42` y `python cnn_lab_scaffold.py --part ablation --ablation dropout --epochs 4 --seed 7 --out outputs/seed7`. *Figuras:* `outputs/03_ablacion_dropout.png`, `outputs/seed7/03_ablacion_dropout.png`.

**Resultado.** Se cumplió: la validación baja al subir p y la brecha se vuelve negativa, porque en train() la red trabaja con la mitad de sus neuronas y en eval() con todas. La ventaja de p = 0 sobre p = 0.3 es pequeña (del orden del ruido entre semillas); contra p = 0.5 es clara. Mejor media: **p_drop=0.0** (0.9019). Diferencia contra p_drop=0.3: +0.97 pts; variación entre semillas: 0.96 pts. → **la base gana**. Ganadora: `p_drop=0.0`.

*(Aquí van las respuestas P3.1–P3.4 de las secciones 3 y 4, resumidas.)*