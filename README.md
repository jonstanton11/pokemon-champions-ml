# ¿Se puede predecir quién gana un combate de Pokémon Champions?

Clasificación binaria del ganador de un combate competitivo (VGC) **antes de empezar**, a partir
solo de los dos equipos: especies, objetos, habilidades, naturalezas y movimientos. No se usan la
identidad, el historial ni la clasificación de los jugadores, y tampoco los teratipos.

**Resultado:** sobre 42.284 combates de torneos posteriores al entrenamiento, la mejor regresión
logística acierta el **57,85 %** (ROC-AUC 0,613), frente al 54,83 % de un modelo que solo mira
las especies. Es una mejora real pero modesta: la composición del equipo explica una parte pequeña
del resultado.

## Datos

Torneos públicos de *Pokémon Champions* publicados en [play.limitlesstcg.com](https://play.limitlesstcg.com),
del 8 de abril al 28 de octubre de 2026, en tres regulaciones (M-A, M-B y M-C).

| Fichero | Filas | Contenido |
|---|---:|---|
| `torneos.csv` | 1.617 | Evento, fecha, regulación, formato y fases |
| `participaciones.csv` | 85.697 | Jugador en un torneo, resultado final y sus seis Pokémon |
| `combates.csv` | 210.338 | Emparejamiento, ronda, fase y ganador |
| `pokemon_equipos.csv` | 504.000 | Set de cada Pokémon: objeto, habilidad, naturaleza, cuatro movimientos |
| `ml_pokemon_X.csv` / `ml_pokemon_y.csv` | 205.783 | Matriz antigua de diferencias de especies (−1/0/1) y objetivo |

**Los datos no están en el repositorio.** Incluyen el usuario, el nombre y el país de cada
jugador, y ocupan unos 270 MB. El código que los descargó tampoco forma parte de este proyecto.
Para ejecutar el notebook hay que colocar esos seis CSV en `datos_limitless/`, junto al notebook.

## Método

1. **Auditoría de calidad.** Duplicados por clave (3 torneos, 130 participaciones, 296 combates),
   combates sin cruce, equipos incompletos y coherencia de la etiqueta con el ganador real.
   Una naturaleza no declarada queda marcada como desconocida, nunca se inventa.
2. **Exploración no supervisada** de la regulación M-C (7.409 composiciones únicas): K-means con
   silueta coseno (máximo 0,10, grupos poco separados) y PCA (PC1 + PC2 explican el 12,2 %).
3. **Variables por equipo**, en una matriz dispersa de 85.567 equipos: especie, objeto, habilidad,
   naturaleza y movimientos, sus combinaciones dentro del mismo Pokémon, parejas de especies y
   28 indicadores tácticos (Fake Out, Trick Room, Tailwind, Protect, clima, redirección…).
   El vocabulario se aprende **solo con el entrenamiento** de cada regulación.
4. **Corte temporal por regulación.** Los últimos torneos son el test y un torneo nunca aparece
   en dos particiones. Dentro del entrenamiento, los torneos más recientes sirven de validación
   para elegir el modelo y la regularización `C`.
5. **Modelos.** Regresión logística **simétrica** sobre la diferencia entre los dos equipos
   (intercambiar los equipos invierte la predicción), árbol pequeño y LightGBM con 350 variables
   por equipo elegidas con `chi2` en el entrenamiento.
6. **Bootstrap por torneo completo** para ver si la mejora se mantiene al cambiar de torneos.

## Resultados

Test: 42.284 combates de las tres regulaciones, los mismos para todos los modelos.

| Modelo | Accuracy | ROC-AUC | Log Loss |
|---|---:|---:|---:|
| Solo especies (referencia) | 54,83 % | 0,567 | 0,690 |
| Equipos completos | 57,05 % | 0,602 | 0,686 |
| Equipos completos + parejas | 57,29 % | 0,603 | 0,691 |
| LightGBM | 55,98 % | 0,584 | 0,683 |
| LightGBM + clúster | 56,02 % | 0,585 | 0,683 |
| **Logística con validación temporal** | **57,85 %** | **0,613** | **0,672** |

La confianza de LightGBM está bien ordenada: cuanto más seguro está, más acierta.

| Confianza | Combates | Accuracy |
|---|---:|---:|
| 50–52 % | 15.642 | 51,8 % |
| 52–55 % | 15.144 | 55,6 % |
| 55–60 % | 9.570 | 60,7 % |
| 60–65 % | 1.803 | 68,4 % |
| 65–70 % | 119 | 84,0 % |

El bootstrap por torneo confirma la mejora de la logística con validación temporal en M-A
(+0,86 puntos, IC95 0,29 a 1,52) y M-B (+0,81, IC95 0,17 a 1,47), pero no en M-C
(−0,52, IC95 −1,64 a 0,43), la regulación con menos torneos de test.

### Reproducibilidad

El notebook se volvió a ejecutar de principio a fin el 4 de diciembre de 2026 con los mismos CSV.
El mejor modelo (57,85 %), las métricas por regulación de la logística con validación temporal y la
tabla de confianza salen idénticos. Los modelos que se ajustan con SGD o MiniBatchKMeans varían
en la tercera cifra decimal: "Equipos completos + parejas" pasa de 57,29 % a 57,28 %, "LightGBM
+ clúster" de 56,02 % a 56,10 % y los intervalos del bootstrap se mueven menos de 0,03 puntos.
Las conclusiones no cambian. El notebook guarda los resultados de la ejecución original, que son
los que usa el informe.

## Límites

- Lo que decide la mayoría de combates no está en la lista de equipo: qué cuatro Pokémon se
  sacan, en qué orden y las decisiones durante la partida.
- Los porcentajes de uso y victoria son descriptivos: no ajustan por la habilidad del jugador
  ni por los rivales, y no son efectos causales.
- Los torneos de Limitless no son una muestra aleatoria de todos los combates del juego.

## Estructura

```
PokemonChampion.ipynb        Análisis completo, con los resultados guardados
requirements.txt             Dependencias del notebook
informe/
  informe_pokemon_champions.tex   Informe de 6 páginas (XeLaTeX)
  mc_sets_cards.tex               Fichas de los cinco sets de M-C
  figuras/                        16 figuras vectoriales del informe
  generar_graficos_seaborn.py     Redibuja 11 figuras a partir de las cifras del notebook
  analisis_mc_seaborn.py          Recalcula las cifras de M-C y sus 5 figuras desde los CSV
  mc_stats.json                   Cifras de la sección M-C, para auditarlas
  requirements.txt                Dependencias de las figuras
```

## Cómo ejecutarlo

```bash
pip install -r requirements.txt
# copiar los seis CSV en datos_limitless/
jupyter notebook PokemonChampion.ipynb

pip install -r informe/requirements.txt
python informe/generar_graficos_seaborn.py
python informe/analisis_mc_seaborn.py
```

El informe se compila con XeLaTeX. Los sprites de Pokémon Database no se incluyen: sin ellos
el informe compila igual, con el hueco reservado.

## Licencia

Código bajo licencia MIT. Ver [LICENSE](LICENSE). Pokémon y sus nombres son marcas de
Nintendo, Creatures y Game Freak; este proyecto no tiene relación con ellas.
