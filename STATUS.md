# STATUS — Dami 1.0 (y datos compartidos con Mifu y Tiki 1.0)

Solo números medidos; lo que falta va como `[PENDIENTE]`.

## Estado

- Datos descargados, limpios, deduplicados y con validación apartada. ✅
- `tokenizer-4k` y `tokenizer-16k` entrenados. ✅
- Tokens de 4k y de 16k listos; épocas verificadas para los tres modelos (todas ≤ 1.13). ✅
- Prueba corta de la tubería con Dami (entrenamiento, checkpoint, reanudación, exportación int4,
  evaluación int4 y `generate.py` en GPU y CPU). ✅
- Entrenamiento de Dami: [PENDIENTE]

## Hardware y software

- GPU: NVIDIA GeForce RTX 3060 de escritorio, 12 GB, 28 SM. bf16.
- Python 3.11: torch 2.11.0+cu128, tokenizers 0.22.2, pyarrow 27.0.0, numpy 2.4.6, datasets 5.2.0,
  huggingface_hub 1.33.0.
- En PyTorch para Windows no hay kernel flash de atención, y `enable_gqa=True` cae al backend "math".
  Se repiten K/V por cabeza para usar los kernels memory-efficient o cuDNN.
- Los datos se leen con memmap desde un disco duro. El cargador lee superbloques de 128 secuencias
  contiguas en grupos barajados de 64 (cada secuencia se ve una vez por época): ~17M tokens/s,
  contra 38,952 tokens/s leyendo cada secuencia por separado.
- En Windows, la memoria de GPU de CUDA cuenta contra la memoria comprometida del sistema; con poca RAM
  libre, un proceso puede quedarse sin memoria de GPU aunque `nvidia-smi` muestre espacio.

## Datos limpios

| Fuente | Documentos | Caracteres | Bytes UTF-8 | Casi-dup. de validación quitados |
|---|---|---|---|---|
| Web | 4,384,773 | 13,543,761,343 | 13,821,583,516 | 4,871 |
| Wikipedia | 1,790,435 | 5,319,693,218 | 5,426,342,518 | 49,623 |
| Cuentos | 7,228,215 | 5,366,446,856 | 5,574,586,610 | 5 |
| Libros | 3,106 | 1,512,730,042 | 1,548,879,676 | 0 |

- Duplicados exactos quitados entre fuentes: 317,299 (prioridad wiki > libros > cuentos > web).
- Los artículos de Wikipedia quitados son casi seguro artículos plantilla ("X es un municipio de...")
  que comparten ≥50% de sus 8-gramas muestreados con algún artículo de validación.
- Validación (mismos documentos para los tres modelos): 2,000 web, 1,000 wiki, 1,000 cuentos, 50 libros.

| Fuente | Dataset | Licencia | Notas |
|---|---|---|---|
| Web | `epfml/FineWeb2-HQ` spa_Latn | ODC-BY | `quality_score >= 0.4166` (tercio superior, umbral de 1,891,709 puntajes de 24 archivos); 171 de 504 archivos |
| Wikipedia | `wikimedia/wikipedia` 20231101.es | CC BY-SA 3.0 / GFDL | título antepuesto; secciones finales (Referencias, Enlaces externos...) recortadas |
| Cuentos | `igorshilov/tinystories_spanish` (text_es) | CDLA-Sharing-1.0 | |
| Cuentos | `hetline/tiny-coop-es` | CC BY 4.0 | ~100k fábulas |
| Cuentos | `robrenaud/multilingual_tinystories` | Apache-2.0 | 54 archivos en español, ~5.3M cuentos; calidad revisada en una muestra |
| Libros | `manu/project_gutenberg` (es) | dominio público | 1,155 de 1,202 libros, 447M caracteres |
| Libros | `PleIAs/Spanish-PD-Books` | dominio público | OCR; pasa ~47–53% de los libros el filtro de calidad |

## Tokenizers (`tokenizer/`, medidos sobre validación)

| | Vocab | `.json.gz` | JSON compacto | JSON con sangría | Caracteres/token (web · wiki · cuentos · libros) |
|---|---|---|---|---|---|
| tokenizer-4k | 4,096 | **37,365 B** | 109,327 B | 265,210 B | 3.261 · 3.036 · 3.611 · 2.789 |
| tokenizer-16k | 16,384 | **169,720 B** | 505,011 B | 1,152,414 B | 4.249 · 3.895 · 3.905 · 3.352 |

## Tokens reales y épocas

**4k (Dami):** cuentos 1,497,735,308 · wiki 1,773,174,416 · web 700,805,753 (la web de 4k se tokenizó
hasta 700M porque Dami usa ~476M).

| Dami (2,800M) | Usa | Disponible | Épocas |
|---|---|---|---|
| Web | 476M | 701M | 0.68 |
| Wikipedia | 868M | 1,773M | 0.49 |
| Cuentos | 1,456M | 1,498M | 0.97 |

**16k (Mifu y Tiki):** cuentos 1,382,273,610 · wiki 1,383,846,016 · libros 463,125,633 · web 3,193,648,857.

| Fuente | Mifu (4,800M): usa / disponible → épocas | Tiki (5,800M): usa / disponible → épocas |
|---|---|---|
| Web | 2,208M / 3,194M → 0.69 | 2,958M / 3,194M → 0.93 |
| Wikipedia | 1,296M / 1,384M → 0.94 | 1,566M / 1,384M → 1.13 |
| Cuentos | 1,056M / 1,382M → 0.76 | 928M / 1,382M → 0.67 |
| Libros | 240M / 463M → 0.52 | 348M / 463M → 0.75 |

## Prueba de la tubería (Dami, 200 pasos, micro-batch 32 × 4 = 65,536 tokens por paso)

- Parámetros contados instanciando el modelo: Dami 7,246,592 · Mifu 29,368,832 · Tiki 118,149,248.
- Paso 100: val mezclada 5.2613 nats/token (2.2930 bits por byte). Reanudación del paso 100 al 200 con
  LR y épocas correctos: val mezclada 4.3005 nats/token (1.8743 bpb).
- Exportación int4 por grupos de 128: `.pt` 3,790,789 B + tokenizer 37,365 B = **3,828,154 B ≤ 4,000,000**.
- Degradación int4 en el paso 200 (262,144 tokens por fuente): +0.0169 nats/token.
- Velocidad: GPU sola 132,801 tokens/s; entrenamiento con datos reales ~132,000 tokens/s (~5.9 h para
  2,800M tokens).
- Micro-batch (GPU sola, 65,536 tokens por paso): 32 × 4 → 132,986 tokens/s y 2.83 GB; 64 × 2 → 137,976
  tokens/s y 5.52 GB; 128 × 1 no cabe. Se usa 32 × 4: el 64 gana solo 3.8% y deja poco margen de memoria
  comprometida del sistema.
- `torch.compile`: falla en Windows (`TritonMissing`); se entrena sin compilar.

## Comando de entrenamiento

```powershell
python src\train.py --config configs\dami.json
```
