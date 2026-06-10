# data/

Esta pasta é gerada automaticamente pelo script de coleta.

## Arquivo gerado

**`landmarks_dataset.csv`** — criado por `python/collect_data.py`

### Estrutura

| Colunas | Descrição |
|---------|-----------|
| `f0` … `f1889` | 30 frames × 63 features (21 landmarks × x,y,z) normalizadas pelo pulso |
| `label` | Nome do sinal: `Ola`, `Sim` ou `Nao` |

Cada linha representa uma amostra completa de 30 frames (~1 segundo).
