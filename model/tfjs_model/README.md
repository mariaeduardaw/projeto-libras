# model/tfjs_model/

Esta pasta é gerada por `python/export_to_tfjs.py`.

## Arquivos esperados após exportação

| Arquivo | Descrição |
|---------|-----------|
| `model.json` | Arquitetura + referências aos pesos |
| `group1-shard1of1.bin` | Pesos do modelo |
| `labels.json` | `{ "0": "Nao", "1": "Ola", "2": "Sim" }` |
| `norm_params.json` | Parâmetros de normalização (mean/std) |

## Como gerar

```bash
cd python/
python export_to_tfjs.py
```

O `index.html` carrega estes arquivos automaticamente ao iniciar.
