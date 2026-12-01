# AP2 — Aprendizado de Máquina: previsão da demanda horária de bicicletas

## Arquivos
| Arquivo | Conteúdo |
|---|---|
| `AP2_Enzo_Guedes_Machine_Learning_Bicicletas.ipynb` | Notebook completo e executado (EDA, baseline, engenharia de atributos, comparações, ablação, função de predição, modelo final) |
| `relatorio_AP2.pdf` | Relatório (até 5 páginas) |
| `previsoes_teste.csv` | Previsões de 01/09 a 31/12/2025: colunas `data_hora`, `previsao_demanda`, na ordem de `teste_features_sem_alvo.csv` |
| `requirements.txt` | Dependências e instruções de execução |
| `dados/` | `base_alunos.csv` e `teste_features_sem_alvo.csv` (fornecidos pelo professor) |

## Como executar
```bash
python -m pip install -r requirements.txt
jupyter nbconvert --to notebook --execute AP2_Enzo_Guedes_Machine_Learning_Bicicletas.ipynb --output AP2_Enzo_Guedes_Machine_Learning_Bicicletas.ipynb
```
Ou abra o notebook no Jupyter/Colab e use **Executar tudo**. Os CSVs devem estar em `dados/`. Tempo: 2 a 3 minutos. O `previsoes_teste.csv` é regerado ao final da execução.
