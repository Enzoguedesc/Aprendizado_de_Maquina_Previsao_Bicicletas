# 🚲 Previsão de Demanda de Bicicletas Compartilhadas com Machine Learning

> Projeto individual — Aprendizado de Máquina | Ciência de Dados e Inteligência Artificial — Ibmec | Novembro de 2026

## Sobre o projeto

Este projeto desenvolve modelos de regressão para prever a quantidade de bicicletas compartilhadas locadas por hora, utilizando exclusivamente informações de calendário e condições meteorológicas da própria hora.

O objetivo central é investigar o impacto da engenharia de atributos (Feature Engineering) sobre o desempenho preditivo, com uma comparação controlada entre modelos, validação temporal e prevenção de vazamento de dados (Data Leakage).

**Principal resultado:** a engenharia de atributos reduziu em 73% o MAE da Regressão Ridge na validação. O ensemble final alcançou MAE de 6,99 locações/hora e R² de 0,950.

## Base de dados

A base sintética fornecida na disciplina contém 14.616 registros horários contínuos, sem valores ausentes ou duplicatas. O conjunto de teste reservado possui outras 2.928 horas, sem variável-alvo.

| Conjunto | Período | Registros |
|---|---|---:|
| Treino | 01/01/2024 a 30/04/2025 | 11.664 |
| Validação | 01/05/2025 a 31/08/2025 | 2.952 |
| Teste reservado | 01/09/2025 a 31/12/2025 | 2.928 |

| Variável | Descrição |
|---|---|
| `data_hora` | Data e hora da previsão |
| `temperatura_c` | Temperatura em °C |
| `umidade_pct` | Umidade relativa (%) |
| `vento_kmh` | Velocidade do vento (km/h) |
| `condicao_tempo` | Condição meteorológica |
| `demanda_bicicletas` | Variável-alvo: locações por hora |

## Metodologia

1. Verificação de integridade e divisão cronológica dos dados.
2. Análise exploratória exclusivamente no conjunto de treino.
3. Construção de um baseline com Regressão Ridge.
4. Engenharia de atributos orientada por hipóteses da EDA e inclusão incremental.
5. Comparação controlada antes e depois da engenharia de atributos.
6. Treinamento do HistGradientBoostingRegressor e busca em grade de hiperparâmetros.
7. Estudo de ablação e avaliação da estabilidade sazonal.
8. Seleção do ensemble, reajuste na base rotulada completa e geração das previsões finais.

### Validação temporal e prevenção de Data Leakage

- `TimeSeriesSplit` com cinco dobras exclusivamente dentro do treino, sem embaralhamento.
- Escolha de atributos, hiperparâmetros e modelo final baseada no treino.
- Pré-processamento com `Pipeline`, `StandardScaler` e `OneHotEncoder`, ajustados nos dados de treino de cada ajuste.
- Atributos derivados calculados linha a linha, sem utilizar a demanda ou informações de outras horas.
- Conjunto de validação destinado ao reporte de desempenho; teste reservado utilizado apenas para gerar previsões.
- Sem lags da demanda, pois a previsão deve funcionar com registros horários isolados.

## Análise exploratória

Na base sintética de treino, foram identificados padrões relevantes:

- Dias úteis apresentam picos de demanda às 8h e 18h; fins de semana apresentam um pico entre 12h e 15h.
- A temperatura apresenta relação não linear com a demanda, com redução em condições de frio ou calor extremos.
- Comparando a mesma hora, chuva e chuva forte estão associadas a reduções de aproximadamente 31% e 50% na demanda, respectivamente, em relação ao tempo limpo.
- Feriados nacionais fixos em dias úteis apresentam redução de demanda diária entre 12,5% e 25,6% nos casos observados com esse efeito.
- Os meses comparáveis apresentam crescimento de demanda entre 2024 e 2025.

## Engenharia de atributos

Foram mantidos 11 atributos derivados:

| Grupo | Atributos | Finalidade |
|---|---|---|
| Calendário | `dia_semana`, `fim_de_semana`, `feriado`, `dia_util` | Representar diferentes rotinas de utilização |
| Ciclicidade | `hora_sin`, `hora_cos` | Preservar a proximidade entre 23h e 0h |
| Perfil horário | `pico_util`, `periodo_dia`, `hora_tipo_dia` | Capturar picos e interações entre hora e tipo de dia |
| Conforto térmico | Desvio absoluto e quadrático em relação a 26 °C | Representar efeitos não lineares da temperatura |

Também foram avaliados e descartados atributos de chuva ordinal, interação temperatura × umidade, tendência contínua e ciclo anual, por não apresentarem ganhos consistentes na validação cruzada do treino.

## Modelos e resultados

- **Ridge Regression:** baseline linear com regularização L2 (`alpha=1.0`).
- **HistGradientBoostingRegressor (HGB):** modelo de árvores capaz de aprender interações e não linearidades. Configuração selecionada: taxa de aprendizado 0,03; 31 folhas; mínimo de 20 amostras por folha; regularização L2 de 1,0; 300 iterações, sem parada antecipada.
- **Ensemble:** média aritmética das previsões de Ridge e HGB com atributos derivados.

| Modelo | MAE CV-treino | MAE validação | RMSE validação | R² validação |
|---|---:|---:|---:|---:|
| Ridge — baseline | 29,84 | 27,60 | 33,36 | 0,277 |
| Ridge — com atributos | 7,51 | 7,49 | 9,53 | 0,941 |
| HGB — baseline | 14,92 | 14,59 | 18,90 | 0,768 |
| HGB — com atributos | 7,29 | **6,97** | **8,70** | **0,951** |
| **Ensemble Ridge + HGB (final)** | **7,06** | 6,99 | 8,79 | 0,950 |

MAE e RMSE são expressos em locações por hora; R² representa a proporção da variância explicada pelo modelo.

### Por que o ensemble foi escolhido?

Embora o HGB tenha obtido o menor MAE na validação, o ensemble apresentou menor erro médio e menor dispersão na validação cruzada temporal do treino (7,06 ± 0,21). Em uma avaliação sazonal adicional, realizada em setembro–dezembro de 2024, o ensemble também apresentou menor MAE (7,00), contra 7,36 do Ridge e 7,54 do HGB.

### Estudo de ablação

A remoção de grupos de atributos permitiu avaliar suas contribuições marginais. No Ridge, remover o grupo de pico e período aumentou o MAE de validação em 13,83; remover os atributos de conforto térmico aumentou o MAE em 2,31. No HGB, os efeitos individuais foram menores, pois as árvores conseguem reconstruir parte das interações diretamente.

## Predição e entrega

A função `prever_demanda` recebe as cinco entradas originais, valida colunas, tipos e categorias, aplica o pipeline completo e limita previsões negativas a zero.

O modelo final é reajustado com os 14.616 registros rotulados e gera `previsoes_teste.csv`, contendo 2.928 previsões na ordem original do teste, com as colunas `data_hora` e `previsao_demanda`.

## Estrutura do repositório

```text
.
├── AP2_Enzo_Guedes_Machine_Learning_Bicicletas.ipynb
├── Relatorio_AP2_Biciclietas.pdf
├── requirements.txt
├── README.md
├── dados/
│   ├── base_alunos.csv
│   └── teste_features_sem_alvo.csv
└── previsoes_teste.csv  # gerado na execução
```

## Como executar

1. Disponibilize os dois CSVs fornecidos na disciplina dentro da pasta `dados/`, ao lado do notebook.
2. Em um ambiente Python (o projeto original utilizou Python 3.13), instale as dependências:

```bash
python -m pip install -r requirements.txt
python -m pip install jupyter
```

3. Abra o notebook no Jupyter e execute todas as células:

```bash
jupyter notebook AP2_Enzo_Guedes_Machine_Learning_Bicicletas.ipynb
```

Alternativamente, utilize o Google Colab, mantendo a mesma estrutura da pasta `dados/`. O tempo de execução informado no projeto é de aproximadamente 2 a 3 minutos, dependendo do ambiente. Consulte `requirements.txt` para as versões utilizadas e as observações de compatibilidade.

## Tecnologias

Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn · Jupyter Notebook

## Limitações

- A base é sintética; os resultados não demonstram desempenho em uma operação real de bicicletas compartilhadas.
- O período de validação não representa perfeitamente a estação do teste reservado.
- Há poucos ciclos anuais e exemplos de feriados no treino.
- O modelo tende a subestimar demandas muito elevadas, especialmente nos horários de pico.
- O teste reservado não contém valores reais da demanda; portanto, não há métricas observadas de desempenho nesse conjunto.

## Conclusão

A engenharia de atributos orientada pela análise exploratória foi o principal fator de melhoria do modelo linear. A combinação de Ridge e HistGradientBoosting apresentou um equilíbrio entre desempenho e estabilidade temporal. O trabalho evidencia a importância da representação dos dados, da validação cronológica e da avaliação crítica de modelos preditivos.

## Autor

**Enzo Guedes Cardoso** — Ciência de Dados e Inteligência Artificial, Ibmec.

Projeto acadêmico desenvolvido na disciplina de Aprendizado de Máquina.
