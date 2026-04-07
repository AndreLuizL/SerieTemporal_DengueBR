import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.api as sm

#Exibir todas as linhas
pd.set_option('display.max_rows', None)

# Exibir todas as colunas
pd.set_option('display.max_columns', None)

#Carregando a tabela .csv
dados_originais = pd.read_csv('dados_dengue_brasil.csv')

#Retirando as colunas 2026 e Total e as linhas Ign/Branco e Total
dados_limpos = dados_originais[dados_originais.mes_primeiro_sintoma != 'Ign/Branco']
dados_limpos = dados_limpos[dados_limpos.mes_primeiro_sintoma != 'Total']
dados_limpos.drop(['2026','Total'], axis=1, inplace=True)

#Pré-Processamento

#Alterando os tipos das colunas 2023, 2024 e 2025 de str para int


