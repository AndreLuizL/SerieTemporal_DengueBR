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

#Substituindo '-' por NaN e convertendo para o tipo numérico
dados_limpos = dados_limpos.replace('-', np.nan)
colunas_anos = ['2016','2017','2018','2019','2020','2021','2022','2023','2024','2025']
dados_limpos[colunas_anos] = dados_limpos[colunas_anos].apply(pd.to_numeric, errors='coerce')

#Transformando para formato de série temporal
serie = dados_limpos.melt(id_vars='mes_primeiro_sintoma',
                          value_vars=colunas_anos,
                          var_name='ano',
                          value_name='casos')

#Ordenando em ordem cronológica
ordem_meses = ['Janeiro', 'Fevereiro', 'Marco', 'Abril', 'Maio', 'Junho',
               'Julho', 'Agosto', 'Setembro', 'Outubro', 'Novembro', 'Dezembro']
serie['mes_primeiro_sintoma'] = pd.Categorical(serie['mes_primeiro_sintoma'],
                                                categories=ordem_meses,
                                                ordered=True)
serie = serie.sort_values(['ano', 'mes_primeiro_sintoma']).reset_index(drop=True)

#Criando coluna de data unificada (Mês + Ano)
meses_numeros = {'Janeiro':'01', 'Fevereiro':'02', 'Marco':'03', 'Abril':'04',
                 'Maio':'05', 'Junho':'06', 'Julho':'07', 'Agosto':'08',
                 'Setembro':'09', 'Outubro':'10', 'Novembro':'11', 'Dezembro':'12'}
serie['data'] = serie['mes_primeiro_sintoma'].astype(str).map(meses_numeros) + '/' + serie['ano'].astype(str)
serie['data'] = pd.to_datetime(serie['data'], format='%m/%Y')
serie = serie[['data', 'casos']]

# print(serie.to_string(formatters={'data': lambda x: x.strftime('%m/%Y')}))


# ANÁLISE ESTATÍSTICA
print(f"Observações: {serie['casos'].count()}")
print(f"Média: {serie['casos'].mean():.2f}")
print(f"Mínimo: {serie['casos'].min():.2f}")
print(f"Máximo: {serie['casos'].max():.2f}")
print(f"Desvio Padrão: {serie['casos'].std():.2f}")



