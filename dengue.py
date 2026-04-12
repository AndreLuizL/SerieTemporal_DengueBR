import numpy as np
import matplotlib
matplotlib.use('TkAgg')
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
#Função auxiliar para criar a série temporal a partir dos dados_limpos
def criar_serie(dados):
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
    return serie[['data', 'casos']]

# print(serie.to_string(formatters={'data': lambda x: x.strftime('%m/%Y')}))


# ANÁLISE ESTATÍSTICA
serie = criar_serie(dados_limpos)

print("=== ANÁLISE ESTATÍSTICA ===")
print(f"Observações: {serie['casos'].count()}")
print(f"Média: {serie['casos'].mean():.2f}")
print(f"Mínimo: {serie['casos'].min():.2f}")
print(f"Máximo: {serie['casos'].max():.2f}")
print(f"Desvio Padrão: {serie['casos'].std():.2f}")
print()

#PRÉ-PROCESSAMENTO
#Imputando os dados faltantes de 2020
#Calculando a proporção de cada mês (jan-set) em relação ao total desses meses usando todos os anos, exceto 2020
anos_referencia = ['2016','2017','2018','2019','2021','2022','2023','2024','2025']

#Pegando só as linhas de janeiro a setembro
meses_faltantes = ['Janeiro','Fevereiro','Marco','Abril','Maio','Junho','Julho','Agosto','Setembro']

proporcoes = {}
for mes in meses_faltantes:
    proporcoes_mes = []
    for ano in anos_referencia:
        linha = dados_limpos[dados_limpos['mes_primeiro_sintoma'] == mes]
        valor_mes = linha[ano].values[0]
        total_ano = dados_limpos[dados_limpos['mes_primeiro_sintoma'].isin(meses_faltantes)][ano].sum()
        proporcoes_mes.append(valor_mes / total_ano)
    #Calculando a mediana entre as proporções de todos os anos para cada mês
    proporcoes[mes] = np.median(proporcoes_mes)

#Normalizando para garantir que a soma das proporções seja exatamente 1
total_proporcoes = sum(proporcoes.values())
proporcoes = {mes: prop / total_proporcoes for mes, prop in proporcoes.items()}

#Total de casos faltantes de 2020 a distribuir
total_2020 = 913939

#Aplicando as proporções para estimar os casos de cada mês
for mes in meses_faltantes:
    valor_estimado = round(total_2020 * proporcoes[mes])
    dados_limpos.loc[dados_limpos['mes_primeiro_sintoma'] == mes, '2020'] = valor_estimado

#Verificando a diferença entre o total real de 2020 e o total após a imputação
total_distribuido = dados_limpos.loc[dados_limpos['mes_primeiro_sintoma'].isin(meses_faltantes), '2020'].sum()
diferenca = int(total_distribuido) - total_2020

#Ajustando o mês com maior valor para compensar a diferença
if diferenca != 0:
    mes_maior = max(proporcoes, key=proporcoes.get)
    dados_limpos.loc[dados_limpos['mes_primeiro_sintoma'] == mes_maior, '2020'] -= diferenca

# print(dados_limpos['2020'])

#Recriando a série com dados imputados
serie = criar_serie(dados_limpos)

#Suavizando a série com média móvel (janela de 3 passos)
serie['casos_suavizados'] = serie['casos'].rolling(window=3, center=True).mean()

#Plotando a série antes e após a suavização
# plt.figure(figsize=(14,5))
# plt.plot(serie['data'], serie['casos'], label='Original', alpha=0.5)
# plt.plot(serie['data'], serie['casos_suavizados'], label='Média Móvel (3 meses)', color='red')
# plt.title('Casos de Dengue no Brasil (2016-2025)')
# plt.xlabel('Data')
# plt.ylabel('Casos')
# plt.legend()
# plt.tight_layout()
# plt.show()

#ANÁLISE EXPLORATÓRIA
from statsmodels.tsa.seasonal import seasonal_decompose

serie_indexada = serie.set_index('data')['casos']
decomposicao = seasonal_decompose(serie_indexada, model='additive', period=12)
decomposicao.plot()
plt.suptitle('Decomposição da Série - Casos de Dengue Brasil', y=1.02)
plt.tight_layout()
plt.show()

#Verificação visual de estacionariedade
media_movel = serie['casos'].rolling(window=12).mean()
desvio_movel = serie['casos'].rolling(window=12).std()

plt.figure(figsize=(14,5))
plt.plot(serie['data'], serie['casos'], label='Original', alpha=0.5)
plt.plot(serie['data'], media_movel, label='Média Móvel (12 meses)', color='red')
plt.plot(serie['data'], desvio_movel, label='Desvio Padrão Móvel (12 meses)', color='green')
plt.title('Verificação Visual de Estacionariedade')
plt.xlabel('Data')
plt.ylabel('Casos')
plt.legend()
plt.tight_layout()
plt.show()

#TESTE DE DICKEY-FULLER
from statsmodels.tsa.stattools import adfuller

resultado = adfuller(serie['casos'].dropna())

print("=== TESTE DE DICKEY-FULLER ===")
print(f"Estatística do teste: {resultado[0]:.4f}")
print(f"p-valor: {resultado[1]:.4f}")
print(f"Valores críticos:")
for chave, valor in resultado[4].items():
    print(f"   {chave}: {valor:.4f}")


#DIFERENCIAÇÃO
#Aplicando a diferenciação de ordem 1
serie['casos_diff1'] = serie['casos'].diff(periods=1)

#Teste ADF na série diferenciada
resultado_diff = adfuller(serie['casos_diff1'].dropna())

print("=== TESTE DE DICKEY-FULLER - SÉRIE DIFERENCIADA (ORDEM 1) ===")
print(f"Estatística do teste: {resultado_diff[0]:.4f}")
print(f"p-valor: {resultado_diff[1]:.4f}")
print(f"Valores críticos:")
for chave, valor in resultado_diff[4].items():
    print(f"   {chave}: {valor:.4f}")

#Plotando o gráfico da série diferenciada
plt.figure(figsize=(14,5))
plt.plot(serie['data'], serie['casos_diff1'], label='Diferenciação Ordem 1', color='purple')
plt.axhline(y=0, color='black', linestyle='--', alpha=0.5)
plt.title('Série Diferenciada (Ordem 1) - Casos de Dengue Brasil')
plt.xlabel('Data')
plt.ylabel('Diferença de Casos')
plt.legend()
plt.tight_layout()
plt.show()