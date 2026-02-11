import pandas as pd 
import matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

file = "C:\\Users\\bruno\\ibmec\\Estudos_fora\\titanic\\tested.csv"

# colocar numa variavel temporaria, pois tem dados brutos
df_temp = pd.read_csv(file)

# removendo colunas nao necessarias 

df_temp = df_temp.drop(columns=[
    "PassengerId",
    "Name",
    "SibSp",
    "Parch",
    "Ticket",
    "Fare",
    "Embarked"
])

# renomeando as colunas
df_temp = df_temp.rename(columns={
    'Survived': 'sobreviveu',
    'Pclass': 'classe',
    'Sex': 'sexo',
    'Age': 'idade',
    'Cabin': 'cabine'
})


# verificando valores nulos 

df_temp['cabine'].isna().sum() # 327 valores nulos -- excluir
df_temp['sobreviveu'].isna().sum() # 0
df_temp['classe'].isna().sum() # 0
df_temp['idade'].isna().sum() # 86 valores nulos -- analisar os outliers e preencher com a mediana das idades 
df_temp['sexo'].isna().sum() # 0

# excluindo a coluna cabine
df_temp = df_temp.drop(columns=['cabine'])


# transformando a coluna sexo em codigo binario
# 1 é mulher / 0 é homem 
df_temp['sexo'] = df_temp['sexo'].map({
    'male': 0,
    'female': 1
})

# analisando as correlações 

df_temp[['sobreviveu', 'classe']].corr() # fraca -0.10
df_temp[['sexo','classe']].corr() # fraca -0.11


# analisando onde esta mais concentrado a idade e preenchendo os valores nulos com a mediana
df_temp['idade'] = df_temp['idade'].fillna(df_temp['idade'].median()) # mediana é 27 anos 
plt.boxplot(df_temp['idade'])
plt.title('Distribuição da Idade')
plt.ylabel('Idade')
plt.show()
# contando os valores de homem e mulher 
df_temp['sexo'].value_counts()

# verificando os valores nulos 
df_temp.isna().sum() # 0 valores nulos 

# verificando os tipos de variaveis
df_temp.dtypes # todas estão como esperado 

# comecando o ml 
# 1. Separar variáveis (X) e alvo (y)
X = df_temp.drop(columns=['sobreviveu'])
y = df_temp['sobreviveu']


# 2. Dividir em treino e teste
X_treino, X_teste, y_treino, y_teste = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Criar e treinar o modelo
modelo = LogisticRegression(max_iter=1000)
modelo.fit(X_treino, y_treino)

# 4. Fazer previsões
y_pred = modelo.predict(X_teste)

# 5. Avaliação do modelo

print("Acurácia:", accuracy_score(y_teste, y_pred))
print("\nMatriz de Confusão:")
print(confusion_matrix(y_teste, y_pred))
print("\nRelatório de Classificação:")
print(classification_report(y_teste, y_pred))

# 6. Interpretabilidade (pesos do modelo)

coeficientes = pd.DataFrame({
    'Variavel': X.columns,
    'Peso': modelo.coef_[0]
})

print("\nPesos das variáveis:")
print(coeficientes)