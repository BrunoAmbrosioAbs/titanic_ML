# 🚢 Titanic Survival Prediction (Machine Learning)

Este projeto utiliza **Machine Learning (Regressão Logística)** para prever a probabilidade de um passageiro do Titanic **sobreviver ou não**, com base em algumas características como:

- 🏷️ Classe do passageiro (Pclass)
- 👤 Sexo
- 🎂 Idade

O objetivo é aplicar conceitos de **tratamento de dados**, **treinamento de modelo**, **avaliação** e **previsão de probabilidade**.

---

## 📌 Funcionalidades do Projeto

✅ Leitura e tratamento do dataset Titanic  
✅ Remoção de colunas desnecessárias  
✅ Tratamento de valores nulos (idade preenchida com a mediana)  
✅ Conversão de variáveis categóricas em numéricas (sexo)  
✅ Treinamento do modelo com **Logistic Regression**  
✅ Avaliação do modelo com métricas completas  
✅ Previsão da chance (%) de sobrevivência com base nos dados inseridos  

---

## 📂 Estrutura do Projeto

📁 O projeto contém:

- `tested.csv` → Dataset utilizado  
- `main.py` (ou arquivo principal) → Código de tratamento, treino e avaliação do modelo  
- `README.md` → Documentação do projeto  

---

🛠️ Como Rodar o Projeto
📥 Clonar o Repositório
git clone https://github.com/SEU_USUARIO/SEU_REPOSITORIO.git
cd SEU_REPOSITORIO

⚡ Inicializando o Ambiente com UV

Este projeto utiliza o UV para gerenciamento de dependências.

✅ 1. Inicializar o projeto
uv init

✅ 2. Instalar dependências
uv sync

▶️ Rodando o Projeto
🖥️ Windows
uv run python main.py

🐧 Linux / 🍎 MacOS
uv run python3 main.py

🎯 Exemplo de Previsão (Chance de Sobrevivência)

Após rodar o modelo, o programa permite inserir valores como:

Classe: 1, 2 ou 3
Sexo: 0 = homem | 1 = mulher
Idade: ex: 22

E retorna:

📌 Chance de sobreviver (%)
📌 Chance de morrer (%)

📊 Avaliação do Modelo

O modelo imprime automaticamente:

📌 Acurácia
📌 Matriz de Confusão
📌 Relatório de Classificação
📌 Pesos das variáveis (coeficientes)

Essas métricas ajudam a entender o desempenho do modelo e a importância de cada variável.

🚀 Tecnologias Utilizadas
🐍 Python
📊 Pandas
📈 Matplotlib
🤖 Scikit-learn
⚡ UV (gerenciamento de dependências)

👨‍💻 Autor 

Bruno Ambrosio
📍 Estudante de Ciência de Dados e Inteligência Artificial — Ibmec-DF