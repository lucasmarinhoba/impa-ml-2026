# Regressão Linear Simples

## 1. Formulação do Modelo

O modelo de regressão linear simples assume uma relação linear entre a variável resposta $Y$ e a variável explicativa $X$:

$$
Y = \beta_0 + \beta_1 X + \varepsilon
$$

onde queremos estimar os parâmetros populacionais $\beta_0$ (intercepto) e $\beta_1$ (inclinação).

A **previsão** do modelo é dada por:

$$
\hat{y} = \hat{\beta}_0 + \hat{\beta}_1 x
$$

onde $\hat{\beta}_0$ e $\hat{\beta}_1$ são as estimativas dos parâmetros. Pelo método dos **Mínimos Quadrados Ordinários (MQO)**, buscamos os valores que minimizam a soma dos quadrados dos resíduos:

$$
\hat{\beta}_0, \hat{\beta}_1 = \arg\min_{\tilde{\beta}_0, \tilde{\beta}_1} \sum_{i=1}^{n} (y_i - \tilde{\beta}_0 - \tilde{\beta}_1 x_i)^2
$$

---

## 2. Provando que o Problema é Convexo

Definindo a função objetivo (soma dos quadrados dos resíduos):

$$
f(\tilde{\beta}_0, \tilde{\beta}_1) = \sum_{i=1}^{n} (y_i - \tilde{\beta}_0 - \tilde{\beta}_1 x_i)^2
$$

### Derivadas de primeira ordem (Gradiente)

$$
\frac{\partial f}{\partial \tilde{\beta}_0} = -2 \sum_{i=1}^{n} (y_i - \tilde{\beta}_0 - \tilde{\beta}_1 x_i)
$$

$$
\frac{\partial f}{\partial \tilde{\beta}_1} = -2 \sum_{i=1}^{n} x_i (y_i - \tilde{\beta}_0 - \tilde{\beta}_1 x_i)
$$

### Derivadas de segunda ordem (Matriz Hessiana)

$$
\frac{\partial^2 f}{\partial \tilde{\beta}_0^2} = 2n
$$

$$
\frac{\partial^2 f}{\partial \tilde{\beta}_0 \partial \tilde{\beta}_1} = \frac{\partial^2 f}{\partial \tilde{\beta}_1 \partial \tilde{\beta}_0} = 2 \sum_{i=1}^{n} x_i
$$

$$
\frac{\partial^2 f}{\partial \tilde{\beta}_1^2} = 2 \sum_{i=1}^{n} x_i^2
$$

Montando a matriz Hessiana $H$:

$$
H = \begin{bmatrix} 2n & 2\sum x_i \\ 2\sum x_i & 2\sum x_i^2 \end{bmatrix}
$$

Calculando o determinante de $H$:

$$
\det(H) = 4n \sum_{i=1}^{n} x_i^2 - 4 \left(\sum_{i=1}^{n} x_i\right)^2 = 4n \sum_{i=1}^{n} (x_i - \bar{x})^2 \ge 0
$$

Como o primeiro menor principal é $2n > 0$ e $\det(H) \ge 0$, a matriz $H$ é semidefinida positiva. **Se os valores de $x_i$ não forem todos iguais**, então $\det(H) > 0$, o que garante que $f$ é **estritamente convexa** e possui um **único mínimo global**.

---

## 3. Encontrando os Estimadores ($\nabla f = 0$)

Igualando o vetor gradiente a zero:

$$
\nabla f = \begin{bmatrix} -2 \sum (y_i - \tilde{\beta}_0 - \tilde{\beta}_1 x_i) \\ -2 \sum x_i (y_i - \tilde{\beta}_0 - \tilde{\beta}_1 x_i) \end{bmatrix} = \begin{bmatrix} 0 \\ 0 \end{bmatrix}
$$

### Para $\tilde{\beta}_0$:

$$
\sum y_i - \sum \tilde{\beta}_0 - \tilde{\beta}_1 \sum x_i = 0
$$

$$
n \tilde{\beta}_0 = \sum y_i - \tilde{\beta}_1 \sum x_i
$$

Dividindo ambos os lados por $n$ (lembrando que $\bar{x} = \frac{1}{n}\sum x_i$ e $\bar{y} = \frac{1}{n}\sum y_i$):

$$
\hat{\beta}_0 = \bar{y} - \hat{\beta}_1 \bar{x}
$$

### Para $\tilde{\beta}_1$:

$$
\sum x_i (y_i - \tilde{\beta}_0 - \tilde{\beta}_1 x_i) = 0
$$

Substituindo $\tilde{\beta}_0 = \bar{y} - \tilde{\beta}_1 \bar{x}$:

$$
\sum x_i (y_i - \bar{y} + \tilde{\beta}_1 \bar{x} - \tilde{\beta}_1 x_i) = 0
$$

$$
\sum x_i (y_i - \bar{y}) - \tilde{\beta}_1 \sum x_i (x_i - \bar{x}) = 0
$$

$$
\tilde{\beta}_1 = \frac{\sum x_i (y_i - \bar{y})}{\sum x_i (x_i - \bar{x})}
$$

> **Por que não paramos nessa fórmula?**
> Embora a expressão $\frac{\sum x _ i (y _ i - \bar{y})}{\sum x _ i (x _ i - \bar{x})}$ já esteja matematicamente correta, manipulá-la mais um pouco traz três grandes vantagens:
> 1. **Interpretação estatística direta:** Ao centralizar também o $x_i$, obtemos $\frac{\sum (x _ i - \bar{x})(y _ i - \bar{y})}{\sum (x _ i - \bar{x})^2}$, que é exatamente a razão entre a **covariância amostral** de $X$ e $Y$ e a **variância amostral** de $X$.
> 2. **Simetria e estabilidade:** Fica evidente que o denominador é uma soma de quadrados (sempre $\ge 0$) e a fórmula fica invariante a deslocamentos constantes nos dados.
> 3. **Facilidade nas demonstrações:** Essa forma centralizada simplifica muito as provas de não-viesamento e o cálculo da variância (erro padrão) dos estimadores que faremos a seguir.

### Manipulação algébrica para a forma centralizada

Sabemos que a soma dos desvios em relação à média é sempre zero:

$$
\sum_{i=1}^{n} \bar{x}(y_i - \bar{y}) = \bar{x} \sum_{i=1}^{n} (y_i - \bar{y}) = 0
$$

**No numerador:**

$$
\sum x_i (y_i - \bar{y}) = \sum x_i (y_i - \bar{y}) - \bar{x} \sum (y_i - \bar{y}) = \sum (x_i - \bar{x})(y_i - \bar{y})
$$

**No denominador** (pelo mesmo raciocínio, subtraindo $\bar{x} \sum (x_i - \bar{x}) = 0$):

$$
\sum x_i (x_i - \bar{x}) = \sum (x_i - \bar{x})^2
$$

**Portanto:**

$$
\hat{\beta}_1 = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sum (x_i - \bar{x})^2}
$$

### Forma alternativa útil ($*$)

Expandindo o numerador:

$$
\sum (x_i - \bar{x})(y_i - \bar{y}) = \sum (x_i - \bar{x}) y_i - \bar{y} \underbrace{\sum (x_i - \bar{x})}_{0} = \sum (x_i - \bar{x}) y_i
$$

Logo, temos uma forma equivalente muito útil para calcular a variância (pois isola cada $y_i$ como uma combinação linear):

$$
\hat{\beta}_1 = \frac{\sum y_i (x_i - \bar{x})}{\sum (x_i - \bar{x})^2} \qquad (*)
$$

Em resumo, todas estas formas são equivalentes:

$$
\hat{\beta}_1 = \frac{\sum x_i (y_i - \bar{y})}{\sum x_i (x_i - \bar{x})} = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sum (x_i - \bar{x})^2} = \frac{\sum y_i (x_i - \bar{x})}{\sum (x_i - \bar{x})^2}
$$

---

## 4. Propriedades Estatísticas de $y_i$ e $\bar{y}$

Os estimadores $\hat{\beta}_0$ e $\hat{\beta}_1$ dependem das amostras, portanto são **variáveis aleatórias** (pois dependem de $y_i$, e mais especificamente do erro aleatório $\varepsilon_i$).

Assumindo os pressupostos clássicos do modelo linear:
- $E[\varepsilon_i] = 0$
- $V[\varepsilon_i] = \sigma^2$ (homocedasticidade)
- Os erros $\varepsilon_i$ são não correlacionados (ou independentes) entre si.
- Os valores $x_i$ são tratados como constantes fixas (não aleatórias).

Calculamos então a esperança e a variância de $y_i$ e de $\bar{y}$:

### Esperanças

$$
E[y_i] = E[\beta_0 + \beta_1 x_i + \varepsilon_i] = \beta_0 + \beta_1 x_i
$$

$$
E[\bar{y}] = E\left[\frac{1}{n} \sum_{i=1}^{n} y_i\right] = \frac{1}{n} \sum_{i=1}^{n} (\beta_0 + \beta_1 x_i) = \frac{1}{n} \left(n\beta_0 + \beta_1 \sum_{i=1}^{n} x_i\right) = \beta_0 + \beta_1 \bar{x}
$$

### Variâncias

$$
V[y_i] = V[\beta_0 + \beta_1 x_i + \varepsilon_i] = V[\varepsilon_i] = \sigma^2
$$

$$
V[\bar{y}] = V\left[\frac{1}{n} \sum_{i=1}^{n} y_i\right] = \frac{1}{n^2} V\left[\sum_{i=1}^{n} y_i\right] = \frac{1}{n^2} \sum_{i=1}^{n} V[y_i] = \frac{1}{n^2} (n \sigma^2) = \frac{\sigma^2}{n}
$$

> **Por que fazemos esses cálculos?**
> Porque $\hat{\beta}_0$ e $\hat{\beta}_1$ são funções lineares de $y_i$ e $\bar{y}$. Conhecer $E[y_i]$, $E[\bar{y}]$, $V[y_i]$ e $V[\bar{y}]$ nos fornece os "blocos de construção" exatos para:
> 1. Verificar se os estimadores acertam o parâmetro real em média (**não-viesamento**).
> 2. Medir o quanto eles variam de amostra para amostra (**erro padrão / variância**), o que é essencial para construir intervalos de confiança e testes de hipótese.

---

## 5. Demonstrando que $\hat{\beta}_1$ e $\hat{\beta}_0$ são Não-Enviesados

Um estimador é não-enviesado se sua esperança matemática for igual ao parâmetro populacional verdadeiro.

### Para $\hat{\beta}_1$:

$$
E[\hat{\beta}_1] = E\left[\frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sum (x_i - \bar{x})^2}\right] = \frac{\sum (x_i - \bar{x}) E[y_i - \bar{y}]}{\sum (x_i - \bar{x})^2}
$$

Calculando $E[y_i - \bar{y}]$:

$$
E[y_i - \bar{y}] = E[y_i] - E[\bar{y}] = (\beta_0 + \beta_1 x_i) - (\beta_0 + \beta_1 \bar{x}) = \beta_1 (x_i - \bar{x})
$$

Substituindo na equação anterior:

$$
E[\hat{\beta}_1] = \frac{\sum (x_i - \bar{x}) \cdot \beta_1 (x_i - \bar{x})}{\sum (x_i - \bar{x})^2} = \beta_1 \frac{\sum (x_i - \bar{x})^2}{\sum (x_i - \bar{x})^2} = \beta_1
$$

### Para $\hat{\beta}_0$:

$$
E[\hat{\beta}_0] = E[\bar{y} - \hat{\beta}_1 \bar{x}] = E[\bar{y}] - \bar{x} E[\hat{\beta}_1] = (\beta_0 + \beta_1 \bar{x}) - \beta_1 \bar{x} = \beta_0
$$

Logo, ambos os estimadores são **não-enviesados**.

---

## 6. Variância e Erro Padrão ($SE$) dos Estimadores

### Variância de $\hat{\beta}_1$: $SE^2(\hat{\beta}_1)$

Usando a forma alternativa $(*)$, podemos escrever $\hat{\beta}_1$ como uma soma ponderada de $y_i$:

$$
\hat{\beta}_1 = \sum_{i=1}^{n} w_i y_i, \quad \text{onde } w_i = \frac{x_i - \bar{x}}{\sum_{j=1}^{n} (x_j - \bar{x})^2}
$$

Como os $w_i$ são constantes e os $y_i$ são independentes (ou não correlacionados), aplicamos a propriedade da variância $V\left[\sum w _ i y _ i\right] = \sum w _ i^2 V[y _ i]$:

$$
SE^2(\hat{\beta}_1) = V[\hat{\beta}_1] = \sum_{i=1}^{n} \left( \frac{x_i - \bar{x}}{\sum_{j=1}^{n} (x_j - \bar{x})^2} \right)^2 V[y_i]
$$

Como $V[y_i] = \sigma^2$ é constante para todo $i$, ele pode sair do somatório:

$$
SE^2(\hat{\beta}_1) = \sigma^2 \cdot \frac{\sum_{i=1}^{n} (x_i - \bar{x})^2}{\left(\sum_{j=1}^{n} (x_j - \bar{x})^2\right)^2}
$$

Simplificando o numerador com o quadrado do denominador:

$$
SE^2(\hat{\beta}_1) = \frac{\sigma^2}{\sum_{i=1}^{n} (x_i - \bar{x})^2}
$$

---

### Variância de $\hat{\beta}_0$: $SE^2(\hat{\beta}_0)$ (Passo a passo detalhado)

Queremos calcular:

$$
SE^2(\hat{\beta}_0) = V[\hat{\beta}_0] = V[\bar{y} - \hat{\beta}_1 \bar{x}]
$$

Pela propriedade da variância de uma combinação linear $V[A - cB] = V[A] + c^2 V[B] - 2c\,\text{Cov}(A, B)$:

$$
V[\hat{\beta}_0] = V[\bar{y}] + \bar{x}^2 V[\hat{\beta}_1] - 2\bar{x}\,\text{Cov}(\bar{y}, \hat{\beta}_1)
$$

**Passo 1: Mostrar que $\text{Cov}(\bar{y}, \hat{\beta}_1) = 0$**

Escrevendo $\bar{y} = \sum _ {i=1}^{n} \frac{1}{n} y _ i$ e $\hat{\beta} _ 1 = \sum _ {j=1}^{n} w _ j y _ j$:

$$
\text{Cov}(\bar{y}, \hat{\beta}_1) = \text{Cov}\left(\sum_{i=1}^{n} \frac{1}{n} y_i, \sum_{j=1}^{n} w_j y_j\right) = \sum_{i=1}^{n} \sum_{j=1}^{n} \frac{1}{n} w_j \text{Cov}(y_i, y_j)
$$

Como os $y_i$ são não correlacionados, $\text{Cov}(y _ i, y _ j) = 0$ para $i \neq j$, e $\text{Cov}(y _ i, y _ i) = V[y _ i] = \sigma^2$ para $i = j$. Assim, sobra apenas o somatório diagonal:

$$
\text{Cov}(\bar{y}, \hat{\beta}_1) = \frac{\sigma^2}{n} \sum_{i=1}^{n} w_i = \frac{\sigma^2}{n} \cdot \frac{\sum_{i=1}^{n} (x_i - \bar{x})}{\sum_{j=1}^{n} (x_j - \bar{x})^2} = 0
$$

pois $\sum _ {i=1}^{n} (x _ i - \bar{x}) = 0$.

**Passo 2: Substituir $V[\bar{y}]$ e $V[\hat{\beta}_1]$**

Como a covariância é zero, a expressão se reduz a:

$$
SE^2(\hat{\beta}_0) = V[\bar{y}] + \bar{x}^2 V[\hat{\beta}_1]
$$

Substituindo os resultados já encontrados:

$$
SE^2(\hat{\beta}_0) = \frac{\sigma^2}{n} + \frac{\sigma^2 \bar{x}^2}{\sum_{i=1}^{n} (x_i - \bar{x})^2}
$$

---

## Intervalo de Confiança

Até este ponto, já conhecemos a **esperança** (média) e a **variância** dos estimadores $\hat{\beta}_0$ e $\hat{\beta}_1$. Porém, para quantificar a incerteza das nossas estimativas e construir intervalos de confiança, precisamos conhecer a **distribuição de probabilidade** desses estimadores.

---

### 1. A Hipótese de Normalidade dos Erros

Para determinar a distribuição exata de $\hat{\beta}_0$ e $\hat{\beta}_1$, adicionamos uma hipótese fundamental ao modelo $y _ i = \beta _ 0 + \beta _ 1 x _ i + \varepsilon _ i$:

$$
\varepsilon_i \stackrel{\text{iid}}{\sim} N(0, \sigma^2)
$$

O significado de cada termo dessa notação é:
* **$\text{iid}$ (independentes e identicamente distribuídos):** os erros de observações diferentes não influenciam uns aos outros e todos seguem exatamente a mesma distribuição.
* **$N(0, \sigma^2)$:** cada erro $\varepsilon_i$ segue uma distribuição Normal com média $0$ e variância constante $\sigma^2$ (homocedasticidade).

#### Consequência para a distribuição de $\hat{\beta}_0$ e $\hat{\beta}_1$

Como $x_i$, $\beta_0$ e $\beta_1$ são tratados como constantes (não aleatórios) e $\varepsilon_i \sim N(0, \sigma^2)$, cada resposta $y_i$ também segue uma distribuição Normal:

$$
y_i = \beta_0 + \beta_1 x_i + \varepsilon_i \sim N(\beta_0 + \beta_1 x_i,\; \sigma^2)
$$

Lembrando que $\hat{\beta}_1$ pode ser escrito como uma **combinação linear** das observações $y_i$:

$$
\hat{\beta}_1 = \sum_{i=1}^{n} \left( \frac{x_i - \bar{x}}{\sum_{j=1}^{n} (x_j - \bar{x})^2} \right) y_i
$$

e que $\hat{\beta} _ 0 = \bar{y} - \hat{\beta} _ 1 \bar{x}$ também é uma combinação linear dos $y_i$, aplicamos uma propriedade clássica da distribuição Normal:

> **Propriedade:** qualquer combinação linear de variáveis aleatórias Normais independentes também segue uma distribuição Normal.

Como já provamos que os estimadores são não enviesados ($\mathbb{E}[\hat{\beta} _ 0] = \beta _ 0$ e $\mathbb{E}[\hat{\beta} _ 1] = \beta _ 1$), concluímos que:

$$
\hat{\beta}_0 \sim N\big(\beta_0,\; \mathbb{V}[\hat{\beta}_0]\big) \qquad \text{e} \qquad \hat{\beta}_1 \sim N\big(\beta_1,\; \mathbb{V}[\hat{\beta}_1]\big)
$$

---

### 2. Construção do Intervalo de Confiança com $\sigma^2$ Conhecido (Caso Ideal)

Partindo de $\hat{\beta} _ 1 \sim N\big(\beta _ 1,\; \text{SE}^2(\hat{\beta} _ 1)\big)$, onde $\text{SE}(\hat{\beta} _ 1) = \sqrt{\mathbb{V}[\hat{\beta} _ 1]}$, podemos **padronizar** $\hat{\beta}_1$ subtraindo sua média e dividindo pelo seu desvio padrão (erro padrão):

$$
Z = \frac{\hat{\beta}_1 - \beta_1}{\text{SE}(\hat{\beta}_1)} \sim N(0, 1)
$$

Para uma distribuição Normal padrão $Z \sim N(0, 1)$, sabe-se que cerca de $95\%$ da área sob a curva está entre $-1.96$ e $+1.96$ — valor frequentemente aproximado por $2$:

$$
\mathbb{P}\big[|Z| \le 2\big] \approx 0.95
$$

#### Isolando $\beta_1$ passo a passo

1. Abrindo o módulo $|Z| \le 2$:

   $$
   \mathbb{P}\left[-2 \le \frac{\hat{\beta}_1 - \beta_1}{\text{SE}(\hat{\beta}_1)} \le 2\right] \approx 0.95
   $$

2. Multiplicando todos os lados por $\text{SE}(\hat{\beta}_1) > 0$:

   $$
   \mathbb{P}\Big[-2 \cdot \text{SE}(\hat{\beta}_1) \le \hat{\beta}_1 - \beta_1 \le 2 \cdot \text{SE}(\hat{\beta}_1)\Big] \approx 0.95
   $$

3. Subtraindo $\hat{\beta}_1$ de todos os termos:

   $$
   \mathbb{P}\Big[-\hat{\beta}_1 - 2 \cdot \text{SE}(\hat{\beta}_1) \le -\beta_1 \le -\hat{\beta}_1 + 2 \cdot \text{SE}(\hat{\beta}_1)\Big] \approx 0.95
   $$

4. Multiplicando tudo por $-1$ (o que inverte os sinais das desigualdades) e reordenando da menor para a maior extremidade:

   $$
   \mathbb{P}\Big[\hat{\beta}_1 - 2 \cdot \text{SE}(\hat{\beta}_1) \le \beta_1 \le \hat{\beta}_1 + 2 \cdot \text{SE}(\hat{\beta}_1)\Big] \approx 0.95
   $$

#### Interpretação correta (Frequencista)

O intervalo de confiança de $95\%$ é dado por:

$$
\Big[\hat{\beta}_1 - 2 \cdot \text{SE}(\hat{\beta}_1),\; \hat{\beta}_1 + 2 \cdot \text{SE}(\hat{\beta}_1)\Big]
$$

* **O que isso significa:** sob **repetidas amostragens** (se coletássemos vários conjuntos de dados diferentes e construíssemos esse intervalo para cada um deles), em aproximadamente $95\%$ das vezes o intervalo gerado conteria o verdadeiro valor de $\beta_1$.
* **Ponto de atenção:** $\beta_1$ é uma **constante fixa**, porém desconhecida — ele não é uma variável aleatória. O que é aleatório (e varia de amostra para amostra) são os extremos do intervalo, pois dependem da estimativa $\hat{\beta}_1$.

#### O Problema Prático

A fórmula do erro padrão de $\hat{\beta}_1$ é:

$$
\text{SE}(\hat{\beta}_1) = \sqrt{\frac{\sigma^2}{\sum_{i=1}^{n} (x_i - \bar{x})^2}}
$$

Na prática, **não conhecemos a variância populacional dos erros $\sigma^2$**. Sem $\sigma^2$, não conseguimos calcular $\text{SE}(\hat{\beta}_1)$ diretamente.

---

### 3. Estimando $\sigma^2$ e a Distribuição Qui-Quadrado ($\chi^2$)

#### Solução: estimador $\hat{\sigma}^2$

Como não conhecemos $\sigma^2$, estimamos a variância dos erros a partir dos **resíduos** $e _ i = y _ i - \hat{y} _ i$ (a diferença entre o valor observado e o valor previsto pela reta ajustada $\hat{y} _ i = \hat{\beta} _ 0 + \hat{\beta} _ 1 x _ i$):

$$
\hat{\sigma}^2 = \frac{1}{n - 2} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 = \frac{\text{RSS}}{n - 2}
$$

> **Por que dividimos por $n - 2$ e não por $n$?**
> Temos $n$ observações, mas precisamos estimar **2 parâmetros** ($\hat{\beta}_0$ e $\hat{\beta}_1$) a partir dos mesmos dados para calcular $\hat{y}_i$. Isso impõe duas restrições lineares sobre os resíduos ($\sum (y _ i - \hat{y} _ i) = 0$ e $\sum x _ i(y _ i - \hat{y} _ i) = 0$), reduzindo o número de **graus de liberdade** de $n$ para $n - 2$. Além disso, a divisão por $n - 2$ garante que $\hat{\sigma}^2$ seja um estimador não enviesado de $\sigma^2$, isto é, $\mathbb{E}[\hat{\sigma}^2] = \sigma^2$.

#### Revisão: Distribuição Qui-Quadrado ($\chi^2_k$)

Se $Z _ 1, Z _ 2, \dots, Z _ k \stackrel{\text{iid}}{\sim} N(0, 1)$, então a soma dos quadrados dessas variáveis segue uma **distribuição Qui-Quadrado com $k$ graus de liberdade**:

$$
\sum_{i=1}^{k} Z_i^2 \sim \chi^2_k
$$

#### Distribuição de $\hat{\sigma}^2$

Aplicando a estrutura acima aos resíduos padronizados na regressão linear simples, vale o seguinte resultado (cuja demonstração formal é vista mais adiante no curso):

$$
(n - 2)\frac{\hat{\sigma}^2}{\sigma^2} \sim \chi^2_{n-2}
$$

*Intuição:* note que $(n - 2)\frac{\hat{\sigma}^2}{\sigma^2} = \sum _ {i=1}^{n} \left(\frac{y _ i - \hat{y} _ i}{\sigma}\right)^2$, ou seja, uma soma de $n$ termos quadráticos padronizados que "perde" $2$ graus de liberdade devido à estimação de $\hat{\beta}_0$ e $\hat{\beta}_1$.

#### Novo estimador do Erro Padrão

Substituindo a variância desconhecida $\sigma^2$ pelo seu estimador $\hat{\sigma}^2$, obtemos o **erro padrão estimado** de $\hat{\beta}_1$:

$$
\widehat{\text{SE}}^2(\hat{\beta}_1) = \frac{\hat{\sigma}^2}{\sum_{i=1}^{n} (x_i - \bar{x})^2} \implies \widehat{\text{SE}}(\hat{\beta}_1) = \sqrt{\frac{\hat{\sigma}^2}{\sum_{i=1}^{n} (x_i - \bar{x})^2}}
$$

Com isso, no lugar da estatística $Z = \frac{\hat{\beta} _ 1 - \beta _ 1}{\text{SE}(\hat{\beta} _ 1)} \sim N(0, 1)$ (que não era calculável), passamos a utilizar a estatística $t$:

$$
t = \frac{\hat{\beta}_1 - \beta_1}{\widehat{\text{SE}}(\hat{\beta}_1)}
$$

Como substituímos uma constante ($\sigma$) por uma **variável aleatória** ($\hat{\sigma}$) no denominador, introduzimos uma nova fonte de variabilidade. Por isso, $t$ **não segue mais uma distribuição Normal**, mas sim uma **distribuição $t$ de Student**.

---

### 4. A Distribuição $t$ de Student e a Demonstração de $t \sim t_{n-2}$

#### Definição da Distribuição $t_k$

Se $Z \sim N(0, 1)$ e $K \sim \chi^2_k$ são variáveis aleatórias **independentes**, então a razão abaixo segue uma distribuição **$t$ de Student com $k$ graus de liberdade**:

$$
\frac{Z}{\sqrt{K / k}} \sim t_k
$$

#### Enquadrando a nossa estatística $t$ nessa definição

Já conhecemos as duas peças necessárias (com $k = n - 2$ graus de liberdade):

1. $Z = \dfrac{\hat{\beta} _ 1 - \beta _ 1}{\sigma / \sqrt{\sum _ {i=1}^{n} (x _ i - \bar{x})^2}} \sim N(0, 1)$
2. $K = (n - 2)\dfrac{\hat{\sigma}^2}{\sigma^2} \sim \chi^2 _ {n-2}$

Agora, vamos manipular algebricamente a expressão de $t$ passo a passo para fazer $Z$ e $K$ aparecerem explicitamente:

1. Partimos da definição de $t$ substituindo $\widehat{\text{SE}}(\hat{\beta}_1)$:

   $$
   t = \frac{\hat{\beta}_1 - \beta_1}{\widehat{\text{SE}}(\hat{\beta}_1)} = \frac{\hat{\beta}_1 - \beta_1}{\sqrt{\dfrac{\hat{\sigma}^2}{\sum_{i=1}^{n} (x_i - \bar{x})^2}}}
   $$

2. Separamos a raiz no denominador e dividimos tanto o numerador quanto o denominador pela constante positiva $\sigma$ (o que não altera o valor da fração):

   $$
   t = \frac{\hat{\beta}_1 - \beta_1}{\dfrac{\hat{\sigma}}{\sqrt{\sum_{i=1}^{n} (x_i - \bar{x})^2}}} = \frac{\dfrac{\hat{\beta}_1 - \beta_1}{\sigma / \sqrt{\sum_{i=1}^{n} (x_i - \bar{x})^2}}}{\dfrac{\hat{\sigma}}{\sigma}}
   $$

3. Reescrevemos o denominador $\dfrac{\hat{\sigma}}{\sigma} = \sqrt{\dfrac{\hat{\sigma}^2}{\sigma^2}}$ e multiplicamos e dividimos o interior dessa raiz por $(n - 2)$:

   $$
   t = \frac{\dfrac{\hat{\beta}_1 - \beta_1}{\sigma / \sqrt{\sum_{i=1}^{n} (x_i - \bar{x})^2}}}{\sqrt{\dfrac{(n - 2)\hat{\sigma}^2 / \sigma^2}{n - 2}}} = \frac{Z}{\sqrt{\dfrac{K}{n - 2}}}
   $$

4. **Verificação da independência:** para garantir que essa razão segue $t_{n-2}$, precisamos que $Z$ e $K$ sejam independentes. Isso é garantido pelo fato de que os resíduos $(y _ i - \hat{y} _ i)$ são **independentes** de $\hat{\beta}_1$ (fato que será provado posteriormente). Como $K$ depende apenas dos resíduos (via $\hat{\sigma}^2$) e $Z$ depende apenas de $\hat{\beta}_1$, conclui-se que $Z$ e $K$ são independentes.

Portanto:

$$
t = \frac{\hat{\beta}_1 - \beta_1}{\widehat{\text{SE}}(\hat{\beta}_1)} \sim t_{n-2}
$$

---

### 5. Intervalo de Confiança Prático (com $\widehat{\text{SE}}$)

De forma exata, para um nível de confiança $1 - \alpha$ (por exemplo, $95\% \implies \alpha = 0.05$), usamos o quantil crítico $t_{n-2;\; 1-\alpha/2}$ da distribuição $t_{n-2}$:

$$
\text{IC}_{1-\alpha}(\beta_1) = \Big[\hat{\beta}_1 - t_{n-2;\; 1-\alpha/2} \cdot \widehat{\text{SE}}(\hat{\beta}_1),\;\; \hat{\beta}_1 + t_{n-2;\; 1-\alpha/2} \cdot \widehat{\text{SE}}(\hat{\beta}_1)\Big]
$$

#### Aproximação para $n$ grande

Quando o tamanho da amostra $n$ é grande, o estimador $\hat{\sigma}^2$ fica cada vez mais próximo do valor verdadeiro $\sigma^2$, e as caudas da distribuição $t_{n-2}$ se aproximam rapidamente das caudas da Normal padrão $N(0, 1)$.

Assim, para $n$ grande, continua valendo a regra prática dos "2 erros padrões":

$$
\mathbb{P}\big[|t| \le 2\big] \approx 0.95
$$

Isolando $\beta_1$ exatamente pelo mesmo processo algébrico da Seção 2, obtemos o intervalo de confiança aproximado de $95\%$:

$$
\mathbb{P}\Big[\hat{\beta}_1 - 2 \cdot \widehat{\text{SE}}(\hat{\beta}_1) \le \beta_1 \le \hat{\beta}_1 + 2 \cdot \widehat{\text{SE}}(\hat{\beta}_1)\Big] \approx 0.95
$$

$$
\text{IC}_{95\%}(\beta_1) \approx \Big[\hat{\beta}_1 - 2 \cdot \widehat{\text{SE}}(\hat{\beta}_1),\;\; \hat{\beta}_1 + 2 \cdot \widehat{\text{SE}}(\hat{\beta}_1)\Big]
$$

*(O mesmo raciocínio se aplica diretamente ao intercepto $\beta_0$, substituindo $\hat{\beta}_1$ por $\hat{\beta}_0$ e usando $\widehat{\text{SE}}(\hat{\beta} _ 0) = \sqrt{\hat{\sigma}^2 \left(\frac{1}{n} + \frac{\bar{x}^2}{\sum _ {i=1}^{n}(x _ i - \bar{x})^2}\right)}$.)*

---

### 6. Exemplo Prático (`sales` em função de `TV`)

Ao ajustar uma regressão linear simples de `sales` (vendas) em função de `TV` (investimento em publicidade na TV), obtemos:

* **Estimativa pontual:** $\hat{\beta}_1 = 0.0475$
* **Intervalo de confiança de 95%:** $[0.042,\; 0.053]$

#### O que esse resultado nos diz?

1. **Estimativa do efeito:** para cada aumento de $1$ unidade no investimento em `TV`, estima-se em média um aumento de $0.0475$ unidades em `sales`.
2. **Incerteza associada:** com $95\%$ de confiança, o verdadeiro parâmetro populacional $\beta_1$ está contido no intervalo entre $0.042$ e $0.053$.
3. **Relação com o erro padrão:** a margem de erro (metade da largura do intervalo) é $\frac{0.053 - 0.042}{2} = 0.0055$, o que implica $\widehat{\text{SE}}(\hat{\beta}_1) \approx \frac{0.0055}{2} = 0.00275$.
4. **Indício de significância estatística:** como o valor $0$ **não pertence** ao intervalo $[0.042,\; 0.053]$, temos forte evidência estatística de que $\beta_1 \neq 0$ — ou seja, existe uma relação linear positiva estatisticamente relevante entre gastos com `TV` e `sales` (gancho direto para os **testes de hipóteses**).

---

## Teste de Hipótese e $p$-valor

Os intervalos de confiança permitem verificar diretamente se existe evidência de relação linear entre a variável explicativa $X$ e a resposta $Y$. Se o intervalo de confiança de $95\%$ para $\beta_1$ **não contém o zero**, temos evidência estatística de que provavelmente $\beta_1 \neq 0$. Essa mesma ideia pode ser formalizada como um **teste de hipótese**.

---

### 1. Formulação das Hipóteses

No modelo de regressão linear simples $Y = \beta _ 0 + \beta _ 1 X + \varepsilon$, o coeficiente angular $\beta_1$ mede o efeito linear médio de $X$ sobre $Y$. Para testar se $X$ tem algum impacto linear sobre $Y$, formulamos duas hipóteses complementares:

$$
H_0 : \beta_1 = 0 \qquad \text{(Hipótese Nula)}
$$

$$
H_A : \beta_1 \neq 0 \qquad \text{(Hipótese Alternativa)}
$$

* **Sob $H_0$ ($\beta_1 = 0$):** o modelo se reduz a $Y = \beta_0 + \varepsilon$, isto é, variações em $X$ não produzem alteração linear no valor esperado de $Y$ (não há relação linear entre $X$ e $Y$).
* **Sob $H_A$ ($\beta_1 \neq 0$):** existe uma relação linear entre $X$ e $Y$, podendo ser positiva ($\beta_1 > 0$) ou negativa ($\beta_1 < 0$). Por testar desvios nos dois sentidos, esse é um **teste bilateral** (ou bicaudal).

---

### 2. A Estatística de Teste sob $H_0$ ($T$ e $t_{\text{obs}}$)

Na seção anterior, demonstramos que, para o verdadeiro parâmetro $\beta_1$, a estatística padronizada com o erro padrão estimado segue uma distribuição $t$ de Student com $n - 2$ graus de liberdade:

$$
T = \frac{\hat{\beta}_1 - \beta_1}{\widehat{\text{SE}}(\hat{\beta}_1)} \sim t_{n-2}
$$

Agora, fazemos o seguinte experimento mental: **assumimos temporariamente que $H_0$ é verdadeira**, ou seja, substituímos $\beta_1 = 0$ na fórmula acima. De antemão (antes de coletar os dados), a variável aleatória $T$ deve seguir:

$$
T \stackrel{H_0}{=} \frac{\hat{\beta}_1 - 0}{\widehat{\text{SE}}(\hat{\beta}_1)} = \frac{\hat{\beta}_1}{\widehat{\text{SE}}(\hat{\beta}_1)} \sim t_{n-2}
$$

Depois de coletarmos a amostra e calcularmos as estimativas $\hat{\beta}_1$ e $\widehat{\text{SE}}(\hat{\beta}_1)$, obtemos um valor numérico concreto chamado **estatística $t$ observada**:

$$
t_{\text{obs}} = \frac{\hat{\beta}_1}{\widehat{\text{SE}}(\hat{\beta}_1)}
$$

#### Diferença entre $T$ e $t_{\text{obs}}$
* **$T$ (maiúsculo):** é a **variável aleatória** teórica que segue a distribuição $t_{n-2}$ (centrada em $0$) caso $H_0$ seja verdadeira.
* **$t_{\text{obs}}$:** é o **número fixo** efetivamente obtido com a nossa amostra. Ele mede **a quantos erros padrões estimados** o nosso $\hat{\beta}_1$ está distante de $0$.

> **Intuição:** se $H_0$ fosse verdadeira ($\beta_1 = 0$), esperaríamos que $\hat{\beta}_1$ ficasse próximo de $0$ (apenas oscilando por ruído amostral), gerando um $|t_{\text{obs}}|$ pequeno (geralmente entre $-2$ e $2$). Um $|t_{\text{obs}}|$ muito grande indica que $\hat{\beta}_1$ está longe demais de $0$ para ser explicado facilmente apenas pelo acaso.

---

### 3. O $p$-valor

Para transformar essa intuição em uma medida probabilística exata, calculamos o **$p$-valor**.

#### Intuição
Assumindo que a hipótese nula $H_0$ é verdadeira ($\beta_1 = 0$), **quão improvável seria observar uma estatística de teste tão ou mais extrema (distante de zero) quanto o $t_{\text{obs}}$ que obtivemos na nossa amostra?**

#### Definição Matemática
Matematicamente, para o teste bilateral $H _ A: \beta _ 1 \neq 0$, o $p$-valor é a probabilidade de uma variável aleatória $T \sim t_{n-2}$ assumir um valor maior ou igual, em módulo, ao valor observado:

$$
p\text{-valor} = \mathbb{P}\big[|T| \ge |t_{\text{obs}}|\big]
$$

*(Observação técnica: quando $t_{\text{obs}} > 0$, a expressão se escreve diretamente como $\mathbb{P}[|T| > t_{\text{obs}}]$, e como a distribuição $t_{n-2}$ é contínua, usar $>$ ou $\ge$ produz exatamente a mesma probabilidade. Escrever $|t_{\text{obs}}|$ garante que a fórmula também funcione quando a inclinação estimada $\hat{\beta}_1$ é negativa e $t_{\text{obs}} < 0$.)*

Como a distribuição $t_{n-2}$ é **simétrica em torno de zero**, o $p$-valor corresponde à soma das áreas das duas caudas além de $-|t_{\text{obs}}|$ e $+|t_{\text{obs}}|$:

$$
p\text{-valor} = \mathbb{P}\big[T \le -|t_{\text{obs}}|\big] + \mathbb{P}\big[T \ge |t_{\text{obs}}|\big] = 2 \cdot \mathbb{P}\big[T \ge |t_{\text{obs}}|\big]
$$

Na prática, softwares estatísticos (como Python/`statsmodels`/`scipy` ou R) calculam essa área automaticamente usando a função de distribuição acumulada (FDA) da distribuição $t_{n-2}$.

---

### 4. Regra de Decisão e Nível de Significância ($\alpha$)

Para tomar uma decisão objetiva, definimos previamente um limiar chamado **nível de significância $\alpha$** (valores usuais: $\alpha = 0.05 = 5\%$ ou $\alpha = 0.01 = 1\%$):

| Condição | Decisão | Interpretação |
| :--- | :--- | :--- |
| **$p\text{-valor} < \alpha$** (muito pequeno) | **Rejeitamos $H_0$** | Seria muito improvável observar um $t_{\text{obs}}$ tão extremo apenas por acaso sob $H_0$. Há evidência estatística de que $\beta_1 \neq 0$ (efeito estatisticamente significativo). |
| **$p\text{-valor} \ge \alpha$** | **Não rejeitamos $H_0$** | O valor observado é plausível caso $\beta_1 = 0$. Não há evidência estatística suficiente para afirmar que $X$ tem impacto linear em $Y$. |

#### Equivalência exata com o Intervalo de Confiança
Para o teste bilateral com nível de significância $\alpha$ (por exemplo, $\alpha = 0.05$) e um intervalo de confiança de nível $1 - \alpha$ (por exemplo, $95\%$):

$$
\text{Rejeitar } H_0 \text{ ($p\text{-valor} < \alpha$)} \iff 0 \notin \text{IC}_{1-\alpha}(\beta_1)
$$

Por exemplo, para $n$ grande e $\alpha = 0.05$, como $\mathbb{P}[|T| > 2] \approx 0.05$, rejeitamos $H_0$ sempre que $|t_{\text{obs}}| \gtrsim 2$, o que ocorre exatamente quando o intervalo $\hat{\beta} _ 1 \pm 2 \cdot \widehat{\text{SE}}(\hat{\beta} _ 1)$ não cruza o zero.

#### Cuidados na Interpretação (Erros Comuns)
* **O $p$-valor NÃO é a probabilidade de $H_0$ ser verdadeira.** Ou seja, $p\text{-valor} \neq \mathbb{P}(H_0 \mid \text{dados})$. Ele é a probabilidade de observar resultados tão ou mais extremos *supondo* que $H_0$ é verdadeira: $\mathbb{P}(|T| \ge |t _ {\text{obs}}| \mid H _ 0)$.
* **Não rejeitar $H_0$ NÃO prova que $\beta_1 = 0$.** Isso apenas indica ausência de evidência suficiente na amostra (que pode ocorrer por tamanho amostral pequeno ou alto ruído $\sigma^2$).

---

### 5. Retomando o Exemplo Prático (`sales` em função de `TV`)

Usando os valores obtidos na seção anterior ($\hat{\beta}_1 = 0.0475$ e $\widehat{\text{SE}}(\hat{\beta}_1) \approx 0.00275$), calculamos a estatística observada sob $H _ 0: \beta _ 1 = 0$:

$$
t_{\text{obs}} = \frac{\hat{\beta}_1}{\widehat{\text{SE}}(\hat{\beta}_1)} \approx \frac{0.0475}{0.00275} \approx 17.27
$$

* O valor $\hat{\beta}_1$ está a mais de **17 erros padrões** de distância de zero.
* A probabilidade de uma distribuição $t_{n-2}$ produzir $|T| \ge 17.27$ por puro acaso é minúscula ($p\text{-valor} \ll 0.0001$, muito menor que $5\%$).
* **Conclusão:** rejeitamos $H _ 0: \beta _ 1 = 0$ e concluímos que há forte evidência estatística de que investimentos em `TV` estão linearmente associados às vendas (`sales`) — exatamente o mesmo veredito dado pelo intervalo de confiança $[0.042,\; 0.053]$ não conter o zero.

---

## Exemplo Prático: Interpretação de uma Tabela de Regressão (`sales` vs. `TV`)

Na prática, ao ajustar uma regressão linear simples em qualquer software estatístico (como Python ou R), os resultados são apresentados em uma tabela de resumo como a abaixo, obtida ao regredir `sales` ($Y$) em `TV` ($X$):

| Termo | `Coefficient` | `Std Error` | `t-statistic` | `p-value` |
| :--- | :---: | :---: | :---: | :---: |
| **`Intercept` ($\hat{\beta}_0$)** | $7.0325$ | $0.4578$ | $15.36$ | $< 0.0001$ |
| **`TV` ($\hat{\beta}_1$)** | $0.0475$ | $0.0027$ | $17.67$ | $< 0.0001$ |

---

### 1. A Reta Ajustada e a Interpretação dos Coeficientes (`Coefficient`)

Partindo da equação de predição do modelo de regressão linear simples:

$$
\hat{y} = \hat{\beta}_0 + \hat{\beta}_1 x
$$

Substituindo as estimativas obtidas na coluna `Coefficient`:

$$
\widehat{\text{sales}} = 7.0325 + 0.0475 \cdot \text{TV}
$$

* **Intercepto ($\hat{\beta}_0 = 7.0325$):** representa o valor médio estimado de `sales` quando `TV` $= 0$. Ou seja, mesmo sem investir em publicidade na TV, estima-se em média $7.0325$ unidades de vendas.
* **Inclinação ($\hat{\beta}_1 = 0.0475$):** representa a variação média estimada em `sales` para cada aumento de $1$ unidade no investimento em `TV`. O sinal positivo indica uma associação linear crescente entre $X$ e $Y$.

---

### 2. O Erro Padrão Estimado (`Std Error`)

A coluna `Std Error` traz os valores de $\widehat{\text{SE}}(\hat{\beta}_0) = 0.4578$ e $\widehat{\text{SE}}(\hat{\beta}_1) = 0.0027$.

Ela mede a **incerteza amostral** das nossas estimativas: se coletássemos diversas novas amostras da mesma população e ajustássemos a regressão novamente em cada uma delas, o erro padrão indica o quanto esperaríamos que $\hat{\beta}_0$ e $\hat{\beta}_1$ variassem, em média, em torno dos verdadeiros parâmetros $\beta_0$ e $\beta_1$.

#### Reconstruindo os Intervalos de Confiança de 95% a partir da tabela

Usando a fórmula aproximada do intervalo de confiança de $95\%$ (para $n$ grande):

$$
\text{IC}_{95\%}(\beta_j) \approx \Big[\hat{\beta}_j - 2 \cdot \widehat{\text{SE}}(\hat{\beta}_j),\;\; \hat{\beta}_j + 2 \cdot \widehat{\text{SE}}(\hat{\beta}_j)\Big]
$$

* **Para o Intercepto ($\beta_0$):**

  $$
  \text{IC}_{95\%}(\beta_0) \approx 7.0325 \pm 2 \cdot 0.4578 = 7.0325 \pm 0.9156 = [6.1169,\; 7.9481]
  $$

* **Para `TV` ($\beta_1$):**

  $$
  \text{IC}_{95\%}(\beta_1) \approx 0.0475 \pm 2 \cdot 0.0027 = 0.0475 \pm 0.0054 = [0.0421,\; 0.0529] \approx [0.042,\; 0.053]
  $$

Note que **nenhum dos dois intervalos contém o zero**, o que já antecipa a rejeição das hipóteses nulas nos testes a seguir.

---

### 3. A Estatística $t$ Observada (`t-statistic`)

Para cada parâmetro $\beta_j$ ($j \in \{0, 1\}$), a tabela testa individualmente a hipótese nula de que o parâmetro é nulo:

$$
H_0 : \beta_j = 0 \qquad \text{vs.} \qquad H_A : \beta_j \neq 0
$$

Sob $H_0$, a fórmula da estatística de teste observada é a razão entre o coeficiente estimado e o seu erro padrão:

$$
t_{\text{obs}}(\hat{\beta}_j) = \frac{\hat{\beta}_j - 0}{\widehat{\text{SE}}(\hat{\beta}_j)} = \frac{\hat{\beta}_j}{\widehat{\text{SE}}(\hat{\beta}_j)}
$$

#### Cálculo passo a passo

1. **Para o `Intercept` ($\hat{\beta}_0$):**

   $$
   t_{\text{obs}}(\hat{\beta}_0) = \frac{7.0325}{0.4578} = \frac{70325}{4578} \approx 15.36
   $$

2. **Para `TV` ($\hat{\beta}_1$):**

   $$
   t_{\text{obs}}(\hat{\beta}_1) = \frac{0.0475}{0.0027} = \frac{475}{27} \approx 17.59
   $$

> **Por que a tabela exibe $17.67$ em vez de $17.59$?**
> Porque a tabela arredondou `Coefficient` ($0.0475$) e `Std Error` ($0.0027$) para 4 casas decimais apenas para exibição. Internamente, o software calcula a razão mantendo todas as casas decimais originais antes de arredondar o resultado final (por exemplo, um erro padrão real próximo de $0.00269$ eleva a razão para $\approx 17.67$).

#### Interpretação intuitiva dos valores de $t$

O `t-statistic` mede **a quantos erros padrões de distância do zero** a estimativa se encontra:
* $\hat{\beta}_0$ está a **$15.36$ erros padrões** acima de zero.
* $\hat{\beta}_1$ está a **$17.67$ erros padrões** acima de zero.

Em uma distribuição $t_{n-2}$, valores com $|t| > 2$ já começam a ser considerados raros ao nível de $5\%$. Valores na casa de $15$ e $17$ estão extremamente afastados do centro da distribuição sob $H_0$, indicando que as estimativas são grandes em comparação com o seu próprio ruído (erro padrão).

---

### 4. O $p$-valor (`p-value`)

A coluna `p-value` reporta a probabilidade bilateral associada a cada estatística observada sob a distribuição $T \sim t_{n-2}$:

$$
p\text{-valor} = \mathbb{P}\big[|T| \ge |t_{\text{obs}}|\big]
$$

Tanto para `Intercept` quanto para `TV`, obtemos:

$$
p\text{-valor} < 0.0001
$$

**O que isso significa na prática:**
* Se o verdadeiro $\beta_0$ fosse igual a zero, a probabilidade de obtermos uma estatística $|T| \ge 15.36$ apenas por flutuação amostral seria menor que $0.0001$ (menos de $0.01\%$, ou menos de $1$ em $10\,000$).
* Se o verdadeiro $\beta_1$ fosse igual a zero (ou seja, se `TV` não tivesse efeito linear nenhum sobre `sales`), a probabilidade de observarmos $|T| \ge 17.67$ apenas por acaso também seria menor que $0.0001$.

---

### 5. Conclusões Finais do Exemplo

Reunindo todas as colunas da tabela (e adotando um nível de significância padrão como $\alpha = 0.05$ ou mesmo $\alpha = 0.01$):

1. **Altas estatísticas $t$ levam a $p$-valores minúsculos:** como os erros padrões são muito pequenos em relação aos coeficientes estimados, $|t_{\text{obs}}|$ é muito alto ($15.36$ e $17.67$), empurrando os resultados para o extremo das caudas da distribuição $t_{n-2}$ e gerando $p$-valores abaixo de $0.0001$.
2. **Rejeição de $H_0$ para ambos os parâmetros:** é estatisticamente muito improvável que $\beta_0 = 0$ ou $\beta_1 = 0$ tenham gerado esses dados por puro acaso. Portanto, rejeitamos tanto $H _ 0: \beta _ 0 = 0$ quanto $H _ 0: \beta _ 1 = 0$.
3. **Relação entre $X$ e $Y$:** como rejeitamos $H _ 0: \beta _ 1 = 0$ com fortíssima evidência estatística, concluímos que existe uma **relação linear estatisticamente significativa** entre o investimento em `TV` ($X$) e as vendas `sales` ($Y$).

> **Observação importante:** o teste $t$ confirma que existe evidência estatística de associação linear ($\beta_1 \neq 0$), mas **não responde sozinho** quão bem a reta explica a variabilidade total dos dados — para avaliar a qualidade global do ajuste, recorremos a métricas como o erro padrão residual ($\text{RSE}$) e o coeficiente de determinação ($R^2$).

---

## Medição da Exatidão do Modelo Linear: $\text{RSE}$ e $R^2$

Depois de rejeitarmos $H _ 0 : \beta _ 1 = 0$ no teste de hipótese, sabemos que existe evidência estatística de uma associação linear entre $X$ e $Y$. Contudo, o $p$-valor não indica **quão bem o modelo se ajusta aos dados**. Para avaliar a qualidade global do ajuste, utilizamos dois diagnósticos fundamentais: o **Erro Padrão Residual ($\text{RSE}$)** e o **Coeficiente de Determinação ($R^2$)**.

---

### 1. Erro Padrão Residual ($\text{RSE}$ — *Residual Standard Error*)

O $\text{RSE}$ é uma estimativa do desvio padrão $\sigma$ do termo de erro irreduzível $\varepsilon$ (ou seja, $\text{RSE} = \hat{\sigma}$). Na regressão linear simples, a sua fórmula é:

$$
\text{RSE} = \sqrt{\frac{1}{n - 2}\,\text{RSS}} = \sqrt{\frac{1}{n - 2}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}
$$

em que $\text{RSS} = \sum _ {i=1}^{n}(y _ i - \hat{y} _ i)^2$ é a **Soma dos Quadrados dos Resíduos** (*Residual Sum of Squares*).

#### Interpretação e características principais
* **Significado prático:** mede o desvio típico (médio) entre os valores observados $y_i$ e os valores previstos pela reta de regressão $\hat{y}_i$. Mesmo que conhecêssemos exatamente os verdadeiros parâmetros $\beta_0$ e $\beta_1$, qualquer previsão teria, em média, um erro da ordem de $\text{RSE}$ devido à variabilidade inerente de $\varepsilon$.
* **Graus de liberdade ($n - 2$):** na regressão linear simples estimam-se $2$ parâmetros ($\hat{\beta}_0$ e $\hat{\beta}_1$), perdendo-se $2$ graus de liberdade. *(Na regressão linear múltipla com $p$ variáveis explicativas mais o intercepto, o denominador generaliza-se para $n - p - 1$.)*
* **Limitação de escala:** o $\text{RSE}$ é expresso **nas mesmas unidades da variável resposta $Y$**. Por esse motivo, sem conhecer a escala de $Y$, não é imediato julgar se um determinado valor de $\text{RSE}$ é "bom" ou "mau" (por exemplo, um $\text{RSE} = 3$ é excelente se $Y$ variar em milhares, mas elevado se $Y$ variar entre $0$ e $10$).

---

### 2. Coeficiente de Determinação ($R^2$)

Para contornar a dependência de escala do $\text{RSE}$, utiliza-se o **$R^2$**, uma medida adimensional que indica a **fração (ou proporção) da variância total de $Y$ explicada pelo modelo**, em comparação com o modelo mais simples possível (prever sempre a média amostral $\bar{y}$).

#### Fórmulas base

Definimos duas somas de quadrados:

1. **Soma Total dos Quadrados ($\text{TSS}$):** mede a variabilidade total de $Y$ em torno da sua média (corresponde ao erro cometido por um modelo nulo que prevê $\hat{y}_i = \bar{y}$ para todas as observações):

   $$
   \text{TSS} = \sum_{i=1}^{n}(y_i - \bar{y})^2
   $$

2. **Soma dos Quadrados dos Resíduos ($\text{RSS}$):** mede a variabilidade que **permanece por explicar** após o ajuste do modelo linear:

   $$
   \text{RSS} = \sum_{i=1}^{n}(y_i - \hat{y}_i)^2
   $$

A diferença $\text{TSS} - \text{RSS}$ representa a redução no erro quadrático obtida ao usar a regressão em vez da média $\bar{y}$. Dividindo pela variabilidade total $\text{TSS}$, obtemos:

$$
R^2 = \frac{\text{TSS} - \text{RSS}}{\text{TSS}} = \frac{\sum_{i=1}^{n}(y_i - \bar{y})^2 - \sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2} = 1 - \frac{\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2}
$$

#### Propriedades e limites ($0 \le R^2 \le 1$)

Num modelo de regressão linear com intercepto ajustado por mínimos quadrados sobre os dados de treino, o $R^2$ está sempre **limitado inferiormente por $0$ e superiormente por $1$**:

$$
0 \le R^2 \le 1
$$

Porquê?
1. **Limite superior ($R^2 \le 1$):** como $\text{RSS} = \sum _ {i=1}^{n}(y _ i - \hat{y} _ i)^2 \ge 0$ (soma de quadrados) e $\text{TSS} > 0$, tem-se $\frac{\text{RSS}}{\text{TSS}} \ge 0$, logo $1 - \frac{\text{RSS}}{\text{TSS}} \le 1$.
   * **Caso extremo $R^2 = 1$:** ocorre quando $\text{RSS} = 0$, isto é, **$\hat{y} _ i = y _ i$ para todo o $i$**. Todos os pontos assentam perfeitamente sobre a reta ajustada e o modelo explica $100\%$ da variabilidade de $Y$.
2. **Limite inferior ($R^2 \ge 0$):** o modelo constante $\hat{y}_i = \bar{y}$ (obtido fazendo $\beta_0 = \bar{y}$ e $\beta_1 = 0$) pertence ao conjunto de retas candidatas avaliadas na minimização do $\text{RSS}$. Uma vez que os mínimos quadrados escolhem o mínimo global de $\text{RSS}$, o modelo ajustado nunca pode ter um $\text{RSS}$ pior do que o modelo constante: $\text{RSS} \le \text{TSS} \implies \frac{\text{RSS}}{\text{TSS}} \le 1 \implies R^2 \ge 0$.
   * **Caso extremo $R^2 = 0$:** ocorre quando $\text{RSS} = \text{TSS}$, isto é, **$\hat{y}_i = \bar{y}$ para todo o $i$** ($\hat{\beta}_1 = 0$). A variável explicativa não traz qualquer melhoria face a prever simplesmente a média de $Y$.

Quanto maior for o $R^2$ (mais próximo de $1$), maior é a proporção da variabilidade de $Y$ capturada pelo modelo linear.

---

## Regressão Linear Múltipla: Formulação Matricial e Estimação

Na prática, a variável resposta $Y$ raramente depende de apenas uma única variável explicativa. Na **regressão linear múltipla**, incorporamos $p$ variáveis explicativas $X _ 1, X _ 2, \dots, X _ p$:

$$
Y = f(X_1, \dots, X_p) + \varepsilon = \beta_0 + \beta_1 X_1 + \beta_2 X_2 + \dots + \beta_p X_p + \varepsilon
$$

* **Interpretação de $\beta_j$:** representa a variação média esperada em $Y$ por cada aumento de $1$ unidade em $X_j$, **mantendo todas as restantes variáveis explicativas fixas** (*ceteris paribus*).

---

### 1. Notação Matricial

Para uma amostra com $n$ observações, temos um sistema de $n$ equações escalares:

$$
y_i = \beta_0 + \beta_1 X_{i,1} + \beta_2 X_{i,2} + \dots + \beta_p X_{i,p} + \varepsilon_i, \qquad i = 1, \dots, n
$$

Reunindo as quantidades em vetores e matrizes:

$$
\mathbf{y} = \begin{pmatrix} y_1 \\ y_2 \\ \vdots \\ y_n \end{pmatrix} \in \mathbb{R}^{n}, \qquad \mathbf{X} = \begin{bmatrix} 1 & X_{1,1} & \dots & X_{1,p} \\ 1 & X_{2,1} & \dots & X_{2,p} \\ \vdots & \vdots & \ddots & \vdots \\ 1 & X_{n,1} & \dots & X_{n,p} \end{bmatrix} \in \mathbb{R}^{n \times (p+1)}, \qquad \boldsymbol{\beta} = \begin{pmatrix} \beta_0 \\ \beta_1 \\ \vdots \\ \beta_p \end{pmatrix} \in \mathbb{R}^{p+1}, \qquad \boldsymbol{\varepsilon} = \begin{pmatrix} \varepsilon_1 \\ \varepsilon_2 \\ \vdots \\ \varepsilon_n \end{pmatrix} \in \mathbb{R}^{n}
$$

* **A matriz de desenho $\mathbf{X}$:** cada linha $i$ corresponde a uma observação e cada coluna corresponde a uma variável explicativa. A **primeira coluna composta apenas por $1$s** existe para multiplicar o intercepto $\beta_0$ em todas as linhas.

Com esta notação, todo o sistema de $n$ equações sintetiza-se numa única equação matricial:

$$
y_i = \beta_0 + \beta_1 X_{i1} + \beta_2 X_{i2} + \dots + \beta_p X_{ip} + \varepsilon_i,\; \forall i \iff \mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\varepsilon}
$$

#### Função objetivo $\text{RSS}(\boldsymbol{\beta})$ na forma matricial

Definindo o vetor de resíduos para um candidato $\boldsymbol{\beta}$ como $\mathbf{r} = \mathbf{y} - \mathbf{X}\boldsymbol{\beta} \in \mathbb{R}^n$, cuja $i$-ésima entrada é $r _ i = y _ i - \beta _ 0 - \sum _ {j=1}^{p} \beta _ j X _ {ij}$, a soma dos quadrados dos resíduos corresponde ao produto interno $\mathbf{r}^T \mathbf{r}$ (quadrado da norma euclidiana $\|\mathbf{r}\|_2^2$):

$$
\text{RSS}(\boldsymbol{\beta}) = \sum_{i=1}^{n} \left( y_i - \beta_0 - \sum_{j=1}^{p} \beta_j X_{ij} \right)^2 = (\mathbf{y} - \mathbf{X}\boldsymbol{\beta})^T (\mathbf{y} - \mathbf{X}\boldsymbol{\beta})
$$

---

### 2. Derivação do Estimador de Mínimos Quadrados ($\hat{\boldsymbol{\beta}}$)

Queremos encontrar o vetor $\hat{\boldsymbol{\beta}} = \arg\min_{\boldsymbol{\beta}} \text{RSS}(\boldsymbol{\beta})$.

#### Passo 1: Expandir $\text{RSS}(\boldsymbol{\beta})$

Aplicando a propriedade da transposta de uma soma e de um produto ($(\mathbf{A}\mathbf{B})^T = \mathbf{B}^T\mathbf{A}^T$):

$$
\begin{aligned}
\text{RSS}(\boldsymbol{\beta}) &= (\mathbf{y}^T - \boldsymbol{\beta}^T \mathbf{X}^T)(\mathbf{y} - \mathbf{X}\boldsymbol{\beta}) \\
&= \mathbf{y}^T \mathbf{y} - \mathbf{y}^T \mathbf{X}\boldsymbol{\beta} - \boldsymbol{\beta}^T \mathbf{X}^T \mathbf{y} + \boldsymbol{\beta}^T \mathbf{X}^T \mathbf{X}\boldsymbol{\beta}
\end{aligned}
$$

Como o termo $\mathbf{y}^T \mathbf{X}\boldsymbol{\beta}$ é um **escalar** ($1 \times 1$), é igual à sua própria transposta: $(\mathbf{y}^T \mathbf{X}\boldsymbol{\beta})^T = \boldsymbol{\beta}^T \mathbf{X}^T \mathbf{y}$. Juntando os dois termos intermédios:

$$
\text{RSS}(\boldsymbol{\beta}) = \mathbf{y}^T \mathbf{y} - 2\boldsymbol{\beta}^T \mathbf{X}^T \mathbf{y} + \boldsymbol{\beta}^T \mathbf{X}^T \mathbf{X}\boldsymbol{\beta}
$$

#### Passo 2: Enunciar e aplicar as regras de cálculo matricial

Para um vetor $\boldsymbol{\beta}$, um vetor constante $\mathbf{a}$ e uma matriz constante **simétrica** $\mathbf{A}$ ($\mathbf{A}^T = \mathbf{A}$), valem as identidades:

1. $\dfrac{\partial (\mathbf{a}^T \boldsymbol{\beta})}{\partial \boldsymbol{\beta}} = \mathbf{a}$
2. $\dfrac{\partial (\boldsymbol{\beta}^T \mathbf{A}\boldsymbol{\beta})}{\partial \boldsymbol{\beta}} = 2\mathbf{A}\boldsymbol{\beta}$
3. $\dfrac{\partial (\mathbf{A}\boldsymbol{\beta})}{\partial \boldsymbol{\beta}^T} = \mathbf{A}$

Note-se que $\mathbf{X}^T\mathbf{X}$ é simétrica, pois $(\mathbf{X}^T\mathbf{X})^T = \mathbf{X}^T(\mathbf{X}^T)^T = \mathbf{X}^T\mathbf{X}$. Aplicando as regras acima com $\mathbf{a} = \mathbf{X}^T\mathbf{y}$ e $\mathbf{A} = \mathbf{X}^T\mathbf{X}$:

* **Gradiente (primeira derivada):**

  $$
  \frac{\partial \text{RSS}}{\partial \boldsymbol{\beta}} = \mathbf{0} - 2\mathbf{X}^T\mathbf{y} + 2\mathbf{X}^T\mathbf{X}\boldsymbol{\beta} = -2\mathbf{X}^T(\mathbf{y} - \mathbf{X}\boldsymbol{\beta})
  $$

* **Matriz Hessiana (segunda derivada):**

  $$
  \frac{\partial^2 \text{RSS}}{\partial \boldsymbol{\beta}\,\partial \boldsymbol{\beta}^T} = \frac{\partial}{\partial \boldsymbol{\beta}^T}\big(-2\mathbf{X}^T\mathbf{y} + 2\mathbf{X}^T\mathbf{X}\boldsymbol{\beta}\big) = 2\mathbf{X}^T\mathbf{X}
  $$

#### Passo 3: Convexidade estrita e condição de posto cheio

Suponhamos que a matriz $\mathbf{X} \in \mathbb{R}^{n \times (p+1)}$ tem **posto cheio por colunas** ($\text{posto}(\mathbf{X}) = p + 1$, ou seja, $n \ge p + 1$ e as colunas de $\mathbf{X}$ são linearmente independentes — ausência de multicolinearidade perfeita).

Para qualquer vetor não nulo $\mathbf{v} \in \mathbb{R}^{p+1} \setminus \{\mathbf{0}\}$:

$$
\mathbf{v}^T (\mathbf{X}^T \mathbf{X})\mathbf{v} = (\mathbf{X}\mathbf{v})^T (\mathbf{X}\mathbf{v}) = \|\mathbf{X}\mathbf{v}\|_2^2 \ge 0
$$

Como as colunas de $\mathbf{X}$ são linearmente independentes, $\mathbf{X}\mathbf{v} = \mathbf{0} \iff \mathbf{v} = \mathbf{0}$. Logo, para todo o $\mathbf{v} \neq \mathbf{0}$:

$$
\mathbf{v}^T (\mathbf{X}^T \mathbf{X})\mathbf{v} > 0
$$

Isto prova que $\mathbf{X}^T \mathbf{X}$ (e consequentemente a Hessiana $2\mathbf{X}^T \mathbf{X}$) é **positiva definida**. Daqui resultam duas garantias essenciais:
1. A função $\text{RSS}(\boldsymbol{\beta})$ é **estritamente convexa**, pelo que qualquer ponto crítico é o **mínimo global único**.
2. A matriz $\mathbf{X}^T \mathbf{X}$ não possui valores próprios nulos, sendo portanto **invertível** (existe $(\mathbf{X}^T \mathbf{X})^{-1}$).

#### Passo 4: Condição de primeira ordem (Equações Normais)

Igualando o gradiente a zero:

$$
-2\mathbf{X}^T(\mathbf{y} - \mathbf{X}\hat{\boldsymbol{\beta}}) = \mathbf{0} \iff \mathbf{X}^T(\mathbf{y} - \mathbf{X}\hat{\boldsymbol{\beta}}) = \mathbf{0}
$$

$$
\mathbf{X}^T\mathbf{X}\hat{\boldsymbol{\beta}} = \mathbf{X}^T\mathbf{y}
$$

Multiplicando ambos os lados à esquerda por $(\mathbf{X}^T\mathbf{X})^{-1}$, obtemos a fórmula fechada do estimador de mínimos quadrados ordinários (OLS):

$$
\hat{\boldsymbol{\beta}} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}
$$

---

### 3. Previsões, Matriz *Hat* ($\mathbf{H}$) e Interpretação Geométrica

O vetor de valores previstos $\hat{\mathbf{y}} \in \mathbb{R}^n$ obtém-se multiplicando $\mathbf{X}$ pelo estimador $\hat{\boldsymbol{\beta}}$:

$$
\hat{\mathbf{y}} = \mathbf{X}\hat{\boldsymbol{\beta}} = \mathbf{X}(\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y} = \mathbf{H}\mathbf{y}
$$

onde definimos a **matriz *hat*** (*hat matrix*, porque "coloca o chapéu" em $\mathbf{y}$):

$$
\mathbf{H} = \mathbf{X}(\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T \in \mathbb{R}^{n \times n}
$$

#### Demonstração das propriedades algébricas de $\mathbf{H}$

1. **Simetria ($\mathbf{H}^T = \mathbf{H}$):**
   Usando $(\mathbf{A}\mathbf{B}\mathbf{C})^T = \mathbf{C}^T\mathbf{B}^T\mathbf{A}^T$ e $((\mathbf{X}^T\mathbf{X})^{-1})^T = ((\mathbf{X}^T\mathbf{X})^T)^{-1} = (\mathbf{X}^T\mathbf{X})^{-1}$:

   $$
   \mathbf{H}^T = \Big(\mathbf{X}(\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\Big)^T = (\mathbf{X}^T)^T \Big((\mathbf{X}^T\mathbf{X})^{-1}\Big)^T \mathbf{X}^T = \mathbf{X}(\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T = \mathbf{H}
   $$

2. **Idempotência ($\mathbf{H}\mathbf{H} = \mathbf{H}$):**

   $$
   \mathbf{H}\mathbf{H} = \mathbf{X}(\mathbf{X}^T\mathbf{X})^{-1}\underbrace{\mathbf{X}^T\mathbf{X}(\mathbf{X}^T\mathbf{X})^{-1}}_{\mathbf{I}}\mathbf{X}^T = \mathbf{X}(\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T = \mathbf{H}
   $$

#### Visualização geométrica do que está a acontecer

Em Álgebra Linear, uma matriz simétrica e idempotente é exatamente uma **matriz de projeção ortogonal**. Eis a leitura geométrica da regressão linear em $\mathbb{R}^n$:

* **O subespaço das previsões:** qualquer vetor da forma $\mathbf{X}\boldsymbol{\beta}$ é uma combinação linear das colunas de $\mathbf{X}$. Assim, todas as previsões possíveis pertencem ao **espaço coluna** de $\mathbf{X}$, denotado por $\text{Col}(\mathbf{X}) \subset \mathbb{R}^n$ (um subespaço de dimensão $p + 1$).
* **O problema de minimização:** minimizar $\text{RSS}(\boldsymbol{\beta}) = \|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|_2^2$ equivale a procurar o ponto $\hat{\mathbf{y}} \in \text{Col}(\mathbf{X})$ cuja distância euclidiana ao vetor observado $\mathbf{y} \in \mathbb{R}^n$ é mínima.
* **Projeção ortogonal:** geometricamente, o ponto de um subespaço mais próximo de um vetor $\mathbf{y}$ é a sua **projeção ortogonal** sobre esse subespaço — exatamente o que a matriz $\mathbf{H}$ calcula ($\hat{\mathbf{y}} = \mathbf{H}\mathbf{y}$).
* **Ortogonalidade dos resíduos:** a condição de primeira ordem $\mathbf{X}^T(\mathbf{y} - \hat{\mathbf{y}}) = \mathbf{0}$ diz diretamente que o vetor de resíduos $\mathbf{e} = \mathbf{y} - \hat{\mathbf{y}}$ é **perpendicular (ortogonal)** a todas as colunas de $\mathbf{X}$ e, por conseguinte, ortogonal a $\hat{\mathbf{y}}$ ($\hat{\mathbf{y}}^T \mathbf{e} = 0$).
* **Sentido geométrico da idempotência ($\mathbf{H}^2 = \mathbf{H}$):** se projetarmos um vetor que **já está** dentro do subespaço $\text{Col}(\mathbf{X})$, ele não se move: $\mathbf{H}\hat{\mathbf{y}} = \mathbf{H}(\mathbf{H}\mathbf{y}) = \mathbf{H}\mathbf{y} = \hat{\mathbf{y}}$.

---

## Teorema de Gauss-Markov (Propriedade BLUE)

O estimador de mínimos quadrados $\hat{\boldsymbol{\beta}} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$ não é apenas geometricamente intuitivo — ele possui uma propriedade estatística de otimalidade muito forte, formalizada pelo **Teorema de Gauss-Markov**.

### 1. Enunciado e Hipóteses

> **Teorema de Gauss-Markov:** Sob as hipóteses do modelo linear $\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\varepsilon}$ com $\mathbf{X}$ de posto cheio, $\mathbb{E}[\boldsymbol{\varepsilon}] = \mathbf{0}$ e $\mathbb{V}[\boldsymbol{\varepsilon}] = \sigma^2 \mathbf{I}$ (erros não correlacionados e com variância constante $\sigma^2$), entre todos os estimadores **lineares** e **não enviesados** (não viesados), o estimador de mínimos quadrados $\hat{\boldsymbol{\beta}} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$ é o que possui **menor variância**.
>
> Formalmente, para qualquer vetor constante $\mathbf{c}$ (com a mesma dimensão de $\boldsymbol{\beta}$, isto é, $\mathbf{c} \in \mathbb{R}^{p \times 1}$ se $p$ designar o número total de parâmetros, ou $\mathbf{c} \in \mathbb{R}^{(p+1)\times 1}$ quando se conta separadamente o intercepto) e para qualquer estimador linear $\tilde{\boldsymbol{\beta}} = \mathbf{A}\mathbf{y}$ tal que $\mathbb{E}[\tilde{\boldsymbol{\beta}}] = \boldsymbol{\beta}$:
>
> $$
> \mathbb{V}[\mathbf{c}^T \hat{\boldsymbol{\beta}}] \le \mathbb{V}[\mathbf{c}^T \tilde{\boldsymbol{\beta}}]
> $$

Por esta razão, diz-se que $\hat{\boldsymbol{\beta}}$ é **BLUE** (*Best Linear Unbiased Estimator* — Melhor Estimador Linear Não Enviesado):
* **Linear:** escreve-se na forma $\tilde{\boldsymbol{\beta}} = \mathbf{A}\mathbf{y}$ para alguma matriz constante $\mathbf{A}$ (no caso de OLS, $\mathbf{A}_{\text{OLS}} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T$).
* **Não enviesado (*Unbiased*):** $\mathbb{E}[\tilde{\boldsymbol{\beta}}] = \boldsymbol{\beta}$ para qualquer valor verdadeiro de $\boldsymbol{\beta}$.
* **Melhor (*Best*):** tem a menor variância possível dentro desta classe de estimadores.

> **Nota importante sobre a Normalidade:** o Teorema de Gauss-Markov **não exige** que os erros $\boldsymbol{\varepsilon}$ sigam uma distribuição Normal. Basta que tenham média zero, variância constante e covariância nula entre observações ($\mathbb{V}[\boldsymbol{\varepsilon}] = \sigma^2 \mathbf{I}$).

#### Porque usamos o vetor arbitrário $\mathbf{c}$ na desigualdade?
Como $\hat{\boldsymbol{\beta}}$ e $\tilde{\boldsymbol{\beta}}$ são vetores, as suas variâncias são matrizes de covariância. Ao projetar com um escalar $\mathbf{c}^T \hat{\boldsymbol{\beta}}$, transformamos a comparação numa desigualdade entre números reais que vale simultaneamente para **qualquer combinação linear** dos parâmetros:
* Escolhendo $\mathbf{c} = \mathbf{e}_j$ (vetor com $1$ na posição $j$ e $0$ nas restantes), obtemos $\mathbb{V}[\hat{\beta} _ j] \le \mathbb{V}[\tilde{\beta} _ j]$ para cada coeficiente individual.
* Escolhendo $\mathbf{c} = \mathbf{x}_0$ (um novo ponto de entrada), obtemos que a previsão linear $\mathbf{x}_0^T \hat{\boldsymbol{\beta}}$ também tem variância mínima.
* Matricialmente, a desigualdade equivale a dizer que a diferença $\mathbb{V}[\tilde{\boldsymbol{\beta}}] - \mathbb{V}[\hat{\boldsymbol{\beta}}]$ é **positiva semidefinida**.

---

### 2. Demonstração Passo a Passo

#### Passo 1: Escrever qualquer estimador linear como uma perturbação de $\hat{\boldsymbol{\beta}}$

Seja $\tilde{\boldsymbol{\beta}} = \mathbf{A}\mathbf{y}$ um estimador linear e não enviesado arbitrário de $\boldsymbol{\beta}$. Sem perda de generalidade, definimos a matriz diferença:

$$
\mathbf{D} = \mathbf{A} - (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T
$$

de modo que $\mathbf{A} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T + \mathbf{D}$ e, portanto:

$$
\tilde{\boldsymbol{\beta}} = \Big((\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T + \mathbf{D}\Big)\mathbf{y}
$$

#### Passo 2: Usar a condição de não enviesamento para provar que $\mathbf{D}\mathbf{X} = \mathbf{0}$

Aplicando o operador esperança (usando a sua linearidade e o facto de $\mathbb{E}[\mathbf{y}] = \mathbb{E}[\mathbf{X}\boldsymbol{\beta} + \boldsymbol{\varepsilon}] = \mathbf{X}\boldsymbol{\beta} + \mathbf{0} = \mathbf{X}\boldsymbol{\beta}$):

$$
\begin{aligned}
\mathbb{E}[\tilde{\boldsymbol{\beta}}] &= \mathbb{E}\Big[\big((\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T + \mathbf{D}\big)\mathbf{y}\Big] \\
&= \big((\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T + \mathbf{D}\big)\,\mathbb{E}[\mathbf{X}\boldsymbol{\beta} + \boldsymbol{\varepsilon}] \\
&= \big((\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T + \mathbf{D}\big)\mathbf{X}\boldsymbol{\beta} \\
&= \underbrace{(\mathbf{X}^T\mathbf{X})^{-1}(\mathbf{X}^T\mathbf{X})}_{\mathbf{I}}\boldsymbol{\beta} + \mathbf{D}\mathbf{X}\boldsymbol{\beta} \\
&= \boldsymbol{\beta} + \mathbf{D}\mathbf{X}\boldsymbol{\beta}
\end{aligned}
$$

Como exigimos que $\tilde{\boldsymbol{\beta}}$ seja não enviesado ($\mathbb{E}[\tilde{\boldsymbol{\beta}}] = \boldsymbol{\beta}$) para **todo e qualquer** vetor $\boldsymbol{\beta}$:

$$
\boldsymbol{\beta} = \boldsymbol{\beta} + \mathbf{D}\mathbf{X}\boldsymbol{\beta} \implies \mathbf{D}\mathbf{X}\boldsymbol{\beta} = \mathbf{0}, \quad \forall \boldsymbol{\beta}
$$

A única matriz que anula todos os vetores do espaço é a matriz nula. Logo:

$$
\mathbf{D}\mathbf{X} = \mathbf{0}
$$

*(Consequentemente, tomando a transposta, também vale $\mathbf{X}^T\mathbf{D}^T = \mathbf{0}$.)*

#### Passo 3: Enunciar a fórmula da variância de uma transformação linear e calcular $\mathbb{V}[\mathbf{c}^T \hat{\boldsymbol{\beta}}]$

Para qualquer vetor aleatório $\mathbf{y}$ e qualquer matriz (ou vetor linha) constante $\mathbf{M}$, vale a propriedade:

$$
\mathbb{V}[\mathbf{M}\mathbf{y}] = \mathbf{M}\,\mathbb{V}[\mathbf{y}]\,\mathbf{M}^T
$$

Como $\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\varepsilon}$ e $\mathbf{X}\boldsymbol{\beta}$ é constante, temos $\mathbb{V}[\mathbf{y}] = \mathbb{V}[\boldsymbol{\varepsilon}] = \sigma^2 \mathbf{I}$.

Calculando primeiro a variância do estimador OLS $\hat{\boldsymbol{\beta}} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$:

$$
\begin{aligned}
\mathbb{V}[\hat{\boldsymbol{\beta}}] &= (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T (\sigma^2 \mathbf{I})\Big((\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\Big)^T \\
&= \sigma^2 (\mathbf{X}^T\mathbf{X})^{-1}\underbrace{\mathbf{X}^T\mathbf{X}(\mathbf{X}^T\mathbf{X})^{-1}}_{\mathbf{I}} \\
&= \sigma^2 (\mathbf{X}^T\mathbf{X})^{-1}
\end{aligned}
$$

Logo, para qualquer vetor $\mathbf{c}$:

$$
\mathbb{V}[\mathbf{c}^T \hat{\boldsymbol{\beta}}] = \mathbf{c}^T\,\mathbb{V}[\hat{\boldsymbol{\beta}}]\,\mathbf{c} = \sigma^2 \mathbf{c}^T (\mathbf{X}^T\mathbf{X})^{-1} \mathbf{c}
$$

#### Passo 4: Calcular $\mathbb{V}[\mathbf{c}^T \tilde{\boldsymbol{\beta}}]$ e decompor os termos

Aplicando a mesma fórmula com $\mathbf{M} = \mathbf{c}^T\big((\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T + \mathbf{D}\big)$ e $\mathbb{V}[\mathbf{y}] = \sigma^2 \mathbf{I}$:

$$
\mathbb{V}[\mathbf{c}^T \tilde{\boldsymbol{\beta}}] = \mathbf{c}^T \big((\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T + \mathbf{D}\big)\,\mathbb{V}[\mathbf{y}]\,\big((\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T + \mathbf{D}\big)^T \mathbf{c}
$$

Substituindo $\mathbb{V}[\mathbf{y}] = \sigma^2 \mathbf{I}$ e usando $\Big((\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T + \mathbf{D}\Big)^T = \mathbf{X}(\mathbf{X}^T\mathbf{X})^{-1} + \mathbf{D}^T$:

$$
\mathbb{V}[\mathbf{c}^T \tilde{\boldsymbol{\beta}}] = \sigma^2 \mathbf{c}^T \big((\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T + \mathbf{D}\big)\big(\mathbf{X}(\mathbf{X}^T\mathbf{X})^{-1} + \mathbf{D}^T\big)\mathbf{c}
$$

Expandindo o produto dos dois parênteses em quatro parcelas:

$$
\begin{aligned}
\mathbb{V}[\mathbf{c}^T \tilde{\boldsymbol{\beta}}] &= \underbrace{\sigma^2 \mathbf{c}^T (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{X}(\mathbf{X}^T\mathbf{X})^{-1}\mathbf{c}}_{\text{Parcela 1}} \\
&\quad + \underbrace{\sigma^2 \mathbf{c}^T (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{D}^T\mathbf{c}}_{\text{Parcela 2}} + \underbrace{\sigma^2 \mathbf{c}^T \mathbf{D}\mathbf{X}(\mathbf{X}^T\mathbf{X})^{-1}\mathbf{c}}_{\text{Parcela 3}} \\
&\quad + \underbrace{\sigma^2 \mathbf{c}^T \mathbf{D}\mathbf{D}^T\mathbf{c}}_{\text{Parcela 4}}
\end{aligned}
$$

Analisando cada parcela individualmente:
1. **Parcela 1:** simplifica-se para $\sigma^2 \mathbf{c}^T (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{c} = \mathbb{V}[\mathbf{c}^T \hat{\boldsymbol{\beta}}]$.
2. **Parcelas 2 e 3 (termos cruzados):** como a Parcela 2 é um escalar, coincide com a sua transposta:

   $$
   \big(\sigma^2 \mathbf{c}^T (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{D}^T\mathbf{c}\big)^T = \sigma^2 \mathbf{c}^T \mathbf{D}\mathbf{X}(\mathbf{X}^T\mathbf{X})^{-1}\mathbf{c}
   $$

   que é idêntica à Parcela 3. Somando ambas, obtemos:

   $$
   2\sigma^2 \mathbf{c}^T \underbrace{\mathbf{D}\mathbf{X}}_{\mathbf{0}}(\mathbf{X}^T\mathbf{X})^{-1}\mathbf{c} = 0
   $$

   Os termos cruzados **anulam-se exatamente** graças à condição de não enviesamento $\mathbf{D}\mathbf{X} = \mathbf{0}$.
3. **Parcela 4:** reorganizando como um produto interno de um vetor por si próprio, usando $(\mathbf{D}^T\mathbf{c})^T = \mathbf{c}^T\mathbf{D}$:

   $$
   \sigma^2 \mathbf{c}^T \mathbf{D}\mathbf{D}^T\mathbf{c} = \sigma^2 (\mathbf{D}^T\mathbf{c})^T (\mathbf{D}^T\mathbf{c})
   $$

   Definindo o vetor auxiliar $\tilde{\mathbf{c}} = \sigma\,\mathbf{D}^T\mathbf{c} \in \mathbb{R}^n$, esta parcela reduz-se à soma dos quadrados das suas entradas:

   $$
   \tilde{\mathbf{c}}^T \tilde{\mathbf{c}} = \|\tilde{\mathbf{c}}\|_2^2 = \sum_{i=1}^{n} \tilde{c}_i^2 \ge 0
   $$

#### Passo 5: Conclusão

Reunindo todas as parcelas:

$$
\mathbb{V}[\mathbf{c}^T \tilde{\boldsymbol{\beta}}] = \mathbb{V}[\mathbf{c}^T \hat{\boldsymbol{\beta}}] + \tilde{\mathbf{c}}^T \tilde{\mathbf{c}} \ge \mathbb{V}[\mathbf{c}^T \hat{\boldsymbol{\beta}}]
$$

Como $\tilde{\mathbf{c}}^T \tilde{\mathbf{c}} \ge 0$, qualquer desvio $\mathbf{D} \neq \mathbf{0}$ em relação ao estimador de mínimos quadrados apenas acrescenta variância (ou, no mínimo, mantém-na igual). Portanto, $\hat{\boldsymbol{\beta}} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$ é o **BLUE** de $\boldsymbol{\beta}$. $\blacksquare$

---

## Regressão Linear Múltipla: Inferência Estatística

Na regressão linear múltipla $\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\varepsilon}$ (com $\mathbf{X} \in \mathbb{R}^{n \times (p+1)}$ de posto cheio, incluindo a coluna de $1$s do intercepto), já demonstrámos que o estimador de mínimos quadrados $\hat{\boldsymbol{\beta}} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$ satisfaz:

$$
\mathbb{E}[\hat{\boldsymbol{\beta}}] = \boldsymbol{\beta} \qquad \text{e} \qquad \mathbb{V}[\hat{\boldsymbol{\beta}}] = \sigma^2 (\mathbf{X}^T\mathbf{X})^{-1}
$$

Para construir intervalos de confiança e testes de hipóteses, precisamos agora de determinar as distribuições exatas de $\hat{\boldsymbol{\beta}}$ e do estimador da variância $\hat{\sigma}^2$.

---

### 1. Distribuição de $\hat{\boldsymbol{\beta}}$, de $\hat{\beta}_j$ e Estimador de $\sigma^2$

#### Hipótese de Normalidade dos erros

Assumimos que os erros seguem uma distribuição Normal independente e identicamente distribuída:

$$
\varepsilon_i \stackrel{\text{iid}}{\sim} N(0, \sigma^2) \iff \boldsymbol{\varepsilon} \sim N(\mathbf{0},\; \sigma^2 \mathbf{I}_n)
$$

Como $\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\varepsilon}$, resulta imediatamente que $\mathbf{y} \sim N(\mathbf{X}\boldsymbol{\beta},\; \sigma^2 \mathbf{I}_n)$.

#### Fórmula da transformação linear de uma Normal Multivariada

> **Propriedade:** Se $\mathbf{y} \sim N(\boldsymbol{\mu},\; \boldsymbol{\Sigma})$ e $\mathbf{A}$ é uma matriz constante, então $\mathbf{A}\mathbf{y} \sim N(\mathbf{A}\boldsymbol{\mu},\; \mathbf{A}\boldsymbol{\Sigma}\mathbf{A}^T)$.

Aplicando esta propriedade a $\hat{\boldsymbol{\beta}} = \mathbf{A}\mathbf{y}$ com $\mathbf{A} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T$, obtemos a distribuição conjunta de $\hat{\boldsymbol{\beta}}$:

$$
\hat{\boldsymbol{\beta}} \sim N\Big(\boldsymbol{\beta},\; \sigma^2 (\mathbf{X}^T\mathbf{X})^{-1}\Big)
$$

#### Distribuição marginal de um coeficiente individual $\hat{\beta}_j$

Para isolar a $j$-ésima coordenada $\hat{\beta}_j$ do vetor $\hat{\boldsymbol{\beta}}$, multiplicamo-lo à esquerda pelo $j$-ésimo vetor da base canónica $\mathbf{e}_j \in \mathbb{R}^{p+1}$ (vetor com $1$ na posição correspondente a $\beta_j$ e $0$ nas restantes):

$$
\hat{\beta}_j = \mathbf{e}_j^T \hat{\boldsymbol{\beta}}
$$

Sendo uma combinação linear de um vetor Normal multivariado, $\hat{\beta}_j$ é uma variável aleatória Normal univariada com:

* **Média:**

  $$
  \mathbb{E}[\hat{\beta}_j] = \mathbf{e}_j^T \mathbb{E}[\hat{\boldsymbol{\beta}}] = \mathbf{e}_j^T \boldsymbol{\beta} = \beta_j
  $$

* **Variância:**

  $$
  \mathbb{V}[\hat{\beta}_j] = \mathbf{e}_j^T \mathbb{V}[\hat{\boldsymbol{\beta}}]\,\mathbf{e}_j = \mathbf{e}_j^T \Big(\sigma^2 (\mathbf{X}^T\mathbf{X})^{-1}\Big)\mathbf{e}_j = \sigma^2 \Big[(\mathbf{X}^T\mathbf{X})^{-1}\Big]_{jj}
  $$

onde $[(\mathbf{X}^T\mathbf{X})^{-1}]_{jj}$ denota o elemento na linha $j$ e coluna $j$ (ou seja, na diagonal principal) da matriz $(\mathbf{X}^T\mathbf{X})^{-1}$. Logo:

$$
\hat{\beta}_j \sim N\Big(\beta_j,\; \sigma^2 [(\mathbf{X}^T\mathbf{X})^{-1}]_{jj}\Big)
$$

#### Estimação de $\sigma^2$

Como a variância verdadeira $\sigma^2$ é desconhecida, estimamo-la a partir do vetor de resíduos $\hat{\boldsymbol{\varepsilon}} = \mathbf{y} - \hat{\mathbf{y}} = \mathbf{y} - \mathbf{X}\hat{\boldsymbol{\beta}}$:

$$
\hat{\sigma}^2 = \frac{1}{n - (p + 1)} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 = \frac{1}{n - (p + 1)}\,\hat{\boldsymbol{\varepsilon}}^T \hat{\boldsymbol{\varepsilon}}
$$

* **Graus de liberdade:** dividimos por $n - (p + 1)$ porque foram estimados $p + 1$ parâmetros ($\beta _ 0, \beta _ 1, \dots, \beta _ p$), o que impõe $p + 1$ restrições ortogonais aos resíduos ($\mathbf{X}^T \hat{\boldsymbol{\varepsilon}} = \mathbf{0}$).

Se conseguirmos demonstrar que:
1. $(n - (p + 1))\dfrac{\hat{\sigma}^2}{\sigma^2} \sim \chi^2 _ {n-(p+1)}$ *(nota: no diapositivo original aparece uma gralha tipográfica com $\frac{1}{n-(p+1)}\frac{\hat{\sigma}^2}{\sigma^2}$, mas o fator correto a multiplicar é $n-(p+1)$, tal como se prova imediatamente a seguir)*, e
2. $\hat{\boldsymbol{\beta}}$ e $\hat{\sigma}^2$ são **independentes**,

então recuperamos diretamente o teste $t$ para testar $H _ 0 : \beta _ j = 0$ na regressão linear múltipla.

---

### 2. Demonstração da Distribuição de $\hat{\sigma}^2$ (via Decomposição Espectral)

#### Passo 1: Escrever o vetor de resíduos $\hat{\boldsymbol{\varepsilon}}$ apenas em função dos erros $\boldsymbol{\varepsilon}$

Usando $\hat{\mathbf{y}} = \mathbf{X}\hat{\boldsymbol{\beta}} = \mathbf{H}\mathbf{y}$, em que $\mathbf{H} = \mathbf{X}(\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T$:

$$
\hat{\boldsymbol{\varepsilon}} = \mathbf{y} - \mathbf{X}\hat{\boldsymbol{\beta}} = \mathbf{y} - \mathbf{H}\mathbf{y} = (\mathbf{I} - \mathbf{H})\mathbf{y} = (\mathbf{I} - \mathbf{H})(\mathbf{X}\boldsymbol{\beta} + \boldsymbol{\varepsilon})
$$

Verificamos o produto $\mathbf{H}\mathbf{X}$:

$$
\mathbf{H}\mathbf{X} = \mathbf{X}(\mathbf{X}^T\mathbf{X})^{-1}(\mathbf{X}^T\mathbf{X}) = \mathbf{X}\mathbf{I} = \mathbf{X}
$$

Logo, $(\mathbf{I} - \mathbf{H})\mathbf{X}\boldsymbol{\beta} = \mathbf{X}\boldsymbol{\beta} - \mathbf{H}\mathbf{X}\boldsymbol{\beta} = \mathbf{X}\boldsymbol{\beta} - \mathbf{X}\boldsymbol{\beta} = \mathbf{0}$, donde resulta:

$$
\hat{\boldsymbol{\varepsilon}} = (\mathbf{I} - \mathbf{H})\boldsymbol{\varepsilon}
$$

*(Geometricamente, $\mathbf{I} - \mathbf{H}$ projeta no complemento ortogonal de $\text{Col}(\mathbf{X})$, anulando qualquer vetor pertencente a $\text{Col}(\mathbf{X})$.)*

#### Passo 2: Propriedades da matriz $\mathbf{I} - \mathbf{H}$

Como $\mathbf{H}$ é simétrica ($\mathbf{H}^T = \mathbf{H}$) e idempotente ($\mathbf{H}^2 = \mathbf{H}$), a matriz $\mathbf{I} - \mathbf{H}$ herda exatamente as mesmas propriedades:
1. **Simetria:** $(\mathbf{I} - \mathbf{H})^T = \mathbf{I}^T - \mathbf{H}^T = \mathbf{I} - \mathbf{H}$.
2. **Idempotência:** $(\mathbf{I} - \mathbf{H})^2 = \mathbf{I} - 2\mathbf{H} + \mathbf{H}^2 = \mathbf{I} - 2\mathbf{H} + \mathbf{H} = \mathbf{I} - \mathbf{H}$.

Portanto, a soma dos quadrados dos resíduos simplifica-se para uma forma quadrática em $\boldsymbol{\varepsilon}$:

$$
\big(n - (p + 1)\big)\hat{\sigma}^2 = \hat{\boldsymbol{\varepsilon}}^T \hat{\boldsymbol{\varepsilon}} = \boldsymbol{\varepsilon}^T (\mathbf{I} - \mathbf{H})^T (\mathbf{I} - \mathbf{H})\boldsymbol{\varepsilon} = \boldsymbol{\varepsilon}^T (\mathbf{I} - \mathbf{H})\boldsymbol{\varepsilon}
$$

#### Passo 3: Decomposição espectral e valores próprios em $\{0, 1\}$

Pelo **Teorema Espectral**, como $\mathbf{I} - \mathbf{H}$ é uma matriz real e simétrica, admite uma decomposição ortogonal:

$$
\mathbf{I} - \mathbf{H} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^T
$$

onde:
* $\mathbf{Q} \in \mathbb{R}^{n \times n}$ é uma **matriz ortogonal** ($\mathbf{Q}^T\mathbf{Q} = \mathbf{Q}\mathbf{Q}^T = \mathbf{I}_n$), cujas colunas são vetores próprios ortonormados;
* $\boldsymbol{\Lambda} = \text{diag}(\lambda _ 1, \dots, \lambda _ n)$ é a matriz diagonal dos valores próprios reais de $\mathbf{I} - \mathbf{H}$.

**Por que razão todos os valores próprios $\lambda_i$ são $0$ ou $1$?**
Se $\mathbf{v} \neq \mathbf{0}$ é um vetor próprio associado a $\lambda$, então $(\mathbf{I} - \mathbf{H})\mathbf{v} = \lambda \mathbf{v}$. Aplicando $\mathbf{I} - \mathbf{H}$ novamente e usando a idempotência $(\mathbf{I} - \mathbf{H})^2 = \mathbf{I} - \mathbf{H}$:

$$
\lambda \mathbf{v} = (\mathbf{I} - \mathbf{H})\mathbf{v} = (\mathbf{I} - \mathbf{H})^2 \mathbf{v} = (\mathbf{I} - \mathbf{H})(\lambda \mathbf{v}) = \lambda^2 \mathbf{v}
$$

Logo $(\lambda^2 - \lambda)\mathbf{v} = \mathbf{0}$. Como $\mathbf{v} \neq \mathbf{0}$, tem de ser $\lambda(\lambda - 1) = 0 \implies \lambda_i \in \{0, 1\}$ para todo o $i = 1, \dots, n$.

#### Passo 4: Invariância ortogonal da Normal e obtenção da $\chi^2_{n-(p+1)}$

Substituindo $\mathbf{I} - \mathbf{H} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^T$ na forma quadrática:

$$
\big(n - (p + 1)\big)\hat{\sigma}^2 = \boldsymbol{\varepsilon}^T \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^T \boldsymbol{\varepsilon} = (\mathbf{Q}^T \boldsymbol{\varepsilon})^T \boldsymbol{\Lambda} (\mathbf{Q}^T \boldsymbol{\varepsilon})
$$

Definindo $\mathbf{u} = \mathbf{Q}^T \boldsymbol{\varepsilon}$, analisamos a sua distribuição:
* $\mathbf{u}$ é uma transformação linear do vetor Normal $\boldsymbol{\varepsilon} \sim N(\mathbf{0}, \sigma^2 \mathbf{I}_n)$, pelo que é Normal;
* $\mathbb{E}[\mathbf{u}] = \mathbf{Q}^T \mathbf{0} = \mathbf{0}$;
* $\mathbb{V}[\mathbf{u}] = \mathbf{Q}^T (\sigma^2 \mathbf{I}_n)\mathbf{Q} = \sigma^2 \mathbf{Q}^T\mathbf{Q} = \sigma^2 \mathbf{I}_n$.

Isto significa que $\mathbf{Q}^T \boldsymbol{\varepsilon}$ tem **exatamente a mesma distribuição** que $\boldsymbol{\varepsilon}$ (escreve-se $\mathbf{Q}^T \boldsymbol{\varepsilon} \stackrel{d}{=} \boldsymbol{\varepsilon}$). Assim:

$$
(\mathbf{Q}^T \boldsymbol{\varepsilon})^T \boldsymbol{\Lambda} (\mathbf{Q}^T \boldsymbol{\varepsilon}) = \sum_{i=1}^{n} \lambda_i u_i^2 \stackrel{d}{=} \sum_{i=1}^{n} \lambda_i \varepsilon_i^2 = \sigma^2 \sum_{i=1}^{n} \lambda_i \left(\frac{\varepsilon_i}{\sigma}\right)^2
$$

Como $\frac{\varepsilon_i}{\sigma} \stackrel{\text{iid}}{\sim} N(0, 1)$ e cada $\lambda_i$ vale $0$ ou $1$, o somatório mantém exatamente $\sum _ {i=1}^{n} \lambda _ i$ quadrados de Normais padrão independentes! Por definição da distribuição Qui-Quadrado:

$$
\big(n - (p + 1)\big)\hat{\sigma}^2 \sim \sigma^2 \cdot \chi^2_{\sum_{i=1}^{n} \lambda_i}
$$

#### Passo 5: Contar o número de valores próprios iguais a $1$ através do traço

A soma dos valores próprios de uma matriz é igual ao seu **traço** ($\text{tr}$ — soma dos elementos da diagonal principal). Usando a linearidade do traço e a propriedade cíclica $\text{tr}(\mathbf{A}\mathbf{B}) = \text{tr}(\mathbf{B}\mathbf{A})$:

$$
\text{tr}(\mathbf{H}) = \text{tr}\Big(\mathbf{X}(\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\Big) = \text{tr}\Big((\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{X}\Big) = \text{tr}(\mathbf{I}_{p+1}) = p + 1
$$

Logo:

$$
\sum_{i=1}^{n} \lambda_i = \text{tr}(\mathbf{I}_n - \mathbf{H}) = \text{tr}(\mathbf{I}_n) - \text{tr}(\mathbf{H}) = n - (p + 1)
$$

Concluímos finalmente que:

$$
\big(n - (p + 1)\big)\hat{\sigma}^2 \sim \sigma^2 \cdot \chi^2_{n-(p+1)} \iff \big(n - (p + 1)\big)\frac{\hat{\sigma}^2}{\sigma^2} \sim \chi^2_{n-(p+1)}
$$

---

### 3. Demonstração da Independência entre $\hat{\boldsymbol{\beta}}$ e $\hat{\boldsymbol{\varepsilon}}$ (e $\hat{\sigma}^2$)

Para aplicar a definição da distribuição $t$, precisamos de garantir que $\hat{\boldsymbol{\beta}}$ e $\hat{\sigma}^2$ são independentes. Como $\hat{\sigma}^2 = \frac{1}{n-(p+1)}\hat{\boldsymbol{\varepsilon}}^T\hat{\boldsymbol{\varepsilon}}$ é uma função determinística de $\hat{\boldsymbol{\varepsilon}}$, **basta provar que $\hat{\boldsymbol{\beta}}$ e $\hat{\boldsymbol{\varepsilon}}$ são independentes**.

> **Propriedade fundamental da Normal Multivariada:** se dois vetores aleatórios têm uma distribuição **conjuntamente Normal**, então eles são independentes se, e somente se, a sua matriz de covariância cruzada for nula ($\text{Cov}(\mathbf{U}, \mathbf{V}) = \mathbf{0}$).

Empilhamos os dois vetores num único vetor obtido por uma transformação linear de $\mathbf{y}$:

$$
\begin{bmatrix} \hat{\boldsymbol{\beta}} \\ \hat{\boldsymbol{\varepsilon}} \end{bmatrix} = \begin{bmatrix} (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T \\ \mathbf{I} - \mathbf{H} \end{bmatrix} \mathbf{y}
$$

Como $\mathbf{y}$ é Normal multivariada, o vetor empilhado é **conjuntamente Normal multivariado**. Calculamos agora a sua matriz de covariância usando $\mathbb{V}[\mathbf{M}\mathbf{y}] = \mathbf{M}\,\mathbb{V}[\mathbf{y}]\,\mathbf{M}^T$ e $\mathbb{V}[\mathbf{y}] = \sigma^2 \mathbf{I}$:

$$
\begin{aligned}
\mathbb{V}\begin{bmatrix} \hat{\boldsymbol{\beta}} \\ \hat{\boldsymbol{\varepsilon}} \end{bmatrix} &= \begin{bmatrix} (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T \\ \mathbf{I} - \mathbf{H} \end{bmatrix} (\sigma^2 \mathbf{I}) \begin{bmatrix} \mathbf{X}(\mathbf{X}^T\mathbf{X})^{-1} & \mathbf{I} - \mathbf{H} \end{bmatrix} \\
&= \sigma^2 \begin{bmatrix} (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{X}(\mathbf{X}^T\mathbf{X})^{-1} & (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T(\mathbf{I} - \mathbf{H}) \\ (\mathbf{I} - \mathbf{H})\mathbf{X}(\mathbf{X}^T\mathbf{X})^{-1} & (\mathbf{I} - \mathbf{H})(\mathbf{I} - \mathbf{H}) \end{bmatrix}
\end{aligned}
$$

Analisando os quatro blocos:
* **Bloco $(1, 1)$:** $(\mathbf{X}^T\mathbf{X})^{-1}\underbrace{\mathbf{X}^T\mathbf{X}(\mathbf{X}^T\mathbf{X})^{-1}}_{\mathbf{I}} = (\mathbf{X}^T\mathbf{X})^{-1}$.
* **Bloco $(2, 2)$:** $(\mathbf{I} - \mathbf{H})^2 = \mathbf{I} - \mathbf{H}$ (por idempotência).
* **Bloco $(1, 2)$ (covariância cruzada):** notemos primeiro que

  $$
  (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{H} = (\mathbf{X}^T\mathbf{X})^{-1}\underbrace{\mathbf{X}^T\mathbf{X}(\mathbf{X}^T\mathbf{X})^{-1}}_{\mathbf{I}}\mathbf{X}^T = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T
  $$

  Logo:

  $$
  (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T(\mathbf{I} - \mathbf{H}) = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T - (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{H} = \mathbf{0}
  $$

* **Bloco $(2, 1)$:** é a transposta do bloco $(1, 2)$, portanto também é $\mathbf{0}$.

Obtemos assim uma matriz diagonal por blocos:

$$
\mathbb{V}\begin{bmatrix} \hat{\boldsymbol{\beta}} \\ \hat{\boldsymbol{\varepsilon}} \end{bmatrix} = \sigma^2 \begin{bmatrix} (\mathbf{X}^T\mathbf{X})^{-1} & \mathbf{0} \\ \mathbf{0} & \mathbf{I} - \mathbf{H} \end{bmatrix}
$$

Como $\text{Cov}(\hat{\boldsymbol{\beta}}, \hat{\boldsymbol{\varepsilon}}) = \mathbf{0}$ e os vetores são conjuntamente Normais, concluímos que **$\hat{\boldsymbol{\beta}}$ é independente de $\hat{\boldsymbol{\varepsilon}}$** e, por conseguinte, **independente de $\hat{\sigma}^2$**. *(Este resultado também demonstra formalmente o facto deixado por provar na regressão linear simples, que corresponde ao caso particular $p = 1$.)*

---

## Regressão Linear Múltipla: Testes de Hipóteses

### 1. Teste $t$ Individual ($H _ 0 : \beta _ j = 0$)

Para testar se a $j$-ésima variável explicativa $X_j$ tem efeito linear significativo sobre $Y$ (mantendo as restantes variáveis no modelo):

$$
H_0 : \beta_j = 0 \qquad \text{vs.} \qquad H_A : \beta_j \neq 0
$$

Substituindo $\sigma^2$ por $\hat{\sigma}^2$ no erro padrão de $\hat{\beta}_j$, definimos a estatística $t^{(j)}$:

$$
t^{(j)} = \frac{\hat{\beta}_j}{\sqrt{\hat{\sigma}^2 [(\mathbf{X}^T\mathbf{X})^{-1}]_{jj}}}
$$

Dividindo o numerador e o denominador por $\sigma$ e multiplicando e dividindo dentro da raiz do denominador por $n - (p + 1)$:

$$
t^{(j)} = \frac{\dfrac{\hat{\beta}_j - 0}{\sqrt{\sigma^2 [(\mathbf{X}^T\mathbf{X})^{-1}]_{jj}}}}{\sqrt{\dfrac{\big(n - (p + 1)\big)\hat{\sigma}^2}{\big(n - (p + 1)\big)\sigma^2}}} = \frac{Z}{\sqrt{\dfrac{K}{n - (p + 1)}}} \stackrel{H_0}{\sim} t_{n-(p+1)}
$$

onde, sob $H_0$:
* $Z \sim N(0, 1)$,
* $K = (n - (p + 1))\dfrac{\hat{\sigma}^2}{\sigma^2} \sim \chi^2_{n-(p+1)}$,
* $Z$ e $K$ são **independentes** (pela Secção 3 acima).

Assim, para o teste bilateral, rejeitamos $H_0$ se o $p$-valor $\mathbb{P}[|T| \ge |t_{\text{obs}}^{(j)}|]$ (com $T \sim t_{n-(p+1)}$) for inferior ao nível de significância $\alpha$.

---

### 2. Teste $F$ Conjunto ($H _ 0 : \beta _ {k+1} = \beta _ {k+2} = \dots = \beta _ p = 0$)

#### Por que razão não basta olhar para os testes $t$ individuais?

Quando queremos testar simultaneamente se um grupo de $p - k$ variáveis explicativas é relevante (por exemplo, $k = 0$ para testar se **alguma** das $p$ variáveis explica $Y$):
1. **Problema de múltiplos testes:** se realizarmos muitos testes $t$ individuais ao nível de $5\%$, mesmo que todos os verdadeiros coeficientes sejam zero, a probabilidade de pelo menos um deles apresentar um falso positivo ($p$-valor $< 0.05$) por mero acaso cresce rapidamente com $p$.
2. **Colinearidade entre variáveis:** duas variáveis correlacionadas podem ser conjuntamente muito importantes para prever $Y$, mas apresentar testes $t$ individuais não significativos quando avaliadas separadamente.

#### A Estatística $F^{(k)}$

Comparamos dois modelos encaixados:
* **Modelo completo:** utiliza todas as $p$ variáveis explicativas ($p + 1$ parâmetros), produzindo previsões $\hat{y}_i$ e soma dos quadrados dos resíduos $\text{RSS} = \sum _ {i=1}^{n}(y _ i - \hat{y} _ i)^2$.
* **Modelo reduzido (sob $H_0$):** impõe $\beta _ {k+1} = \dots = \beta _ p = 0$ (mantendo apenas os primeiros $k + 1$ parâmetros: $\beta _ 0, \beta _ 1, \dots, \beta _ k$), produzindo previsões $\hat{y}_i^{(k)}$ e soma dos quadrados dos resíduos $\text{RSS} _ 0 = \sum _ {i=1}^{n}(y _ i - \hat{y} _ i^{(k)})^2$.

A estatística do teste $F$ é definida por:

$$
F^{(k)} = \frac{\left(\sum_{i=1}^{n}(y_i - \hat{y}_i^{(k)})^2 - \sum_{i=1}^{n}(y_i - \hat{y}_i)^2\right) / (p - k)}{\sum_{i=1}^{n}(y_i - \hat{y}_i)^2 / \big(n - (p + 1)\big)} = \frac{(\text{RSS}_0 - \text{RSS}) / (p - k)}{\text{RSS} / \big(n - (p + 1)\big)} \stackrel{H_0}{\sim} F_{p-k,\; n-(p+1)}
$$

* **Intuição da fórmula:**
  * O **numerador** mede a redução média no erro quadrático por cada uma das $p - k$ variáveis adicionadas ao passar do modelo reduzido para o modelo completo.
  * O **denominador** é exatamente $\hat{\sigma}^2$, a variância residual estimada no modelo completo.
  * Sob $H_0$, as $p - k$ variáveis extra apenas capturam ruído aleatório, pelo que o numerador e o denominador têm esperança igual a $\sigma^2$ e a razão $F^{(k)}$ tende a ficar próxima de $1$. Se as variáveis extra tiverem efeito real, $\text{RSS}_0 - \text{RSS}$ torna-se grande, elevando $F^{(k)}$ e levando à rejeição de $H_0$ (teste unilateral à direita: $p\text{-valor} = \mathbb{P}[F \ge F_{\text{obs}}^{(k)}]$).

---

## Demonstração Completa do Teste $F$

### 1. Definição da Distribuição $F_{a, b}$

Se $U \sim \chi^2_a$ e $V \sim \chi^2_b$ são duas variáveis aleatórias **independentes**, então a razão entre ambas normalizadas pelos respetivos graus de liberdade segue uma **distribuição $F$ (de Fisher-Snedecor) com $a$ e $b$ graus de liberdade**:

$$
\frac{U / a}{V / b} \sim F_{a, b}
$$

Para provar que $F^{(k)} \stackrel{H_0}{\sim} F_{p-k,\; n-(p+1)}$, temos de demonstrar três factos sob $H_0$:
1. $\dfrac{\text{RSS}}{\sigma^2} \sim \chi^2_{n-(p+1)}$;
2. $\dfrac{\text{RSS} _ 0 - \text{RSS}}{\sigma^2} \sim \chi^2 _ {p-k}$;
3. $\text{RSS}$ e $\text{RSS}_0 - \text{RSS}$ são **independentes**.

---

### 2. Partição da Matriz $\mathbf{X}$ e Matrizes de Projeção

Particionamos a matriz de desenho $\mathbf{X} \in \mathbb{R}^{n \times (p+1)}$ e o vetor de parâmetros $\boldsymbol{\beta} \in \mathbb{R}^{p+1}$ em dois blocos:

$$
\mathbf{X} = \begin{bmatrix} \mathbf{X}_k & \mathbf{X}_{-k} \end{bmatrix}, \qquad \boldsymbol{\beta} = \begin{bmatrix} \boldsymbol{\beta}_k \\ \boldsymbol{\beta}_{-k} \end{bmatrix}
$$

em que:
* $\mathbf{X}_k \in \mathbb{R}^{n \times (k+1)}$ contém a coluna do intercepto e as primeiras $k$ variáveis explicativas, associadas a $\boldsymbol{\beta} _ k = (\beta _ 0, \beta _ 1, \dots, \beta _ k)^T$;
* $\mathbf{X}_{-k} \in \mathbb{R}^{n \times (p-k)}$ contém as últimas $p - k$ variáveis explicativas, associadas a $\boldsymbol{\beta} _ {-k} = (\beta _ {k+1}, \dots, \beta _ p)^T$.

O objetivo é testar:

$$
H_0 : \boldsymbol{\beta}_{-k} = \mathbf{0} \qquad \text{versus} \qquad H_A : \boldsymbol{\beta}_{-k} \neq \mathbf{0}
$$

Definimos duas matrizes de projeção ortogonal:

1. **Projeção do modelo completo** (sobre $\text{Col}(\mathbf{X})$, de dimensão $p + 1$):

   $$
   \mathbf{H} = \mathbf{X}(\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T
   $$

2. **Projeção do modelo reduzido** (sem as variáveis $-k$, ou seja, sobre $\text{Col}(\mathbf{X}_k)$, de dimensão $k + 1$), denotada por $\mathbf{H}_{-k}$:

   $$
   \mathbf{H}_{-k} = \mathbf{X}_k (\mathbf{X}_k^T \mathbf{X}_k)^{-1} \mathbf{X}_k^T
   $$

> **Nota sobre notação no diapositivo:** no diapositivo da prova do teste $F$, o símbolo $\mathbf{H}_{-k}$ designa a matriz de projeção do modelo reduzido (isto é, o modelo *sem* as variáveis $-k$), mas há uma pequena gralha na expressão escrita à direita ($\mathbf{X} _ {-k}(\mathbf{X} _ {-k}^T \mathbf{X} _ k)^{-1}\mathbf{X} _ {-k}^T$). A fórmula correta para projetar no subespaço do modelo reduzido sob $H _ 0 : \boldsymbol{\beta} _ {-k} = \mathbf{0}$ utiliza as colunas mantidas $\mathbf{X}_k$, ou seja, $\mathbf{H} _ {-k} = \mathbf{X} _ k (\mathbf{X} _ k^T \mathbf{X} _ k)^{-1} \mathbf{X} _ k^T$, cuja dimensão do espaço coluna é $k + 1$, garantindo $\text{tr}(\mathbf{H} - \mathbf{H}_{-k}) = (p + 1) - (k + 1) = p - k$.

---

### 3. Distribuição Qui-Quadrado do Denominador e do Numerador sob $H_0$

#### Relação entre $\mathbf{H}$ e $\mathbf{H}_{-k}$

Como todas as colunas de $\mathbf{X}_k$ também são colunas de $\mathbf{X}$, temos $\text{Col}(\mathbf{X}_k) \subset \text{Col}(\mathbf{X})$. Sendo $\mathbf{H}$ a projeção ortogonal em $\text{Col}(\mathbf{X})$, ela deixa inalterado qualquer vetor de $\text{Col}(\mathbf{X}_k)$, isto é, $\mathbf{H}\mathbf{X} _ k = \mathbf{X} _ k$. Multiplicando à direita por $(\mathbf{X} _ k^T \mathbf{X} _ k)^{-1}\mathbf{X} _ k^T$:

$$
\mathbf{H}\mathbf{H}_{-k} = (\mathbf{H}\mathbf{X}_k)(\mathbf{X}_k^T \mathbf{X}_k)^{-1}\mathbf{X}_k^T = \mathbf{X}_k(\mathbf{X}_k^T \mathbf{X}_k)^{-1}\mathbf{X}_k^T = \mathbf{H}_{-k}
$$

Tomando a transposta de ambos os membros (usando a simetria de $\mathbf{H}$ e de $\mathbf{H}_{-k}$), obtemos também:

$$
\mathbf{H}_{-k}\mathbf{H} = (\mathbf{H}\mathbf{H}_{-k})^T = \mathbf{H}_{-k}^T = \mathbf{H}_{-k}
$$

#### Facto 1: Distribuição do denominador ($\text{RSS}$)

Como $\hat{\mathbf{y}} = \mathbf{H}\mathbf{y}$ e $\mathbf{I} - \mathbf{H}$ é simétrica e idempotente, já demonstrámos na Secção 2 que:

$$
\text{RSS} = \sum_{i=1}^{n}(y_i - \hat{y}_i)^2 = \mathbf{y}^T (\mathbf{I} - \mathbf{H})\mathbf{y} = \boldsymbol{\varepsilon}^T (\mathbf{I} - \mathbf{H})\boldsymbol{\varepsilon} \sim \sigma^2 \cdot \chi^2_{n-(p+1)}
$$

#### Facto 2: Distribuição do numerador ($\text{RSS}_0 - \text{RSS}$) sob $H_0$

No modelo reduzido, $\hat{\mathbf{y}}^{(k)} = \mathbf{H}_{-k}\mathbf{y}$, pelo que $\text{RSS} _ 0 = \mathbf{y}^T(\mathbf{I} - \mathbf{H} _ {-k})\mathbf{y}$. Subtraindo $\text{RSS}$:

$$
\text{RSS}_0 - \text{RSS} = \sum_{i=1}^{n}(y_i - \hat{y}_i^{(k)})^2 - \sum_{i=1}^{n}(y_i - \hat{y}_i)^2 = \mathbf{y}^T(\mathbf{I} - \mathbf{H}_{-k})\mathbf{y} - \mathbf{y}^T(\mathbf{I} - \mathbf{H})\mathbf{y} = \mathbf{y}^T(\mathbf{H} - \mathbf{H}_{-k})\mathbf{y}
$$

Verificamos agora os três ingredientes para aplicar exatamente o mesmo argumento da decomposição espectral da Secção 2:

1. **Anulação da média sob $H_0$:** sob $H _ 0 : \boldsymbol{\beta} _ {-k} = \mathbf{0}$, o modelo verdadeiro é $\mathbf{y} = \mathbf{X} _ k \boldsymbol{\beta} _ k + \boldsymbol{\varepsilon}$. Como $\mathbf{H}\mathbf{X} _ k = \mathbf{X} _ k$ e $\mathbf{H} _ {-k}\mathbf{X} _ k = \mathbf{X} _ k$, temos $(\mathbf{H} - \mathbf{H} _ {-k})\mathbf{X} _ k \boldsymbol{\beta} _ k = \mathbf{0}$. Logo:

   $$
   (\mathbf{H} - \mathbf{H}_{-k})\mathbf{y} = (\mathbf{H} - \mathbf{H}_{-k})\boldsymbol{\varepsilon}
   $$

2. **Simetria e idempotência de $\mathbf{H} - \mathbf{H}_{-k}$:**
   * Simetria: $(\mathbf{H} - \mathbf{H} _ {-k})^T = \mathbf{H}^T - \mathbf{H} _ {-k}^T = \mathbf{H} - \mathbf{H} _ {-k}$.
   * Idempotência (usando $\mathbf{H}^2 = \mathbf{H}$, $\mathbf{H} _ {-k}^2 = \mathbf{H} _ {-k}$ e $\mathbf{H}\mathbf{H} _ {-k} = \mathbf{H} _ {-k}\mathbf{H} = \mathbf{H} _ {-k}$):

     $$
     (\mathbf{H} - \mathbf{H}_{-k})^2 = \mathbf{H}^2 - \mathbf{H}\mathbf{H}_{-k} - \mathbf{H}_{-k}\mathbf{H} + \mathbf{H}_{-k}^2 = \mathbf{H} - \mathbf{H}_{-k} - \mathbf{H}_{-k} + \mathbf{H}_{-k} = \mathbf{H} - \mathbf{H}_{-k}
     $$

3. **Traço (graus de liberdade):**

   $$
   \text{tr}(\mathbf{H} - \mathbf{H}_{-k}) = \text{tr}(\mathbf{H}) - \text{tr}(\mathbf{H}_{-k}) = (p + 1) - (k + 1) = p - k
   $$

Portanto, pela decomposição espectral aplicada à matriz simétrica e idempotente $\mathbf{H} - \mathbf{H}_{-k}$:

$$
\mathbf{y}^T(\mathbf{H} - \mathbf{H}_{-k})\mathbf{y} = \boldsymbol{\varepsilon}^T(\mathbf{H} - \mathbf{H}_{-k})\boldsymbol{\varepsilon} \sim \sigma^2 \cdot \chi^2_{p-k}
$$

---

### 4. Demonstração da Independência entre o Numerador e o Denominador

Falta demonstrar que as formas quadráticas $\mathbf{y}^T(\mathbf{I} - \mathbf{H})\mathbf{y}$ e $\mathbf{y}^T(\mathbf{H} - \mathbf{H}_{-k})\mathbf{y}$ são **independentes**.

Como $\mathbf{I} - \mathbf{H}$ e $\mathbf{H} - \mathbf{H}_{-k}$ são simétricas e idempotentes, podemos escrever cada forma quadrática como o quadrado da norma euclidiana de um vetor linear em $\mathbf{y}$:

$$
\mathbf{y}^T(\mathbf{I} - \mathbf{H})\mathbf{y} = \big\|(\mathbf{I} - \mathbf{H})\mathbf{y}\big\|_2^2 \qquad \text{e} \qquad \mathbf{y}^T(\mathbf{H} - \mathbf{H}_{-k})\mathbf{y} = \big\|(\mathbf{H} - \mathbf{H}_{-k})\mathbf{y}\big\|_2^2
$$

Logo, **é suficiente provar a independência entre os vetores $(\mathbf{I} - \mathbf{H})\mathbf{y}$ e $(\mathbf{H} - \mathbf{H}_{-k})\mathbf{y}$**.

Tal como na Secção 3, o vetor empilhado $\begin{bmatrix} \mathbf{I} - \mathbf{H} \\ \mathbf{H} - \mathbf{H}_{-k} \end{bmatrix}\mathbf{y}$ é **conjuntamente Normal multivariado**. Calculando a sua matriz de covariância com $\mathbb{V}[\mathbf{y}] = \sigma^2 \mathbf{I}$:

$$
\begin{aligned}
\mathbb{V}\left[\begin{bmatrix} \mathbf{I} - \mathbf{H} \\ \mathbf{H} - \mathbf{H}_{-k} \end{bmatrix}\mathbf{y}\right] &= \begin{bmatrix} \mathbf{I} - \mathbf{H} \\ \mathbf{H} - \mathbf{H}_{-k} \end{bmatrix} (\sigma^2 \mathbf{I}) \begin{bmatrix} \mathbf{I} - \mathbf{H} \\ \mathbf{H} - \mathbf{H}_{-k} \end{bmatrix}^T \\
&= \sigma^2 \begin{bmatrix} (\mathbf{I} - \mathbf{H})(\mathbf{I} - \mathbf{H}) & (\mathbf{I} - \mathbf{H})(\mathbf{H} - \mathbf{H}_{-k}) \\ (\mathbf{H} - \mathbf{H}_{-k})(\mathbf{I} - \mathbf{H}) & (\mathbf{H} - \mathbf{H}_{-k})(\mathbf{H} - \mathbf{H}_{-k}) \end{bmatrix}
\end{aligned}
$$

Simplificando o produto dos termos cruzados (usando $\mathbf{H}^2 = \mathbf{H}$ e $\mathbf{H}\mathbf{H} _ {-k} = \mathbf{H} _ {-k}$):

$$
(\mathbf{I} - \mathbf{H})(\mathbf{H} - \mathbf{H}_{-k}) = \mathbf{H} - \mathbf{H}^2 - \mathbf{H}_{-k} + \mathbf{H}\mathbf{H}_{-k} = \mathbf{H} - \mathbf{H} - \mathbf{H}_{-k} + \mathbf{H}_{-k} = \mathbf{0}
$$

E pela idempotência dos blocos da diagonal principal:

$$
\mathbb{V}\left[\begin{bmatrix} \mathbf{I} - \mathbf{H} \\ \mathbf{H} - \mathbf{H}_{-k} \end{bmatrix}\mathbf{y}\right] = \sigma^2 \begin{bmatrix} \mathbf{I} - \mathbf{H} & \mathbf{0} \\ \mathbf{0} & \mathbf{H} - \mathbf{H}_{-k} \end{bmatrix}
$$

Como a covariância cruzada é nula e os vetores são conjuntamente Normais, $(\mathbf{I} - \mathbf{H})\mathbf{y}$ e $(\mathbf{H} - \mathbf{H}_{-k})\mathbf{y}$ são **independentes**, garantindo a independência entre $\mathbf{y}^T(\mathbf{I} - \mathbf{H})\mathbf{y}$ e $\mathbf{y}^T(\mathbf{H} - \mathbf{H}_{-k})\mathbf{y}$.

---

### 5. Conclusão Final

Dividindo o numerador e o denominador de $F^{(k)}$ pela constante positiva $\sigma^2$ (que se cancela) e aplicando diretamente a definição da distribuição $F$:

$$
F^{(k)} = \frac{\mathbf{y}^T(\mathbf{H} - \mathbf{H}_{-k})\mathbf{y} / (p - k)}{\mathbf{y}^T(\mathbf{I} - \mathbf{H})\mathbf{y} / \big(n - (p + 1)\big)} = \frac{\Big[\mathbf{y}^T(\mathbf{H} - \mathbf{H}_{-k})\mathbf{y} / \sigma^2\Big] / (p - k)}{\Big[\mathbf{y}^T(\mathbf{I} - \mathbf{H})\mathbf{y} / \sigma^2\Big] / \big(n - (p + 1)\big)} \stackrel{H_0}{\sim} \frac{\chi^2_{p-k} / (p - k)}{\chi^2_{n-(p+1)} / \big(n - (p + 1)\big)} \sim F_{p-k,\; n-(p+1)} \qquad \blacksquare
$$

---

## Questões Fundamentais na Regressão Linear Múltipla

Após estabelecer a estimação e a inferência na regressão linear múltipla, colocam-se quatro questões práticas fundamentais ao construir e utilizar um modelo:
1. **Quais variáveis são estatisticamente significativas?**
2. **Quais variáveis devem ser escolhidas para compor o modelo preditivo?**
3. **Quão bem o modelo se ajusta aos dados (*fit*)?**
4. **Com que precisão conseguimos prever uma nova observação?**

---

### 1. Quais variáveis são significativas? (Casos Especiais do Teste $F$)

Para realizar inferência exata sobre a significância das variáveis, é necessária a hipótese de normalidade, independência e homocedasticidade dos erros:

$$
\varepsilon_i \stackrel{\text{iid}}{\sim} N(0, \sigma^2)
$$

Recordemos a estatística do teste $F$ para testar conjuntamente a hipótese nula $H _ 0 : \beta _ {k+1} = \beta _ {k+2} = \dots = \beta _ p = 0$:

$$
F_k = \frac{\left(\sum_{i=1}^{n}(y_i - \hat{y}_i^{(k)})^2 - \sum_{i=1}^{n}(y_i - \hat{y}_i)^2\right) / (p - k)}{\sum_{i=1}^{n}(y_i - \hat{y}_i)^2 / \big(n - (p + 1)\big)} \stackrel{H_0}{\sim} F_{p-k,\; n-(p+1)}
$$

A partir desta única formulação geral, recuperam-se os dois testes mais utilizados na prática escolhendo valores específicos para $k$:

#### Caso A: Testar se uma única variável $\beta_j$ é significativa ($k = p - 1$)

Para testar $H _ 0 : \beta _ j = 0$ (mantendo todas as restantes $p - 1$ variáveis no modelo), basta reordenar as colunas da matriz $\mathbf{X}$ colocando a variável $X_j$ na última posição e aplicar o teste $F$ com $k = p - 1$.

Neste caso, $p - k = 1$, pelo que a estatística segue sob $H_0$ uma distribuição $F_{1,\; n-(p+1)}$:

$$
F_{p-1} = \frac{\text{RSS}_0 - \text{RSS}}{\text{RSS} / \big(n - (p + 1)\big)} \stackrel{H_0}{\sim} F_{1,\; n-(p+1)}
$$

* **Equivalência com o teste $t$:** se $T \sim t_d$, então $T = \dfrac{Z}{\sqrt{K / d}}$ (com $Z \sim N(0, 1)$ e $K \sim \chi^2_d$ independentes). Elevando ambos os membros ao quadrado e usando o facto de $Z^2 \sim \chi^2_1$:

  $$
  T^2 = \frac{Z^2 / 1}{K / d} \sim F_{1, d}
  $$

  Na regressão linear múltipla, verifica-se algebricamente que $F_{p-1} = \big(t^{(j)}\big)^2$. Assim, testar um único coeficiente via teste $F$ com $k = p - 1$ é **exatamente equivalente** ao teste $t$ bilateral para $H _ 0 : \beta _ j = 0$, conduzindo exatamente ao mesmo $p$-valor.

#### Caso B: Testar se pelo menos uma variável é significativa ($k = 0$)

Para responder à questão global — *"existe alguma relação linear entre a resposta $Y$ e o conjunto de previsores $X _ 1, \dots, X _ p$?"* — formulamos:

$$
H_0 : \beta_1 = \beta_2 = \dots = \beta_p = 0 \qquad \text{vs.} \qquad H_A : \text{pelo menos um } \beta_j \neq 0 \; (j \in \{1, \dots, p\})
$$

Tomando $k = 0$, o modelo reduzido contém apenas o intercepto $\beta_0$, cuja estimativa de mínimos quadrados é a média amostral ($\hat{y}_i^{(0)} = \bar{y}$). Logo, a soma dos quadrados dos resíduos do modelo reduzido coincide com a Soma Total dos Quadrados ($\text{TSS} = \sum _ {i=1}^{n}(y _ i - \bar{y})^2$), e a estatística simplifica-se para o **teste $F$ global da regressão**:

$$
F_0 = \frac{(\text{TSS} - \text{RSS}) / p}{\text{RSS} / \big(n - (p + 1)\big)} \stackrel{H_0}{\sim} F_{p,\; n-(p+1)}
$$

* Se o $p$-valor associado a $F_0$ for pequeno, rejeitamos $H_0$ e concluímos que pelo menos uma das variáveis explicativas possui relação linear estatisticamente significativa com $Y$.

---

### 2. Quais variáveis são preditivas? (Seleção de Variáveis)

Num problema com $p$ variáveis explicativas candidatas, cada variável pode ser incluída ou excluída do modelo (2 opções independentes por variável). Isto produz um total de:

$$
2^p \text{ subconjuntos possíveis de variáveis}
$$

Este crescimento exponencial torna rapidamente inviável testar todos os modelos possíveis (*best subset selection*): por exemplo, com $p = 20$ existem $2^{20} = 1\,048\,576$ modelos, e com $p = 40$ mais de $10^{12}$ modelos.

Para contornar este custo computacional, recorre-se a **estratégias gulosas (*greedy*) e iterativas** de seleção de variáveis (*stepwise selection*), que exploram apenas um número polinomial (no máximo da ordem de $p^2$) de modelos:

| Estratégia | Ponto de Partida | Regra em Cada Iteração | Observações e Limitações |
| :--- | :--- | :--- | :--- |
| ***Forward Selection*** (Seleção Progressiva) | **Modelo nulo** (apenas intercepto $\beta_0$) | Testa todas as variáveis ainda fora do modelo e **adiciona aquela que minimiza o $\text{RSS}$** (uma de cada vez). | Pode ser aplicada mesmo quando $p > n$ (parando antes de atingir $n$ previsores). Contudo, nunca remove variáveis que se tornem redundantes após novas adições. |
| ***Backward Selection*** (Eliminação Regressiva) | **Modelo completo** (todas as $p$ variáveis) | Calcula os $p$-valores do modelo atual e **elimina a variável com o maior $p$-valor** (a menos significativa), uma de cada vez. | Reajustando o modelo a cada passo, termina quando todas as variáveis restantes cumprem o critério de significância. **Exige $n > p + 1$** para poder ajustar o modelo completo inicial. |
| ***Mixed Selection*** (Seleção Mista / *Stepwise*) | **Modelo nulo** (apenas intercepto $\beta_0$) | Adiciona a variável que minimiza o $\text{RSS}$ (como na *forward*); em seguida, verifica os $p$-valores de todas as variáveis presentes e **descarta qualquer variável cujo $p$-valor ultrapasse um limiar definido**. | Combina as vantagens das duas abordagens anteriores: permite remover variáveis inicialmente selecionadas que percam significância após a entrada de outras variáveis correlacionadas. |

*Nota:* por serem algoritmos gulosos, estas três estratégias não garantem encontrar o melhor subconjunto absoluto dentre os $2^p$ possíveis, mas produzem modelos compactos e interpretáveis com baixo custo computacional.

---

### 3. Qualidade do Ajuste (*Fit*)

Para avaliar o ajuste do modelo aos dados observados, analisamos os **resíduos**:

$$
\hat{\varepsilon}_i = y_i - \hat{y}_i, \qquad i = 1, \dots, n
$$

#### A limitação do $\text{RSS}$ com múltiplos previsores

A soma dos quadrados dos resíduos, $\text{RSS} = \sum _ {i=1}^{n}(y _ i - \hat{y} _ i)^2$, **diminui sempre (ou, no mínimo, mantém-se igual) à medida que adicionamos mais variáveis explicativas** ao modelo — mesmo que essas variáveis não tenham qualquer relação real com $Y$.

* **Justificação matemática e geométrica:** ao acrescentar uma nova coluna à matriz $\mathbf{X}$, o subespaço anterior fica contido no novo espaço coluna ($\text{Col}(\mathbf{X} _ {\text{antigo}}) \subset \text{Col}(\mathbf{X} _ {\text{novo}})$). O modelo anterior corresponde simplesmente ao caso particular em que o novo coeficiente é fixado em zero. Como os mínimos quadrados minimizam a distância quadrática $\|\mathbf{y} - \hat{\mathbf{y}}\|_2^2$ sobre um conjunto maior de combinações lineares, o mínimo global nunca pode aumentar:

  $$
  \text{RSS}_{\text{com } p+1 \text{ variáveis}} \le \text{RSS}_{\text{com } p \text{ variáveis}}
  $$

Por este motivo, escolher modelos apenas minimizando o $\text{RSS}$ (ou maximizando o $R^2$ simples) nos dados de treino conduz sistematicamente à inclusão de variáveis irrelevantes e a **sobreajuste (*overfitting*)**.

#### Correção através do Erro Padrão Residual ($\text{RSE}$)

Na regressão linear múltipla, o **Erro Padrão Residual ($\text{RSE}$)** generaliza-se dividindo o $\text{RSS}$ pelos graus de liberdade $n - (p + 1)$:

$$
\text{RSE} = \sqrt{\frac{1}{n - (p + 1)}\,\text{RSS}} = \sqrt{\frac{1}{n - (p + 1)}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}
$$

* **Como funciona a correção:** ao introduzir uma nova variável explicativa, o numerador ($\text{RSS}$) diminui, mas o denominador ($n - (p + 1)$) também diminui em $1$ unidade.
  * Se a nova variável trouxer uma **redução substancial** no $\text{RSS}$, a queda no numerador compensa a perda de $1$ grau de liberdade e o $\text{RSE}$ **diminui**.
  * Se a nova variável for irrelevante e reduzir o $\text{RSS}$ apenas marginalmente (por ruído amostral), a redução no denominador domina e o $\text{RSE}$ **aumenta**, penalizando a complexidade desnecessária.

#### A importância de visualizar os resíduos

Métricas agregadas como $\text{RSS}$, $\text{RSE}$ e $R^2$ condensam o ajuste num único número e não conseguem revelar violações das hipóteses do modelo linear. A inspeção gráfica dos resíduos (por exemplo, gráficos de $\hat{\varepsilon} _ i$ vs. $\hat{y} _ i$, $\hat{\varepsilon} _ i$ vs. $X _ j$ ou gráficos Q-Q) é indispensável para detetar:
* **Relações não lineares** (padrões curvos ou sistemáticos nos resíduos em vez de dispersão aleatória em torno de zero);
* **Heterocedasticidade** (variância dos resíduos não constante, frequentemente visível em formato de funil);
* **Valores atípicos (*outliers*)** e **pontos de elevada alavancagem (*high leverage*)** que distorcem os coeficientes estimados;
* **Desvios da normalidade** ou **autocorrelação** entre os erros.

---

### 4. Previsão e Intervalo Preditivo

Considere-se uma **nova observação futura** representada pelo vetor de variáveis explicativas $\mathbf{x} _ {n+1} = (1, x _ {n+1,1}, \dots, x _ {n+1,p})^T \in \mathbb{R}^{p+1}$.

Segundo o modelo gerador de dados, a resposta real $y_{n+1}$ (ainda desconhecida) é dada por:

$$
y_{n+1} = \mathbf{x}_{n+1}^T \boldsymbol{\beta} + \varepsilon_{n+1}
$$

onde $\varepsilon_{n+1} \sim N(0, \sigma^2)$ é o erro aleatório da nova observação, **independente** dos erros da amostra de treino $\boldsymbol{\varepsilon} = (\varepsilon _ 1, \dots, \varepsilon _ n)^T$ (e, portanto, independente de $\hat{\boldsymbol{\beta}}$ e de $\hat{\sigma}^2$).

#### Previsão pontual

Substituindo o vetor desconhecido $\boldsymbol{\beta}$ pelo estimador de mínimos quadrados $\hat{\boldsymbol{\beta}}$, a nossa previsão pontual é:

$$
\hat{y}_{n+1} = \mathbf{x}_{n+1}^T \hat{\boldsymbol{\beta}}
$$

#### Derivação do Intervalo Preditivo passo a passo

Para quantificar a incerteza da previsão, analisamos o **erro de previsão** $y _ {n+1} - \hat{y} _ {n+1}$.

##### Passo 1: Esperança do erro de previsão

Aplicando a linearidade da esperança e usando $\mathbb{E}[\varepsilon_{n+1}] = 0$ e $\mathbb{E}[\hat{\boldsymbol{\beta}}] = \boldsymbol{\beta}$:

$$
\begin{aligned}
\mathbb{E}[y_{n+1} - \hat{y}_{n+1}] &= \mathbb{E}\big[\mathbf{x}_{n+1}^T \boldsymbol{\beta} + \varepsilon_{n+1} - \mathbf{x}_{n+1}^T \hat{\boldsymbol{\beta}}\big] \\
&= \mathbf{x}_{n+1}^T \boldsymbol{\beta} + \mathbb{E}[\varepsilon_{n+1}] - \mathbf{x}_{n+1}^T \mathbb{E}[\hat{\boldsymbol{\beta}}] \\
&= \mathbf{x}_{n+1}^T \boldsymbol{\beta} + 0 - \mathbf{x}_{n+1}^T \boldsymbol{\beta} = 0
\end{aligned}
$$

Logo, a previsão $\hat{y}_{n+1}$ é **não enviesada** para $y_{n+1}$.

##### Passo 2: Variância do erro de previsão

Enunciamos primeiro duas propriedades da variância:
1. Para uma constante $c$ e variáveis aleatórias **independentes** $A$ e $B$: $\mathbb{V}[c + A - B] = \mathbb{V}[A] + \mathbb{V}[B]$ (a constante tem variância nula e o sinal negativo sai ao quadrado: $(-1)^2 = +1$).
2. Para um vetor constante $\mathbf{a}$ e um vetor aleatório $\mathbf{W}$: $\mathbb{V}[\mathbf{a}^T \mathbf{W}] = \mathbf{a}^T \mathbb{V}[\mathbf{W}] \mathbf{a}$.

Como $\mathbf{x}_{n+1}^T \boldsymbol{\beta}$ é constante e $\varepsilon_{n+1}$ é independente de $\hat{\boldsymbol{\beta}}$ (pois $\hat{\boldsymbol{\beta}}$ depende apenas dos $n$ dados de treino), obtemos:

$$
\begin{aligned}
\mathbb{V}[y_{n+1} - \hat{y}_{n+1}] &= \mathbb{V}\big[\mathbf{x}_{n+1}^T \boldsymbol{\beta} + \varepsilon_{n+1} - \mathbf{x}_{n+1}^T \hat{\boldsymbol{\beta}}\big] \\
&= \mathbb{V}[\varepsilon_{n+1}] + \mathbb{V}[\mathbf{x}_{n+1}^T \hat{\boldsymbol{\beta}}] \\
&= \sigma^2 + \mathbf{x}_{n+1}^T \mathbb{V}[\hat{\boldsymbol{\beta}}]\,\mathbf{x}_{n+1}
\end{aligned}
$$

Substituindo $\mathbb{V}[\hat{\boldsymbol{\beta}}] = \sigma^2 (\mathbf{X}^T\mathbf{X})^{-1}$ e colocando $\sigma^2$ em evidência:

$$
\mathbb{V}[y_{n+1} - \hat{y}_{n+1}] = \sigma^2 + \sigma^2 \mathbf{x}_{n+1}^T (\mathbf{X}^T\mathbf{X})^{-1} \mathbf{x}_{n+1} = \sigma^2 \Big(1 + \mathbf{x}_{n+1}^T (\mathbf{X}^T\mathbf{X})^{-1} \mathbf{x}_{n+1}\Big)
$$

* **Decomposição das duas fontes de incerteza:**
  1. **$\sigma^2$ (o termo "$1$" dentro dos parênteses):** corresponde ao **erro irredutível** introduzido por $\varepsilon_{n+1}$. Mesmo que conhecêssemos o verdadeiro $\boldsymbol{\beta}$ com precisão infinita ($n \to \infty$), esta variabilidade nunca desaparece.
  2. **$\sigma^2 \mathbf{x} _ {n+1}^T (\mathbf{X}^T\mathbf{X})^{-1} \mathbf{x} _ {n+1}$:** corresponde ao **erro redutível (incerteza de estimação)** por utilizarmos $\hat{\boldsymbol{\beta}}$ em vez de $\boldsymbol{\beta}$. Esta parcela tende para zero quando $n \to \infty$ e aumenta quando $\mathbf{x}_{n+1}$ se afasta da região observada nos dados de treino.

##### Passo 3: Distribuição $t_{n-(p+1)}$ ao substituir $\sigma^2$ por $\hat{\sigma}^2$

Como $\varepsilon_{n+1}$ e $\hat{\boldsymbol{\beta}}$ são independentes e seguem distribuições Normais, o erro de previsão segue uma distribuição Normal:

$$
y_{n+1} - \hat{y}_{n+1} \sim N\Big(0,\; \sigma^2\big(1 + \mathbf{x}_{n+1}^T (\mathbf{X}^T\mathbf{X})^{-1} \mathbf{x}_{n+1}\big)\Big)
$$

Padronizando com o verdadeiro $\sigma$, obtemos uma variável $Z \sim N(0, 1)$. Como $\sigma^2$ é desconhecido, substituímo-lo pelo estimador $\hat{\sigma}^2 = \frac{\text{RSS}}{n-(p+1)}$, lembrando que:
* $K = \big(n - (p + 1)\big)\dfrac{\hat{\sigma}^2}{\sigma^2} \sim \chi^2_{n-(p+1)}$;
* $\hat{\sigma}^2$ é **independente** de $\hat{\boldsymbol{\beta}}$ (provado anteriormente) e **independente** do novo erro $\varepsilon_{n+1}$, sendo portanto independente de $y _ {n+1} - \hat{y} _ {n+1}$.

Dividindo e multiplicando por $\sigma$ e por $n - (p + 1)$, recuperamos a forma canónica da distribuição $t$ de Student:

$$
\frac{y_{n+1} - \hat{y}_{n+1}}{\sqrt{\hat{\sigma}^2\Big(1 + \mathbf{x}_{n+1}^T (\mathbf{X}^T\mathbf{X})^{-1} \mathbf{x}_{n+1}\Big)}} = \frac{\dfrac{y_{n+1} - \hat{y}_{n+1}}{\sqrt{\sigma^2\big(1 + \mathbf{x}_{n+1}^T (\mathbf{X}^T\mathbf{X})^{-1} \mathbf{x}_{n+1}\big)}}}{\sqrt{\dfrac{\big(n - (p + 1)\big)\hat{\sigma}^2}{\big(n - (p + 1)\big)\sigma^2}}} = \frac{Z}{\sqrt{\dfrac{K}{n - (p + 1)}}} \sim t_{n-(p+1)}
$$

##### Passo 4: Intervalo Preditivo de 95%

De forma exata, usando o quantil crítico $t_{n-(p+1);\; 1-\alpha/2}$, o intervalo preditivo de nível $1 - \alpha$ é:

$$
y_{n+1} \in \left[\hat{y}_{n+1} - t_{n-(p+1);\; 1-\alpha/2} \cdot \sqrt{\hat{\sigma}^2\big(1 + \mathbf{x}_{n+1}^T (\mathbf{X}^T\mathbf{X})^{-1} \mathbf{x}_{n+1}\big)},\;\; \hat{y}_{n+1} + t_{n-(p+1);\; 1-\alpha/2} \cdot \sqrt{\hat{\sigma}^2\big(1 + \mathbf{x}_{n+1}^T (\mathbf{X}^T\mathbf{X})^{-1} \mathbf{x}_{n+1}\big)}\right]
$$

Para $n - (p + 1)$ grande, recorre-se à aproximação habitual $\mathbb{P}[|T| \le 2] \approx 0.95$, obtendo com probabilidade aproximada de $95\%$:

$$
y_{n+1} \in \left[\hat{y}_{n+1} - 2 \cdot \sqrt{\hat{\sigma}^2\big(1 + \mathbf{x}_{n+1}^T (\mathbf{X}^T\mathbf{X})^{-1} \mathbf{x}_{n+1}\big)},\;\; \hat{y}_{n+1} + 2 \cdot \sqrt{\hat{\sigma}^2\big(1 + \mathbf{x}_{n+1}^T (\mathbf{X}^T\mathbf{X})^{-1} \mathbf{x}_{n+1}\big)}\right]
$$

> **Distinção importante — Intervalo Preditivo vs. Intervalo de Confiança da Média:**
> * **Intervalo de Confiança** para a resposta média $\mathbb{E}[y _ {n+1} \mid \mathbf{x} _ {n+1}] = \mathbf{x} _ {n+1}^T \boldsymbol{\beta}$: capta apenas a incerteza sobre $\hat{\boldsymbol{\beta}}$, tendo erro padrão $\sqrt{\hat{\sigma}^2 \cdot \mathbf{x} _ {n+1}^T (\mathbf{X}^T\mathbf{X})^{-1} \mathbf{x} _ {n+1}}$ (**sem** o "$1 +$").
> * **Intervalo Preditivo** para uma observação individual futura $y_{n+1}$: incorpora adicionalmente a variância irredutível $\sigma^2$ do erro $\varepsilon_{n+1}$ (o termo "$1 +$"), sendo por isso **sempre mais largo** do que o intervalo de confiança para a resposta média.