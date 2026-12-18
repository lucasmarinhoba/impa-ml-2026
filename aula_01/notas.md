# Aula 01 — Fundamentos de Machine Learning e Trade-off Viés-Variância

## 1. Notação e Hipótese sobre os Dados

Considere o problema de prever uma variável resposta $Y$ (ex.: previsão de vendas) a partir de um vetor de *features*, como investimentos em TV, rádio e jornal (*newspaper*):

```math
X = \begin{pmatrix} X_1 \\ X_2 \\ X_3 \end{pmatrix}
```

Assume-se que o processo gerador dos dados é dado por:

```math
Y = f(X) + \varepsilon
```

onde:
* $Y$ é uma variável aleatória e $y$ é uma realização dela;
* $X$ é tratado como fixo (análise condicional em $X$);
* $f$ é uma função determinística desconhecida;
* $\varepsilon$ é um ruído aleatório independente de $X$ com média nula ($\mathbb{E}[\varepsilon] = 0$).

---

## 2. Caracterização de $f$ via Esperança Condicional

> **Proposição 1.** Sob a hipótese $Y = f(X) + \varepsilon$, com $\varepsilon$ independente de $X$ e $\mathbb{E}[\varepsilon] = 0$, tem-se $\mathbb{E}[Y \mid X] = f(X)$.

**Demonstração.**
1. **Linearidade da esperança condicional:**

```math
\mathbb{E}[Y \mid X] = \mathbb{E}[f(X) + \varepsilon \mid X] = \mathbb{E}[f(X) \mid X] + \mathbb{E}[\varepsilon \mid X]
```

2. **Condicionamento em $X$ fixo e independência do ruído:**
   * Como $X$ é fixo (conhecido ao condicionar em $X$), $f(X)$ atua como constante: $\mathbb{E}[f(X) \mid X] = f(X)$.
   * Como $\varepsilon$ independe de $X$ e tem média zero: $\mathbb{E}[\varepsilon \mid X] = \mathbb{E}[\varepsilon] = 0$.

3. **Conclusão:**

```math
\mathbb{E}[Y \mid X] = f(X) + 0 = f(X) \qquad \blacksquare
```

---

> **Proposição 2 (Otimalidade sob perda quadrática).** A esperança condicional minimiza o erro quadrático médio condicional: $\mathbb{E}[Y \mid X = x] = \arg\min_{g(x)} \mathbb{E}\left[(Y - g(X))^2 \mid X = x\right]$.

**Demonstração.**
Fixado $X = x$, denote $c = g(x) \in \mathbb{R}$. Expandindo o quadrado e usando a linearidade da esperança condicional (tratando $c$ como constante):

```math
L(c) = \mathbb{E}\left[(Y - c)^2 \mid X = x\right] = \mathbb{E}\left[Y^2 \mid X = x\right] - 2c\,\mathbb{E}[Y \mid X = x] + c^2
```

Derivando em relação a $c = g(x)$ e igualando a zero:

```math
\frac{dL}{dc} = -2\,\mathbb{E}[Y \mid X = x] + 2c = 0 \implies c^{\ast} = \mathbb{E}[Y \mid X = x]
```

Como $\frac{d^2L}{dc^2} = 2 > 0$, trata-se de um ponto de mínimo global. Portanto, $g^{\ast}(x) = \mathbb{E}[Y \mid X = x]$. $\blacksquare$

---

## 3. Estimação de $f$: Métodos Paramétricos vs. Não-Paramétricos

Como não conhecemos a distribuição condicional $Y \mid X$, precisamos estimar $f$ a partir dos dados de treino. Há duas abordagens gerais:

* **Métodos paramétricos:** fazem hipóteses explícitas sobre a forma funcional de $f$. Se as hipóteses forem aproximadamente válidas, tendem a ser melhores.
* **Métodos não-paramétricos:** não fazem hipóteses explícitas sobre a forma de $f$. Com muitos dados, podem superar métodos paramétricos.

### Método Paramétrico: Modelo Linear

Assume-se que:

```math
f(X) = \beta_0 + \beta_1 X_1 + \beta_2 X_2 + \dots + \beta_p X_p, \quad \beta_i \in \mathbb{R}, \ \forall i \in \{0, 1, \dots, p\}
```

Estimam-se os coeficientes $\hat{\beta}_i$ nos dados de treino, obtendo o preditor:

```math
\hat{Y} = \hat{\beta}_0 + \hat{\beta}_1 X_1 + \dots + \hat{\beta}_p X_p
```

### Método Não-Paramétrico: *Nearest Neighbors*

Aproxima-se a média condicional pela média das observações em uma vizinhança $N(x)$ de $x$:

```math
\hat{f}(x) = \frac{1}{|N(x)|} \sum_{i \,:\, x_i \in N(x)} y_i
```

Funciona bem para dimensão $p$ pequena e tamanho amostral $n$ grande (ex.: $p \le 4$ e $n \ge 1000$).

---

## 4. Acurácia de Modelos

Queremos verificar se o erro quadrático médio populacional é pequeno:

```math
\text{MSE} = \mathbb{E}\left[(Y - \hat{f}(x))^2\right]
```

* **Erro de treino:** dado o conjunto $\text{Tr} = \{(x_i, y_i)\}_{i=1}^{n}$,

```math
\text{MSE}_{\text{Tr}} = \frac{1}{n} \sum_{i=1}^{n} \left(y_i - \hat{f}(x_i)\right)^2
```

Escolher o modelo apenas minimizando $\text{MSE}_{\text{Tr}}$ leva ao **overfitting**.

* **Solução (dados de teste):** avaliar em um conjunto separado $\text{Te} = \{(x_i, y_i)\}_{i=n+1}^{m}$,

```math
\text{MSE}_{\text{Te}} = \frac{1}{m - n} \sum_{i=n+1}^{m} \left(y_i - \hat{f}(x_i)\right)^2
```

---

## 5. Decomposição e Trade-off Viés-Variância

> **Proposição 3 (Decomposição Viés-Variância).** Seja um novo ponto de teste $(x_{\ast}, Y_{\ast})$ tal que $Y_{\ast} = f(x_{\ast}) + \varepsilon_{\ast}$, com $\mathbb{E}[\varepsilon_{\ast}] = 0$ e $\varepsilon_{\ast}$ independente dos dados de treino (e, logo, de $\hat{f}(x_{\ast})$).

```math
\mathbb{E}\left[(Y_{\ast} - \hat{f}(x_{\ast}))^2\right] = \left(\text{Bias}(\hat{f}(x_{\ast}))\right)^2 + \text{Var}(\hat{f}(x_{\ast})) + \text{Var}(\varepsilon_{\ast})
```

**Demonstração.**

Antes de iniciar, recordemos as identidades e definições utilizadas nos passos abaixo:
* **Quadrado de três parcelas:** $(a + b + c)^2 = a^2 + b^2 + c^2 + 2ab + 2ac + 2bc$
* **Variância:** $\text{Var}(Z) = \mathbb{E}\left[(Z - \mathbb{E}[Z])^2\right] = \mathbb{E}[Z^2] - (\mathbb{E}[Z])^2$
* **Viés:** $\text{Bias}(\hat{\theta}) = \mathbb{E}[\hat{\theta}] - \theta$

### Passo 1 — Somar e subtrair $\mathbb{E}[\hat{f}(x_{\ast})]$ e substituir $Y_{\ast} = f(x_{\ast}) + \varepsilon_{\ast}$

```math
\begin{aligned}
\mathbb{E}\left[(Y_{\ast} - \hat{f}(x_{\ast}))^2\right]
&= \mathbb{E}\left[\left(Y_{\ast} - \mathbb{E}[\hat{f}(x_{\ast})] + \mathbb{E}[\hat{f}(x_{\ast})] - \hat{f}(x_{\ast})\right)^2\right] \\
&= \mathbb{E}\left[\Big(\underbrace{\varepsilon_{\ast}}_{a} + \underbrace{\big(f(x_{\ast}) - \mathbb{E}[\hat{f}(x_{\ast})]\big)}_{b} + \underbrace{\big(\mathbb{E}[\hat{f}(x_{\ast})] - \hat{f}(x_{\ast})\big)}_{c}\Big)^2\right]
\end{aligned}
```

### Passo 2 — Expandir o quadrado e aplicar a linearidade da esperança

```math
\begin{aligned}
\mathbb{E}\left[(Y_{\ast} - \hat{f}(x_{\ast}))^2\right]
&= \underbrace{\mathbb{E}[\varepsilon_{\ast}^2]}_{(1)}
 + \underbrace{\mathbb{E}\left[\big(f(x_{\ast}) - \mathbb{E}[\hat{f}(x_{\ast})]\big)^2\right]}_{(2)}
 + \underbrace{\mathbb{E}\left[\big(\mathbb{E}[\hat{f}(x_{\ast})] - \hat{f}(x_{\ast})\big)^2\right]}_{(3)} \\
&\quad + \underbrace{2\mathbb{E}\left[\varepsilon_{\ast}\big(f(x_{\ast}) - \mathbb{E}[\hat{f}(x_{\ast})]\big)\right]}_{(4)}
 + \underbrace{2\mathbb{E}\left[\varepsilon_{\ast}\big(\mathbb{E}[\hat{f}(x_{\ast})] - \hat{f}(x_{\ast})\big)\right]}_{(5)} \\
&\quad + \underbrace{2\mathbb{E}\left[\big(f(x_{\ast}) - \mathbb{E}[\hat{f}(x_{\ast})]\big)\big(\mathbb{E}[\hat{f}(x_{\ast})] - \hat{f}(x_{\ast})\big)\right]}_{(6)}
\end{aligned}
```

### Passo 3 — Desenvolver os termos quadráticos (1), (2) e (3)

* **Termo (1) — Erro irredutível:** pela fórmula $\text{Var}(\varepsilon_{\ast}) = \mathbb{E}[\varepsilon_{\ast}^2] - (\mathbb{E}[\varepsilon_{\ast}])^2$ e pela hipótese $\mathbb{E}[\varepsilon_{\ast}] = 0$:

```math
\mathbb{E}[\varepsilon_{\ast}^2] = \text{Var}(\varepsilon_{\ast}) + (\mathbb{E}[\varepsilon_{\ast}])^2 = \text{Var}(\varepsilon_{\ast})
```

* **Termo (2) — Viés ao quadrado:** como $x_{\ast}$ é fixo, $f(x_{\ast})$ é determinístico; além disso, $\mathbb{E}[\hat{f}(x_{\ast})]$ é um valor esperado (constante). Assim, $(f(x_{\ast}) - \mathbb{E}[\hat{f}(x_{\ast})])^2$ é determinístico e sai da esperança ($\mathbb{E}[C] = C$):

```math
\begin{aligned}
\mathbb{E}\left[\big(f(x_{\ast}) - \mathbb{E}[\hat{f}(x_{\ast})]\big)^2\right]
&= \big(f(x_{\ast}) - \mathbb{E}[\hat{f}(x_{\ast})]\big)^2 \\
&= \big(\mathbb{E}[\hat{f}(x_{\ast})] - f(x_{\ast})\big)^2 \\
&= \left(\text{Bias}(\hat{f}(x_{\ast}))\right)^2
\end{aligned}
```

* **Termo (3) — Variância do estimador:** usando $(u - v)^2 = (v - u)^2$, reconhecemos diretamente a definição de variância:

```math
\begin{aligned}
\mathbb{E}\left[\big(\mathbb{E}[\hat{f}(x_{\ast})] - \hat{f}(x_{\ast})\big)^2\right]
&= \mathbb{E}\left[\big(\hat{f}(x_{\ast}) - \mathbb{E}[\hat{f}(x_{\ast})]\big)^2\right] \\
&= \text{Var}(\hat{f}(x_{\ast}))
\end{aligned}
```

### Passo 4 — Mostrar que os termos cruzados (4), (5) e (6) se anulam

* **Termo (4):** como $f(x_{\ast}) - \mathbb{E}[\hat{f}(x_{\ast})]$ é constante, sai da esperança pela linearidade ($\mathbb{E}[C \cdot Z] = C\,\mathbb{E}[Z]$). Como $\mathbb{E}[\varepsilon_{\ast}] = 0$:

```math
2\mathbb{E}\left[\varepsilon_{\ast}\big(f(x_{\ast}) - \mathbb{E}[\hat{f}(x_{\ast})]\big)\right] = 2\big(f(x_{\ast}) - \mathbb{E}[\hat{f}(x_{\ast})]\big)\,\mathbb{E}[\varepsilon_{\ast}] = 2\big(f(x_{\ast}) - \mathbb{E}[\hat{f}(x_{\ast})]\big) \cdot 0 = 0
```

* **Termo (5):** o ruído de teste $\varepsilon_{\ast}$ é independente dos dados de treino e, portanto, independente de $\hat{f}(x_{\ast})$. Pela propriedade da independência ($\mathbb{E}[UV] = \mathbb{E}[U]\mathbb{E}[V]$) e por $\mathbb{E}[\varepsilon_{\ast}] = 0$:

```math
2\mathbb{E}\left[\varepsilon_{\ast}\big(\mathbb{E}[\hat{f}(x_{\ast})] - \hat{f}(x_{\ast})\big)\right] = 2\,\mathbb{E}[\varepsilon_{\ast}]\,\mathbb{E}\left[\mathbb{E}[\hat{f}(x_{\ast})] - \hat{f}(x_{\ast})\right] = 2 \cdot 0 \cdot 0 = 0
```

* **Termo (6):** retirando a constante $f(x_{\ast}) - \mathbb{E}[\hat{f}(x_{\ast})]$ da esperança e aplicando a linearidade no segundo fator (com $\mathbb{E}[\mathbb{E}[\hat{f}(x_{\ast})]] = \mathbb{E}[\hat{f}(x_{\ast})]$):

```math
\begin{aligned}
2\mathbb{E}\left[\big(f(x_{\ast}) - \mathbb{E}[\hat{f}(x_{\ast})]\big)\big(\mathbb{E}[\hat{f}(x_{\ast})] - \hat{f}(x_{\ast})\big)\right]
&= 2\big(f(x_{\ast}) - \mathbb{E}[\hat{f}(x_{\ast})]\big)\,\mathbb{E}\left[\mathbb{E}[\hat{f}(x_{\ast})] - \hat{f}(x_{\ast})\right] \\
&= 2\big(f(x_{\ast}) - \mathbb{E}[\hat{f}(x_{\ast})]\big)\big(\mathbb{E}[\hat{f}(x_{\ast})] - \mathbb{E}[\hat{f}(x_{\ast})]\big) = 0
\end{aligned}
```

### Passo 5 — Conclusão

Reunindo os resultados dos passos 3 e 4:

```math
\mathbb{E}\left[(Y_{\ast} - \hat{f}(x_{\ast}))^2\right] = \left(\text{Bias}(\hat{f}(x_{\ast}))\right)^2 + \text{Var}(\hat{f}(x_{\ast})) + \text{Var}(\varepsilon_{\ast}) \qquad \blacksquare
```

---

### Interpretação

* **Erro redutível:** é a soma $\left(\text{Bias}(\hat{f}(x_{\ast}))\right)^2 + \text{Var}(\hat{f}(x_{\ast}))$.
* **Erro irredutível:** $\text{Var}(\varepsilon_{\ast})$, que depende apenas da aleatoriedade intrínseca do problema.
* **Variância:** quanto nossas estimativas mudam se os dados de treino mudarem. Se o método "cola" nos dados de treino, tem alta variância.
* **Viés:** erro introduzido por $\hat{f}$ pelo fato de sua aproximação a $f$ não ser capaz de capturar todas as nuances de $f$. Métodos lineares estimando modelos não lineares têm viés alto.