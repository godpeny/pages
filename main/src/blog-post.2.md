# Information Theory
Information theory is the mathematical study of the quantification, storage, and communication of information.
A key measure in information theory is entropy.  

Information theory is based on probability theory and statistics, where quantified information is usually described in terms of bits.
One of the most important measures is called entropy, which forms the building block of many other measures.  
Entropy allows quantification of measure of information in a single random variable.
Another useful concept is mutual information defined on two random variables, 
which describes the measure of information in common between those variables, which can be used to describe their correlation. 

The choice of logarithmic base in the following formulas determines the unit of information entropy that is used. A common unit of information is the bit(or shannon), based on the binary logarithm($\log_{2}$). 
Note that an expression of the form $p\log p$ is considered by convention to be equal to zero whenever $p = 0$. This is justified because ${\displaystyle \lim _{p\rightarrow 0+}p\log p=0}$ or any logarithmic base.

## Information Content(= Self-Information = Shannon information)
It is a basic quantity derived from the probability of a particular event occurring from a random variable. It can be interpreted as quantifying the level of "surprise" of a particular outcome.   
As it is such a basic quantity, it also appears in several other settings, such as "the length of a message needed to transmit the event" given an optimal source coding of the random variable.

It is closely related to entropy, which is the expected value of Information Content of a random variable, quantifying how surprising the random variable is "on average".  
In other words, entropy is the average amount of self-information an observer would expect to gain about a random variable when measuring it.

## Bit(=Shannon)
The shannon is sort of unit of information named after Claude Shannon, the founder of information theory.
IEC 80000-13 defines the shannon as the information content associated with an event when the probability of the event occurring is ⁠$\frac{1}{2}$. 

![alt text](images/blog25_information_theory_bit.png)
If you have one bit, you can specify one of two possibilities, usually written 0 and 1.
![alt text](images/blog25_information_theory_bit2.png)
Same thing applying to when $n$ outcomes. In general, if you have $b$ bits, you can indicate one of $2^{b} = n$ values.  
For example, suppose you want to store a letter of the alphabet. There are $26$ letters, so how many bits do you need? With $4$ bits, you can specify one of $16$ values, so that’s not enough. With $5$ bits, you can specify up to $32$ values, so that’s enough for all the letters, with a few values left over.  
Let's see another example. If flip a coin and tell you the outcome. I have given you one bit of information. If I roll a six-sided die and tell you the outcome, I have given you  $\log_2{6}$ bits of information.

In general, if the number of outcome is $N$, then the outcome contains  $\log_2{𝑁}$ bits of information.

### Relationship With Self-Information
The Bit is unit of self-information. If you measure self‐information using a base‐$2$ logarithm, then the unit is the “bit.”   
Recall that if the number of outcome is $N$, then the outcome contains $\log_2{𝑁}$ bits of information.  
Equivalently, if the probability of the outcome is $p = \frac{1}{N}$, then the information content is $\log_2{\frac{1}{p}} = - \log_2{p} ( = \log_2{N} )$.  
This quantity is called the self-information of the outcome. It measures how surprising the outcome is, which is why it is also called surprisal. 

For example, if your horse has only one chance in $16$ of winning, and he wins, you get $4$ bits of information (along with the payout). But if the favorite wins $75$% of the time, the news of the win contains only $0.42$ bits.

## Axioms of Information Content
Claude Shannon's definition of self-information has to meet below axioms.

1. An event with probability 100% is perfectly unsurprising and yields no information.
2. The less probable an event is, the more surprising it is and the more information it yields.
3. If two independent events are measured separately, the total amount of information is the sum of the self-informations of the individual events.

## Definition of Information Content
Given a real number $b > 1$ and an event $x$ with probability $P$, the information content is defined as follows:
$$
{\displaystyle \mathrm {I} (x):=-\log _{b}{\left[\Pr {\left(x\right)}\right]}=-\log _{b}{\left(P\right)}.}
$$
Above is a unique function of probability that meets the three axioms, up to a multiplicative scaling factor. 
Note that the base $b$ corresponds to the scaling factor above and different choices of base $b$ correspond to different units of information.  
(e.g., when $b = 2$, the unit is the shannon.)

## Entorpy
Entorpy is the expected information content of measurement of $X$.  
It  measures the expected amount of information earned by identifying the outcome of a random trial.  
In other words, Entropy implies that rolling a die has higher entropy than tossing a coin because each outcome of a die toss has smaller probability $\frac{1}{6}$ than each outcome of a coin toss $\frac{1}{2}$.

Said differently, the entropy of $X$ is simply the average self-information over all of the possible outcomes of $X$.  Intuitively, since self-information describes the degree of surprise of an event, the entropy of a random variable tells us, on average, how surprised we are going to be by the outcome of the random variable.

### Relationship of Entropy and Information Content
Entropy of the random variable $X$ can be defined as below.
$$
{\displaystyle {\begin{alignedat}{2}\mathrm {H} (X)&=\sum _{x}{-p_{X}{\left(x\right)}\log {p_{X}{\left(x\right)}}}\\&=\sum _{x}{p_{X}{\left(x\right)}\operatorname {I} _{X}(x)}\\&{\overset {\underset {\mathrm {def} }{}}{=}}\ \operatorname {E} {\left[\operatorname {I} _{X}(X)\right]},\end{alignedat}}}
$$
It is equal to the expected information content of measurement of $X$.

#### Self-Information
Claude Shannon's definition of self-information was chosen to meet several axioms:

- An event with probability 100% is perfectly unsurprising and yields no information.
- The less probable an event is, the more surprising it is and the more information it yields.
- If two independent events are measured separately, the total amount of information is the sum of the self-informations of the individual events.

즉, 확률이 작을수록 정보량(Self-information = $\operatorname {I} _{X}(x)$)은 더 커집니다. 예를 들어, 친구가 "동전을 던졌더니 앞면이 나왔어." 라고 하면 "그럴 수도 있지." 입니다. 반면 "주사위를 던졌더니 정확히 4가 나왔어." 는 가능한 경우가 6개 중 하나라 더 특정한 정보입니다. 이를통해 확률이 작을수록 더 많은 정보를 알려줌을 알 수 있습니다.

Formally, given a discrete random variable $X$ with probability mass function $p_{X}{\left(x\right)}$ the self-information of measuring $X$ as outcome $x$ is defined as following.
$$
\operatorname {I} _{X}(x):=-\log {\left[p_{X}{\left(x\right)}\right]}=\log {\left({\frac {1}{p_{X}{\left(x\right)}}}\right)}
$$
Also note that there are various notations for self-information.  
$$I_{X}(x), h_{X}(x), I(X;Y), H(X), \cdots $$


## Perplexity
Perplexity is a measure of uncertainty in the value of a sample from a discrete probability distribution. The larger the perplexity, the less likely it is that an observer can guess the value which will be drawn from the distribution.

The perplexity PP of a discrete probability distribution p is a concept widely used in information theory, machine learning, and statistical modeling.
$$
{\displaystyle {\mathit {PP}}(p)=\prod _{x}p(x)^{-p(x)}=b^{-\sum _{x}p(x)\log _{b}p(x)}}
$$
Where $x$ ranges over the events, where $0^{−0}$ is defined to be $1$, and where the value of $b$ does not affect the result. $b$ can be chosen to be $2, 10, e$, or any other positive value other than $1$.

The logarithm $\log PP(p)$ is the entropy of the distribution. It is expressed in bits if the base of the logarithm is $2$, and it is expressed in nats if the natural logarithm is used.

Perplexity of a random variable $X$ may be defined as the perplexity of the distribution over its possible values $x$. It can be thought of as a measure of uncertainty or "surprise" related to the outcomes.

For example, the perplexity of a fair coin toss is $2$, and that of a fair die roll is $6$. Generally, for a probability distribution with exactly $N$ outcomes each having a probability of exactly $\frac{1}{N}$, the perplexity is simply $N$.

### Perplexity vs Entropy
Given a discrete random variable, $X$, perplexity is defined as,
$$
\mathrm{Perplexity}(X) = 2^{H(X)}, 
H(X)= -\sum_{i=1}^{K}\frac{1}{K}\log_2\frac{1}{K}
$$
where $H(X)$ is the entropy of $X$.

#### Reason for using Perplexity
Perplexity is often used instead of entropy due to the fact that it is arguably more intuitive to our human minds than entropy. Note that entropy describes the number of bits needed to encode random samples from a distribution, which one may argue is already intuitive. However if I tell you that a given random variable has an entropy of 7, how should you feel about that at a gut level?

Arguably, perplexity provides a more human way of thinking about the random variable’s uncertainty and that is because the perplexity of a uniform, discrete random variable with K outcomes is K (see the Proof to following)!.

<b> Proof </b>  
$$
\textbf{Theorem.}
\text{ Given a discrete uniform random variable }
X \sim \mathrm{Cat}(p_1,p_2,\ldots,p_K)
\text{ where } \forall i,j \in [K],\;
p_i=p_j=\frac{1}{K},
\text{ it holds that the perplexity of } X \text{ is } K. \\[10pt]
\begin{aligned}
\mathrm{Perplexity}(X)
&:= 2^{H(X)} \\
&= 2^{-\sum_{i=1}^{K}\frac{1}{K}\log_2\frac{1}{K}} \\
&= 2^{-K\cdot\frac{1}{K}\log_2\frac{1}{K}} \\
&= 2^{-\log_2\frac{1}{K}} \\
&= K.
\end{aligned}
$$

즉, 확률이 균등한 상황에서 퍼플렉서티 값은 우리가 선택해야 하는 '경우의 수($K$)' 그 자체와 같다"는 사실이 완벽하게 증명됩니다. 이 공식 덕분에 퍼플렉서티가 인간에게 '선택지의 개수(선택지 $K$개 중에서 찍어야 하는 상황)'로 변환해 주기 때문에, 인간의 두뇌가 불확실성의 체급을 훨씬 더 쉽고 직관적으로 느낄 수 있게 해줍니다.  
자연어 처리(NLP) 모델에서 퍼플렉서티가 자주 쓰이는 이유도 이 때문입니다. "이 모델의 PPL(Perplexity)이 10이다"라는 말은, 모델이 다음 단어를 예측할 때 평균적으로 10개의 후보 단어 사이에서 헷갈려하고 있다는 뜻이 되므로 모델의 성능을 직관적으로 평가하기 아주 좋습니다.

Reference: https://mbernste.github.io/posts/perplexity/

## Cross Entropy
The cross-entropy between two probability distributions $p$ and $q$, over the same underlying set of events, measures the average number of bits needed to identify an event drawn from the set when the coding scheme used for the set is optimized for an estimated probability distribution $q$, rather than the true distribution $p$.

The cross-entropy of the distribution $q$ relative to a distribution $p$ over a given set is defined as follows:
$$
{\displaystyle H(p,q)=-\operatorname {E} _{p}[\log q],}
$$
Where ${E} _{p}$ is expected value respect to the distribution $p$.

The definition may be formulated using the Kullback–Leibler divergence 
${\displaystyle D_{\mathrm {KL} }(p\parallel q)}$, which represents the divergence of $p$ from $q$ (also known as the relative entropy of 
$p$ with respect to $q$).

$$
{\displaystyle H(p,q)=H(p)+D_{\mathrm {KL} }(p\parallel q)}
$$
Where $H(p)$ is the entropy of $p$.

For discrete probability distributions $p$ and $q$, 
$$
{\displaystyle H(p,q)=-\sum _{x\in {\mathcal {X}}}p(x)\,\log q(x)} 
$$

Similarly, for continuous distributions,
$$
{\displaystyle H(p,q)=-\int _{\mathcal {X}}P(x)\,\log Q(x)\,\mathrm {d} x.} 
$$
Where $P$ and $Q$ be probability density functions of $p$ and $q$.

### Maximum Likeliihood Estimation, KL Divergence and Cross Entropy
https://medium.com/intro-to-artificial-intelligence/the-link-between-maximum-likelihood-estimation-mle-and-cross-entropy-599cc1414753

https://medium.com/@mrthinger/kl-divergence-vs-cross-entropy-exploring-the-differences-and-use-cases-3f3dee58c452


### Cross Entropy Loss vs Negative Log Likelihood
Cross entropy is negative log likelihood.  
It is because minimizing cross entropy is same as maximizing  log likelihood.

### Cross Entropy Loss
https://www.geeksforgeeks.org/what-is-cross-entropy-loss-function/
https://stackoverflow.com/questions/41990250/what-is-cross-entropy
https://jmlb.github.io/ml/2017/12/26/Calculate_Gradient_Softmax/


### Gradient of Cross Entropy Loss

#### Gradient of Cross Entropy Loss w.r.t. input of softmax 
$$
\frac{\partial L}{\partial \mathbf{z}} = \mathbf{a} \odot \left( \mathbf{g} - \mathbf{a}^\top \mathbf{g} \right)
$$

https://hyunw.kim/blog/2017/10/27/KL_divergence.html
https://en.wikipedia.org/wiki/Cross-entropy

## Entropy vs Cross-Entropy vs Cross-Entropy Loss
<b> Entropy </b>  
Entropy is a measure of uncertainty or information content in a probability distribution.
(The uncertainty in the true distribution)
$$
H(p) = - \sum_{x} p(x) \log p(x)
$$
When random variable $X$ follows distribution $p(x)$.

<b> Cross-Entropy </b>  
Cross-entropy measures how well one probability distribution $q(x)$ approximates another distribution $p(x)$.
(mismatch between true distribution $p$ and predicted distribution $q$)
$$
H(p, q) = - \sum_{x} p(x) \log q(x)
$$
When $p(x)$ is the true distribution (e.g., actual labels in classification). $q(x)$ is the estimated distribution (e.g., model’s predicted probabilities).

<b> Cross-Entropy Loss </b>  
In machine learning, we use cross-entropy as a loss function for classification.
(the practical implementation of cross-entropy in ML, usually with one-hot)
$$
L = - \sum_{c=1}^{C} y_{i,c} \log q_{i,c} \\[5pt]
L = - \log q_{i,\text{true}}
$$
The second one is reduced form (when $y_{i,c}=1$ only for the true class).

## Information Gain
Remind that, the KL divergence is a type of statistical distance measure of how much a model probability distribution $Q$ is different from a true probability distribution $P$.  
Mathematically, it is defined as
$$
{\displaystyle D_{\text{KL}}(P\parallel Q)=\sum _{x\in {\mathcal {X}}}P(x)\ \log \left({\frac {\ P(x)\ }{Q(x)}}\right).}
$$

In broader contexts, information gain can be used as a synonym for either Kullback–Leibler divergence or mutual information, but in the narrow meaning, information gain refers to the conditional expected value of the Kullback–Leibler divergence of the univariate probability distribution of one variable from the conditional distribution of this variable given the other one.  
The information gain of a random variable $X$ obtained from an observation of a random variable $A$ taking value $a$ is defined as below.
$$
{\displaystyle {\mathit {IG}}(X,a)=D_{\text{KL}}{\bigl (}P_{X\mid a}\parallel P_{X}{\bigr )}}
$$
In other words, IG is the KL divergence of $\displaystyle P_{X}(x)$ (the prior distribution for $X$) from $\displaystyle P_{X\mid a}(x)$ (the posterior distribution for $X$ given $A=a$).

The expected value of the information gain is the mutual information ($I(X;A)$).
$$
\displaystyle \operatorname {E} _{A}[{\mathit {IG}}(X,A)]=I(X;A)
$$
It can be interpreted as the reduction in the entropy of $X$ achieved by learning the state of the random variable $A$.

<b>Information Gain </b>  
Information gained from one observation. (specific value of $A$)  
“How much information did I gain about $X$ from this specific answer of $A=a$?"

<b> Expected Information Gain </b>  
The average information you expect to gain by knowing $A$.  
"On average, how informative is $A$ about $X$?"

### Expected Information Gain
The expected information gain is the reduction in information entropy Η from a prior state to a state that takes some information as given:
$$
\displaystyle IG(T,a)=\mathrm {H} {(T)}-\mathrm {H} {(T|a)} \\[5pt]
$$
Where $\mathrm {H}(T)$ is entropy as a measure of uncertainty of a random variable $T$ and
$\displaystyle \mathrm {H} {(T|a)}$ is the conditional entropy of $T$ given the value of attribute $a$.  
By learning (or assuming) $a$ about $T$, our uncertainty about $T$ is reduced (= $IG(T,a)$ is positive), unless of course, $T$ is independent of $a$, in which case $\mathrm {H} (T|a)=\mathrm {H} (T)$ meaning $IG(T,a)=0$.

### Usage of Information Gain
IG is used in decision trees to quantify the effectiveness of a feature in splitting the dataset into classes. <b>It calculates the reduction in entropy (uncertainty) of the target variable (class labels) when a particular feature is known.</b>  
In simpler terms, Information Gain helps us understand how much a particular feature contributes to making accurate predictions in a decision tree. <b>Features with higher Information Gain are considered more informative and are preferred for splitting the dataset, as they lead to nodes with more homogenous classes.</b>

### Example of Information Gain
Information gain is the reduction in entropy produced from partitioning a set with attributes $a$ and finding the optimal candidate that produces the highest value:
$$
\displaystyle {\text{IG}}(T,a)=\mathrm {H} {(T)}-\mathrm {H} {(T|a)}
$$
where $T$ is a random variable and $\displaystyle \mathrm {H} {(T|a)}$ is the entropy of $T$ given the value of attribute $a$.  

Simply speaking,b the more the Entropy being reduced after splitting (that is, the more the dataset being clear after splitting, or says, the information gained by split), the more the Information Gain.

Check below example for better understanding.
<img src="images/blog2_information_gain.png" alt="Information Gain" width="400"/>

The Entropy of our initial dataset is following.
$$
\begin{aligned}H &= - (0.3 * \log_2 0.3 + 0.7 * \log_2 0.7) &\approx 0.88 \end{aligned}
$$

After split, changed into following.
$$
\begin{aligned}H_{Weather = Sunny} &= - (\frac{25}{35} * \log_2\frac{25}{35} + \frac{10}{35} * \log_2 \frac{10}{35})     &\approx 0.86 \end{aligned} \\[5pt]
\begin{aligned}H_{Weather = Rainy} &= - (\frac{5}{65} * \log_2\frac{5}{65} + \frac{60}{65} * \log_2 \frac{60}{65})    &\approx 0.39 \end{aligned}
$$
Note that the IG of a split equals the original entropy minus the weighted sum of the sub-entropies, with the weights equal to the proportion of data samples being moved to the sub-datasets.
$$
IG_{split} = H - (\sum \frac{|D_j|}{|D|} * H_{j})
$$
- $D$ is the original dataset/
-  $D_j$ is the $j$-th sub-dataset after being split.
- $|D|$ and $|D_j|$ are the numbers of samples belong to the original dataset and the sub-dataset, respectively.
- $H_{j}$ is the Entropy of the $$j$-th sub-dataset.

Therefore, the Information Gain using can be calculated as below.
$$
\begin{aligned}IG_{Weather} &= H - (\sum \frac{|D_j|}{|D|} * H_{j})  \\                          &= H - (\frac{35}{100} H_{Weather = Sunny} + \frac{65}{100} H_{Weather = Rainy}) \\                          &\approx 0.88 - 0.55 \\                          &\approx 0.33\end{aligned}
$$


### Information Gain Ratio
The information gain ratio is the ratio between the information gain and the split information value: 
$$
{\displaystyle {\text{IGR}}(T,a)={\text{IG}}(T,a)/{\text{SplitInformation}}(T)}
$$

### Relative Information Gain (RIG)
https://arxiv.org/pdf/2510.04277 
https://www.emergentmind.com/topics/relative-information-gain

```python
ctr     = clip(val_clk_sum / val_imp_sum, 1e-6, 1-1e-6)     # 실제 CTR
entropy = -(ctr·log(ctr) + (1-ctr)·log(1-ctr))               # 라벨 entropy H(Y)
val_rig = 1 - val_log_loss / entropy
```

정보이론에서 RIG는 라벨(클릭 여부)이 가진 불확실성 중 피처로 줄인 비율입니다.

- entropy H(Y): 정보가 없을 때 클릭 여부의 불확실성입니다. 평균 CTR만 예측하는 상수 모델의 log loss와 같습니다.
- log loss: 피처를 보고 예측한 뒤에도 남은 불확실성입니다. 참 조건부 entropy H(Y|X)를 모델로 추정한 값입니다.
- 정보 이득 IG = I(X;Y) = H(Y) − H(Y|X): 피처 X를 알아서 줄어든 불확실성, 즉 X가 Y에 대해 가진 정보량(상호정보량)입니다. 실제 계산에서는 entropy − log loss로 추정합니다.
- RIG = IG / H(Y) = 1 − log loss / entropy: 정보 이득을 원래 불확실성 H(Y)로 나눈 상대값입니다. 정보 이득이 원래 불확실성의 몇 %인지를 나타냅니다.

#### 해석
- RIG가 0이면 평균 CTR만 쓰는 모델과 같고, 1이면 완벽한 예측입니다. 음수면 상수 모델보다 못한 것으로, 주로 calibration 오류 때문입니다.
- 모델이 불완전한 만큼 log loss가 커지므로, RIG는 피처가 가진 정보량의 하한입니다. 같은 데이터에서 RIG가 높을수록 참 분포에 가까운 모델입니다.
- IG 원래 값은 CTR 수준에 따라 크기가 달라집니다. H(Y)로 나눠 정규화했기 때문에 CTR 수준이 다른 데이터끼리도 비교할 수 있습니다.

## Mutual Information
### Relation to Kullback–Leibler divergence
The mutual information is equal to the total entropy for an attribute if for each of the attribute values a unique classification can be made for the result attribute.  
$$
\displaystyle IG(T,a)=\mathrm {H} {(T)}-\mathrm {H} {(T|a)}
$$
When $IG$ is expected information gain (= mutual information).
Above equiation means that if each value of attribute $a$ perfectly predicts the class, then,
$$
\mathrm {H} {(T|a)} = 0
$$
It is because no uncertainty remains once you know $a$. So the information gain equals the total entropy of the target.

## Information Bottleneck Method
Information Bottleneck Method 는 주어진 데이터에서 불필요한 정보는 버리고 중요한 정보만 남기는 '압축'과 '정확성' 사이의 최적의 균형을 찾는 것을 목표로 합니다. 즉, 압축과 정확성의 트레이드오프로 어떤 확률 변수 $X$ (입력 데이터)와 우리가 관찰하고자 하는 관련 변수 $Y$(타겟/출력 데이터)가 결합 확률 분포 $p(X,Y)$ 로 주어졌을 때, $X$를 압축하여 새로운 표현인 $T$를 만듭니다. 이때 데이터 $X$를 무작정 압축하면 정보가 손실되어 $Y$를 예측하는 데 필요한 정확도가 떨어지게 됩니다. 반대로 정확도를 높이려면 데이터를 덜 압축해야 하므로 복잡성이 증가합니다. 정보 병목 방법은 이 둘 사이의 최적의 균형점(Trade-off)을 찾는 수학적 프레임워크입니다.  

입력 데이터(X)의 원본 정보는 최대한 버리면서도($I(X;T)$ 최소화), 타겟 변수(Y)를 예측하는 데 필요한 핵심 정보는 최대한 보존하는($I(T;Y)$ 최대화)" 최적의 압축 모델 $p(t|x)$를 찾는 과정을 수식으로 나타내면 아래와 같습니다. 
$$\inf_{p(t|x)} (I(X;T) - \beta I(T;Y))$$
- $I(X;T)$: 입력 데이터 $X$ 와 압축된 표현 $T$ 사이의 Mutual Information 입니다. 이 값이 클수록 $T$가 $X$의 정보를 많이 가지고 있다는 뜻이며, 데이터를 덜 압축했다는 의미(높은 복잡도)가 됩니다.
- $I(T;Y)$: 압축된 표현 $T$와 타겟 변수 $Y$ 사이의 상호 정보입니다. 이 값이 클수록 압축된 데이터 $T$가 $Y$에 대한 핵심 정보를 많이 담고 있어 예측 정확도가 높다는 뜻입니다. 수식에서는 앞에 마이너스가 붙어 있으므로, 전체 수식을 최소화하려면 이 항목은 최소화 되어야 합니다.
- $\beta$: 두 목표 사이의 가중치를 조절하는 Lagrange multiplier 입니다. $\beta$ 값을 조절함으로써, 데이터를 더 강하게 압축할지(복잡성 최소화) 아니면 Y를 예측하기 위한 정보를 더 많이 남길지(정확도 최대화)를 결정하게 됩니다.

Reference: https://en.wikipedia.org/wiki/Information_bottleneck_method