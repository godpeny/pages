# Transformers
## Motivation
Seq2seq model is fundamentally RNN based sequential model which means the model has to ingest the input one token(word) at a time. 
So each unit was like a bottleneck to the flow of information. Simply speaking, in order to compute the final unit (of encoder, for example), you first have to compute the outputs of all of the units that come before. Plus, with GRU/LSTM applied to cope with vanishing gradient problem, the complexity of model increased. 

Transformers architecture allow you to to run a lot more of computation of units for an entire sequence in parallel. In fact in ingests an entire input sentence all at the same time rather than processing then one at a time. Also, transformer have the advantage of having no recurrent units, therefore requiring less training time than earlier recurrent neural architectures (RNNs) such as long short-term memory (LSTM), because there are less parameters to train. 

## Intuition
The major innovation of transformers architecture is combining the use of attention-based representation and convolutional neural network (CNN) style of processing.
<img src="images/blog16_transformers_intuition.png" alt="Transformer Intuition" width="400"/>  
As you can see from the above spicture, unlike RNN based seq2seq models, attransformers take input of a lot of words(pixels) and compute representation for them in parallel.  
Also note that there are two key ideas in transformers, which are <b> Self-Attention </b> and 
<b> Multi-Head Attention </b>.

## Preliminary
### Decoder-only Models vs Encoder-Decoder Models
디코더 전용(Decoder-only) 모델과 인코더-디코더(Encoder-decoder) 모델은 머신러닝에서 시퀀스 기반 작업을 처리하는 데 사용되는 두 가지 일반적인 아키텍처입니다. 핵심적인 차이점은 입력을 처리하고 출력을 생성하는 방식에 있습니다. 인코더-디코더 모델은 별도의 컴포넌트를 사용하여 먼저 입력을 이해(인코더)한 다음 출력을 생성(디코더)합니다. 반면, 디코더 전용 모델은 이러한 단계를 하나의 컴포넌트로 결합하여 출력을 직접 생성하며, 이때 입력 자체를 생성 과정의 일부로 활용하는 경우가 많습니다.

#### Decoder-only Models
디코더 전용 모델은 인코더를 제거하여 아키텍처를 단순화했습니다. GPT-3나 LLaMA 같은 모델들은 이전 토큰들을 기반으로 한 번에 하나의 토큰을 예측하는 자기회귀(Autoregressive) 방식으로 출력을 생성합니다. 이 모델들은 입력을 출력 생성 과정의 일부로 취급합니다.

예를 들어, "프랑스어로 번역해줘: 'Hello'"라는 프롬프트가 주어지면, 모델은 별도의 인코딩 단계 없이 토큰별로 번역을 곧바로 생성합니다. 이 방식은 마스크드 셀프 어텐션(Masked self-attention)에 크게 의존하는데, 이는 시퀀스 내의 각 토큰이 오직 이전 토큰들만 참조하도록 보장합니다. 챗봇이나 코드 완성 같은 텍스트 생성에는 매우 효율적이지만, 정보를 전체적(양방향)으로 처리하기보다 순차적으로 처리하기 때문에 입력을 양방향에서 이해해야 하는 작업에서는 성능이 떨어질 수 있습니다.

#### Encoder-Decoder Models
인코더-디코더 아키텍처는 번역이나 요약과 같이 입력과 출력의 시퀀스가 서로 뚜렷하게 구별되는 작업을 위해 설계되었습니다. 인코더는 입력(예: 프랑스어 문장)을 처리하여 압축된 표현(흔히 '컨텍스트 벡터'라고 함)으로 만듭니다. 그런 다음 디코더는 이 표현을 사용하여 출력 시퀀스(예: 영어 번역본)를 생성합니다.

예를 들어, 오리지널 트랜스포머(Transformer) 모델은 입력을 분석하기 위해 셀프 어텐션(Self-attention)을 갖춘 인코더를 사용하고, 생성을 위해 셀프 어텐션과 크로스 어텐션(인코더의 출력에 대한 어텐션)을 모두 갖춘 디코더를 사용합니다. BART나 T5 같은 모델들이 이러한 설계를 따르고 있으며, 덕분에 구조화된 출력을 생성하기 전에 입력을 깊이 있게 이해해야 하는 작업에 매우 효과적입니다. 이러한 컴포넌트의 분리는 입력과 출력 간의 복잡한 매핑을 처리할 수 있게 해주지만, 두 개의 컴포넌트를 모두 사용하기 때문에 연산 오버헤드(비용)가 증가합니다.

#### When to Use?
인코더-디코더 모델은 서로 다른 언어 간의 번역이나 주어진 문맥에서 질문에 답하는 등 입력과 출력의 구조나 의미가 크게 다를 때 뛰어난 성능을 발휘합니다. 이 모델의 2단계 프로세스는 생성을 시작하기 전에 모델이 입력을 완전히 '이해'하도록 보장합니다.

디코더 전용 모델은 텍스트 이어 쓰기나 지시어 이행(Instruction following)처럼 입력과 출력이 긴밀하게 연결되어 있는 작업에 더 적합합니다. 이해와 생성 과정을 하나로 병합하여 생성 워크플로우를 효율화하기 때문입니다. 예를 들어, 코드 생성을 위해 GPT-3를 미세조정(Fine-tuning)하는 작업은 매우 잘 작동하는데, 입력(코드를 설명하는 주석)과 출력(코드 자체)이 강력하게 결합되어 있기 때문입니다.

두 아키텍처 중 하나를 선택하는 것은 대개 작업의 복잡성과 컴퓨팅 자원의 제약에 따라 달라집니다. 인코더-디코더는 복잡한 매핑에 대한 정밀함을 제공하는 반면, 디코더 전용은 생성 위주의 작업에서 효율성을 최우선으로 합니다.

Reference: https://milvus.io/ai-quick-reference/what-are-decoderonly-models-vs-encoderdecoder-models 

### Self-Attention (Intra-attention)
Self-attention is an attention mechanism relating different positions of a single sequence in order to compute a representation of the sequence. Check LSTMN for further understanding of self-attention alogirhtm, it is one of early implementation form of self-attention (based on RNN). 

In self-attention, because queries, keys, and values all originate from the same input sequence $X$, we get each (Q,K,V) matrices from embedding multiplied by the weight matrices.
$$
Q = K = V = X, \\[5pt]
\text{head}_i = \text{Attention}(Q W_i^Q, \; K W_i^K, \; V W_i^V)
= \text{Attention}(X W_i^Q, \; X W_i^K, \; X W_i^V)
$$

<img src="images/blog16_transformers_self_attention.png" alt="Transformer Intuition" width="400"/>    

Above image shows that original vector embeddings for the tokens of an input sentence are multiplied by $Q$, $K$ and $V$ weight matrices to yield their respective $Q$, $K$ and $V$ vectors.

#### Query, Key and Value (Q,K,V) concept of Attention
One implementation of self-attention was from “Attention is All You Need” paper. The paper articulated its attention mechanism by using the terminology of a relational database: queries, keys and values. 
- Query: The query vector represents the information a given token is seeking.
- Key: The key vectors represent the information that each token contains. Alignment between query and key is used to compute attention weights.
- Value: The value vector applies the attention-weighted information from the key vectors. 
  - Contributions from keys that are strongly aligned with a query are weighted more heavily.
  - Contributions from keys that are not relevant to a query will be weighted closer to zero.

##### Key and Value
<b> Before Transformers(Bahdanau, Luong attention)</b>  
The encoder hidden states served both as keys and values. So key = value = encoder hidden state.

<b> Transformers </b>
- key: used only to compute attention scores.
- value: contains the content that actually gets combined and passed forward.

In implementation, key and value use differemt matrices.

#### Attention vs Self-Attention
<b>Attention</b>  
Across different sequences (e.g.,encoder–decoder). So the encoder hidden states from the source sentence is one sequence(Keys/Values) and the decoder state while generating is another sequence(Query).

<b>Self-Attention</b>  
In self-attention (e.g. Transformer encoder), queries, keys, and values all come from the same sequence.

In summary, 
- (general) Attention
  - cross-sequence (decoder ↔ encoder).
- Self-attention
  - within-sequence (tokens ↔ tokens in the same sentence).

### Addictive Attention and Dot Product Attention
https://www.ibm.com/think/topics/attention-mechanism

#### Addictive Attention
<img src="images/blog4_attention_architecture.png" alt="Model architecture" width="200"/>  

Above image shows the Badhanau’s attention mechanism, which is one of addictive attention model implementing. It is trying to generate the $t$-th target word $y_t$ given a source sentence $(x_1, x_2, \cdots, x_T)$. In this context, applying $(Q,K,V)$ terminology, the decoder hidden state at each timestep of the translated sentence($s_t$) is the equivalent of a query vector(Q) and the encoder hidden state at each step in the source sentence($h_t$) is the equivalent of a key vector (and also value vector). (K,V)  
Alignment scores are then determined by a simple feedforward neural network, the attention layer, jointly trained with the rest of the model. This attention layer comprises up to three subsets of learnable model weights: query weights for the hidden decoder states ($W_q$), key weights for hidden encoder states ($W_k$) and value weights to scale the final output ($W_v$).

##### Details of Addictive Attention
Let's see how additive attention works with the formula from Badhanau’s attention mechanism. (also why it is 'addictive' attention)  
$$
e_{ij} = a(s_{i-1}, h_j) =  v_a^{\top} \tanh \left( W_a s_{i-1} + U_a h_j \right), \\[5pt]
\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k=1}^{T_x} \exp(e_{ik})}, \\[5pt]
c_i = \sum_{j=1}^{T_x} \alpha_{ij} h_j, \quad
$$
- $h$: the hidden state of encoder. It is key vector (also value vector).
- $s$: the hidden state of deocder. It is query vector.
- $W_a$: query weight ($= W_q$).
- $U_a$: key weight ($= W_k$).
- $v_a$: value weight ($=w_v$). 
- $e = a$: alignment model.
- $\alpha$: weight. So $\alpha_{ij}$ be a probability that the target word $y_i$ is aligned to, or translated from, a source word $x_j$.

Above equation is how alignment model of Badhanau’s attention mechanism. 
1. The query vector (multiplied by $W_q$) is <b>added</b> to a key vector (multiplied by $W_k$).  
<b>If they are aligned, adding them together will yield a large value. If they’re irrelevant to one another, adding them together will yield a small value or negative value.</b>
2. The resulting number is input to a $\tanh$ activation function, then the output of the function is multiplied by the value weights $W_v$.
3. The output of $ v_a^{\top} \tanh \left( W_a s_{i-1} + U_a h_j \right)$ yields the alignment score between the query vector and that key vector.
4. The alignment score is then input to a softmax function, which yields an attention weight for that key vector, $h$.


Then, the context vector from alignment model is used to implement the hidden state $s_i$ of the decoder
$$
s_i = f(s_{i-1}, y_{i-1}, c_i) = (1 - z_i) \circ s_{i-1} + z_i \circ \tilde{s}_i,
$$

#### Dot Product Attention
<img src="images/blog16_dot_product_attention.png" alt="Model architecture" width="250"/>  
<img src="images/blog16_dot_product_attention2.png" alt="Model architecture" width="250"/>    

Dot product attention has a new alignment score function that used multiplication instead of addition. It also skips $\tanh$ function and calculate the similarity between hidden state vectors by using their dot product. The left one is global dot product attention and the right one is local dot product attention mechanism. Let's check the terminology used in the picture.
- $\tilde{\boldsymbol{h}}_t $: attention vector that fed through the softmax layer to produce the predictive distribution. It is the final hidden state that contains all the information to predict the next word.  
(현재 타겟 단어 예측을 위해 사용되는 '어텐션이 적용된' 새로운 히든 스테이트)
- $\mathbf{h}_t$: the current targeting hidden state.  
(디코더 LSTM의 현재시간 $t$ 때 상위 레이어 히든 스테이트. 이전까지의 타겟 단어 정보와 디코더의 내부 상태를 담고 있다.)
- $\bar{\mathbf{h}}_s$: each source hidden states.
- $\mathbf{c_t}$: the source-side context vector. (소스 문장의 정보를 요약)
- $\mathbf{a}_t$: a variable-length alignment vector(also called weight vector), whose size equals the number of time steps on the source side. 

Luong attention suggest various alignment functions, but we will lookt at just the 'dot' function.
$$
\mathrm{score}(\mathbf{h}_t, \bar{\mathbf{h}}_s) =
\begin{cases}
    \mathbf{h}_t^\top \bar{\mathbf{h}}_s \qquad \text{(dot)} \\
    \mathbf{h}_t^\top \mathbf{W}_a \bar{\mathbf{h}}_s \qquad \text{(general)} \\
    \mathbf{v}_a^\top \tanh \left( \mathbf{W}_a \left[ \mathbf{h}_t; \bar{\mathbf{h}}_s \right] \right) \qquad \text{(concat)}
\end{cases}
$$

This alignment(score) function is used to make wegiht vector $\mathbf{a}_t$ as follows.
$$
\mathbf{a}_t(s) = \operatorname{align}(\mathbf{h}_t, \bar{\mathbf{h}}_s)
= \frac{\exp(\text{score}(\mathbf{h}_t, \bar{\mathbf{h}}_s))}{\sum_{s'} \exp(\text{score}(\mathbf{h}_t, \bar{\mathbf{h}}_{s'}))}
$$
Then, a global context vector $\mathbf{c_t}$ is computed as the weighted average, according to $\mathbf{a}_t(s)$, over all the source states.
$$
\mathbf{c_t} = \sum^{N} \mathbf{a}_t(s) \, \bar{\mathbf{h}}_s
$$
Finally, using context vector and targetting hidden state, make the attention vector and fed through the softmax layer to produce the predictive distribution.
$$
\tilde{\boldsymbol{h}}_t = \tanh(\mathbf{W}_c[\boldsymbol{c}_t; \boldsymbol{h}_t]) \\[5pt]
p(y_t | y_{<t}, x) = \operatorname{softmax}(\mathbf{W}_s \tilde{h}_t)
$$

Applying (Q,K,V) terminology, 
1. Q vector is $\mathbf{h}_t$ and K vector is $\bar{\mathbf{h}}_s$. 
2. They are aligned and the similarity between hidden state vectors is calculated by using their dot product($\mathbf{h}_t^\top \bar{\mathbf{h}}_s $). That is, <b>if a query and key are similar in meaning to one another, multiplying them will yield a large value. If they are not well aligned, their dot product will be small or negative, and the subsequent softmax function will result in a small attention weight.</b>
3. In practice, multiplication is much faster and more computationally efficient for neural networks than additive operations, as it can implemented in fewer steps by using matrix multiplication.

Similar to addictive attention model, the context from alignment model is used to implement the hidden state of the decoder $\mathbf{h}_t$. 

##### Local Dot Proudct Attention
Local attention is little modified as it  selectively focuses on a small window of context. First generates an aligned position $p_t$ for each target word at time $t$. The context vector $c_t$ is then derived as a weighted average over the set of source hidden states within the window
$[pt−D, pt+D]$ where $D$ is empirically selected. So the local alignment vector $\mathbf{a}_t$ is now fixed-dimensional, $\in \mathbb{R}^{2D+1}$.

There are two variants of the mechanism in original Luong paper.  

<b> local-m </b>  
Set $pt = t$ assuming that source and target sequences are roughly monotonically aligned. It is the same as the global model except that the
vector at is fixed-length and shorter.

<b> local-p </b>
It is similar to the local-m model except that dynamically compute $p_t$ and use a truncated Gaussian distribution to modify the original alignment weights align as shown below.
$$
p_t = S \cdot \operatorname{sigmoid}(v_p^\top \tanh(\mathbf{W_p h_t})), \\[5pt]
\mathbf{a}_t(s) = \operatorname{align}(\mathbf{h}_t, \bar{\mathbf{h}}_s) \exp \left( - \frac{(s - p_t)^2}{2\sigma^2} \right)
$$

### Long Short Term Memory Networks (LSTMN)
The LSTMN model is network that to modified the standard LSTM structure by replacing the memory cell with a memory network. For comparison, LSTMs maintain a hidden vector and a memory vector; memory networks have a set of key vectors and a set of value vectors. This design enables the <b>LSTM to reason about relations between tokens with a neural attention layer and then perform non-Markov state updates</b>, which means update its states using information from the whole history, not just the last hidden state. In other words, a key idea behind the LSTMN is to <b>use attention for inducing relations between tokens</b>. 

#### Detail of LSTMN
Let $x_t$ denote the current input, $C_{t-1} = (c_1, \cdots, c_{t-1})$ denotes
the memory tape, and $H_{t-1} = (h_1, \cdots, h_{t-1})$ is the hidden tape. At time step $t$, <b>the model computes the relation between $x_t$ and $x_1, \cdots, x_{t-1}$
through $H_{t-1}$ with an attention layer</b> as follows.
$$
a_i^t = v^\top \tanh \big( W_h h_i + W_x x_t + W_{\tilde{h}} \tilde{h}_{t-1} \big), \\[5pt]
s_i^t = \operatorname{softmax}(a_i^t), \\[5pt]
\tilde{h}_t = \sum_{i=1}^{t-1} s_i^t \, h_i, 
\quad 
\tilde{c}_t = \sum_{i=1}^{t-1} s_i^t \, c_i
$$
Where for the previous hidden tape and memory tape denoted by $\tilde{c}_t$ and $\tilde{h}_t$, respectively as above. And when $\sigma$ is sigmoid function, the rest is very similar to original LSTM. 
$$
i_t = \sigma \!\left( W_i [\tilde{h}_t, x_t] \right), \quad
f_t = \sigma \!\left( W_f [\tilde{h}_t, x_t] \right), \quad
o_t = \sigma \!\left( W_o [\tilde{h}_t, x_t] \right), \quad
\hat{c}_t = \tanh \!\left( W_c [\tilde{h}_t, x_t] \right), \\[5pt]
c_t = f_t \odot \tilde{c}_t + i_t \odot \hat{c}_t, \\[5pt]
h_t = o_t \odot \tanh(c_t)
$$

So in summary, instead of just keeping the last cell vector $c_{t-1}$ as LSTM, the LSTMN stores a memory tape for every past token as follows,
$$
C_{t-1} = (c_1, c_2, \dots, c_{t-1}), 
\quad 
H_{t-1} = (h_1, h_2, \dots, h_{t-1})
$$
And apply self-attention to compute a weighted summary.
$$
\tilde{h}_t, \tilde{c}_t 
= \sum_{i=1}^{t-1} s_i^t \cdot (h_i, c_i)
$$
As the result, instead of only relying on $(h_{t-1}, c_{t-1})$, the update uses $\tilde{h}_t, \tilde{c}_t$ which come from all past states.

### LSTM vs LSTMN
- LSTM: keeps one memory vector $c_t$, updated recursively.(Markovian only depends on previous state $c_{t-1}$.)
- LSTMN: keeps a growing memory tape (all past hidden + cell states). At each step, it uses attention to select from that memory.(Non-Markovian, because $h_t$ depends on all previous $c_{t-1}, h_{t-1}$ states, not just the last one.)

### Memory Network
https://arxiv.org/abs/1410.3916
### End-to-End Memory
https://arxiv.org/pdf/1503.08895

### Weight Tying Embedding
Weight Tying is setting input embedding matrix($U$) and output embedding matrix($V$) as same matrix($S$) instead of having separate matrices.
$$
U = V = S
$$
하나의 매트릭스 S를 두고, 이 S를 Input Embedding과 Output Embedding 두 가지 용도로 모두 사용. 기존에 분리된 U와 V 매트릭스를 더해서 새로운 S를 만드는 것이 아님.  

<b> NNLM </b>   
Let's first see how the typical untied NNLM works.  

When timestep $t$, with current input word sequence
$i_{1:t} = [i_1, ..., i_t]$ and current target output word
$o_t$, the negative loss function of NNLM can be represented as follows. 
$$
\mathcal{L}_t = - \log p_t(o_t \mid i_{1:t}), 
\quad \text{where} \quad 
p_t(o_t \mid i_{1:t}) = 
\frac{\exp\!\left(V_{o_t}^\top h^{(t)}_2\right)}
{\sum_{x=1}^C \exp\!\left(V_x^\top h^{(t)}_2\right)} 
$$
$U_k$ is the $k$-th row of input embedding and $V_k$ is the $k$-th row of output embedding which corresponds to word $k$. Note that input matrix is indirectly represented as $h^t_2$($h^t_2 = f(U^Tc)$ or something...)  and and $h^t_2$ is the vector of activations of the topmost LSTM layer’s output at time $t$.  

The update for row $k$ of the input embedding and output embeddings are shown below.
$$
\frac{\partial \mathcal{L}_t}{\partial U_k} = \begin{cases}
    \left(\sum_{x=1}^{C} p_t(x|i_{1:t}) \cdot V_x^\top - V_{o_t}^\top\right) \frac{\partial h_2^{(t)}}{\partial U_{i_t}} & k = i_t \\
    0 & k \neq i_t
\end{cases} \\[10pt]
\frac{\partial \mathcal{L}_t}{\partial V_k} = \begin{cases}
(p_t(o_t|i_{1:t}) - 1)h_2^{(t)} & k = o_t \\
p_t(k|i_{1:t}) \cdot h_2^{(t)} & k \neq o_t
\end{cases}
$$
Note that $i_t$ is the input word embedding at current time $t$ and $k$ is the other word embedding(현재 시점 t에서 입력 단어 i_t가 아닌 다른 단어 k 에 대한 임베딩 S_k의 업데이트를 의미).  
Therefore, in the untied model, at every timestep, the only row that is updated in the input embedding is the row $U_{i_t}$ representing the current input word($k = i_t$). This means that vectors representing rare words are updated only a small number of times.
The output embedding updates every row at each timestep.  

When setting $U = V = S$ and implementing tied NNLM,
- $k \neq i_t$
  - similar to the update of row $k$ in the untied NNLM’s output embedding (the only difference being that U and V are both replaced by a single matrix S). 
  - there is no update from the input embedding.
- $k = i_t$
  - $k = o_t$
    - for simplicity, we assume that at each timestep $t$, $i_t \neq o_t$. So $k$ can't be $o_t$.
  - $k \neq o_t$
    - $p_t(k|i_{1:t}) = p_t(i_t|i_{1:t})$ - expected to be close to zero, since words seldom appear twice in a row.

So in the tied NNLM, every row of S is updated during each iteration, and for all rows except one($k=i_t$), this update is similar to the update of
the output embedding of the untied model. In other words, there is a greater degree of similarity of the tied embedding to the untied model’s output embedding than to its input embedding.

<b> Word2Vec </b>  
In word2vec, the update rules are similar, just that $h^t_2$ is replaced by the identity function. In this case weight tying is not appropriate, because if $p_t(i_t|i_{1:t})$ is close to zero, then so is the norm(길이)
of the embedding of it.  
Word2vec에서는 입력 임베딩이 LSTM과 같은 복잡한 비선형 변환을 거치지 않고 직접 출력 임베딩과의 상호작용에 사용되기 때문에 매우 낮은(0에 가까운 $p_t(i_t|i_{1:t})$) 단어들의 임베딩이 제대로 학습되지 않거나, 그 중요도가 지나치게 낮아질 수 있다는 점을 지적.  
(임베딩의 Norm이 0에 가깝다는 것: 임베딩 벡터 자체가 모든 성분이 0에 가까워서 의미적 특징을 거의 표현하지 못한다. )

On the other hand, since the LSTM layers cause a decoupling of the input and output embedddings, this argument does not hold for NNLM.

## Architecture
<img src="images/blog16_transformers_architecture.png" alt="Transformer Intuition" width="300"/>  

The transformer architecture consists of stacked self-attention and point-wise, fully-connected layers for both the encoder and decoder.

## Attention of Transformers
<img src="images/blog16_transformers_attentions.png" alt="Model architecture" width="600"/>  
The queries come from the previous decoder layer and the memory keys and values come from the output of the encoder.

The Transformer uses multi-head attention in three different ways.
1. In "encoder-decoder attention" layers, the queries come from the previous decoder layer, and the memory keys and values come from the output of the encoder. This allows every position in the decoder to attend over all positions in the input sequence. This mimics the
typical encoder-decoder attention mechanisms in sequence-to-sequence models. (Normal Attention)
2. The encoder contains self-attention layers. In a self-attention layer all of the keys, values and queries come from the same place, in this case, the output of the previous layer in the encoder. Each position in the encoder can attend to all positions in the encoder.
3. Similarly, self-attention layers in the decoder allow each position in the decoder to attend to all positions in the decoder up to and including that position.  
But We need to prevent leftward information flow in the decoder to preserve the auto-regressive property. We implement this inside of scaled dot-product attention by masking out (setting to $-\infty$). Simplly speaking, since self-attention see all the way in bidirections (left and right) block the layer not to see the right one. so it can "predict" not "cheat"
$$(QK^{\top})_{ij} =
\begin{cases}
\frac{q_i \cdot k_j}{\sqrt{d_k}}, & j \leq i \\
-\infty, & j > i
\end{cases}
$$

### Scale Dot Product Self Attention
Compute the dot products of the query with all keys, divide each by dimension of key,${\sqrt{d_k}}$ and apply a softmax function to obtain the weights on the values.
In practice, we compute the attention function on a set of queries
$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V
$$

### Multi-Head Attention
Instead of performing a single attention function with keys, values and queries, linearly project the queries, keys and values $h$ times with different, learned linear projections to $d_k$, $d_k$ and $d_v$ dimensions, respectively. 
On each of these projected versions of (Q,K,/V), perform the attention function in parallel, yielding $d_v$-dimensional output values.  

$$
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h) W^O \\[5pt]
\text{where } \text{head}_i = \text{Attention}(Q W_i^Q, K W_i^K, V W_i^V) \\[5pt]
W_i^Q \in \mathbb{R}^{d_{\text{model}} \times d_k}, \quad
W_i^K \in \mathbb{R}^{d_{\text{model}} \times d_k}, \quad
W_i^V \in \mathbb{R}^{d_{\text{model}} \times d_v}, \quad
W^O \in \mathbb{R}^{h d_v \times d_{\text{model}}}
$$

Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions.

<img src="images/blog16_multi_head_attention.png" alt="Transformer Intuition" width="400"/>  

### Attention Pooling
Attention Pooling(어텐션 풀링)은 가변적인 길이의 입력 데이터(시퀀스, 세트 등)를 하나의 고정된 크기의 벡터(요약 표현)로 압축하는 데이터 집약(Aggregation) 기술입니다. 

#### 기존 풀링과의 차이점
- 전통적인 풀링 (Mean / Max Pooling): 문장이나 이미지 패치 전체의 평균을 내거나 가장 큰 값만 남깁니다. 모든 요소를 획일적인 기준으로 처리하므로 중요한 정보가 희석되거나 손실될 수 있습니다.
- 어텐션 풀링 (Attention Pooling): 질문이나 목표에 해당하는 쿼리(Query)와 입력 데이터의 특성을 나타내는 키(Key)를 비교하여 유사도 점수(어텐션 가중치)를 계산합니다. 이후 중요한 정보(가중치가 높은 데이터)를 위주로 밸류(Value)들을 가중 합산하여 요약본을 만듭니다.

#### 정의 
$$ \text{Attention}(q, DB) = \sum_{i=1}^{m} \alpha(q, k_i) v_i $$
- Query ($q$): 내가 찾고자 하거나 집중해야 하는 기준점입니다.
- Key ($k_i$) & Value ($v_i$): 입력 데이터 세트($DB$)를 이루는 한 쌍입니다.
- Weight ($\alpha$): 쿼리($q$)와 키($k_i$) 사이의 유사도를 측정해 정규화한 가중치입니다. 유사도가 높을수록 더 큰 주의(Attention)를 기울입니다.

####  방법론
<b> 유사도 기반 풀링 (Attention Pooling by Similarity)</b>  
이 방식은 쿼리와 키 벡터 사이의 수학적 유사도(호환성)를 직접 계산하여 가중치를 구합니다.
- $\alpha$를 구하는 방법: 쿼리($q$)와 키($k_i$)의 내적(Dot-product) 혹은 벡터 차원의 제곱근으로 나눈 스케일드 내적(Scaled dot-product) 커널 함수를 주로 사용합니다. 두 벡터가 가리키는 방향이 얼마나 일치하는지(유사한지)를 점수로 환산한 뒤, 소프트맥스(Softmax) 등을 통해 정규화하여 가중치 $\alpha$를 얻습니다.
- 특징: 트랜스포머 모델(BERT, RoBERTa, ViT 등)의 셀프 어텐션 레이어에서 가장 흔하게 쓰이는 표준적인 방식입니다.

<b> 나다라야-왓슨 회귀 기반 풀링 (Attention Pooling via Nadaraya-Watson Regression)</b>  
이 방식은 통계학의 비모수 회귀 기법에서 유래한 것으로, 쿼리와 키 사이의 '거리(Distance)'와 '분포'를 기반으로 가중치를 구합니다.
- $\alpha$를 구하는 방법: 쿼리($q$) 위치로부터 각 키($k_i$) 데이터 포인트가 얼마나 떨어져 있는지(거리)를 가우시안 커널 같은 특정 커널 함수에 대입하여 계산합니다. 쿼리와 거리가 가까운 키(즉, 타겟 위치와 유사한 위치에 있는 데이터)에 더 높은 가중치 $\alpha$를 부여하고, 이를 정규화합니다.
- 특징: 단순히 두 벡터의 내적을 보는 것을 넘어, 입력 데이터의 독립적인 거리와 확률 밀도(어떤 영역에 관측치가 얼마나 몰려있는가)를 고려하여 비모수적 방식으로 가중치를 할당합니다.

*(비모수적 방법: 통계학에서 데이터가 특정 수학적 확률 분포(예: 정규분포)를 따른다는 가정을 하지 않고 분석을 수행하는 방법)

#### Attention vs Attention Pooling
- Attention (어텐션 메커니즘):입력 시퀀스 내의 모든 토큰(단어 또는 이미지 패치)들이 서로 어떤 관계를 가지고 있는지 평가하고 매핑합니다.예를 들어 "The bank was muddy"라는 문장에서 'bank'가 강둑(muddy)을 의미하는지 은행을 의미하는지 주변 단어들과의 관계를 통해 파악하도록 만드는 상호작용 과정입니다.
- Attention Pooling (어텐션 풀링):어텐션 메커니즘을 통해 계산된 가중치를 사용하여 전체 시퀀스를 하나의 컴팩트한 고정 크기 벡터(요약본)로 압축하는 최종 단계의 작업입니다.문장 전체나 이미지 전체를 대표하는 단 하나의 표현(Embedding)을 만들어 분류 모델 등에 넘겨줄 때 사용됩니다.
##### 입력과 출력의 형태 (Input $\rightarrow$ Output)
- Attention: 시퀀스가 입력되면 각 토큰이 다른 토큰들을 반영한 시퀀스(또는 컨텍스트 벡터의 행렬) 형태로 출력됩니다. 데이터의 길이나 구조가 유지됩니다.
- Attention Pooling: 가변적인 길이를 가진 시퀀스 데이터를 입력받아 최종적으로 단 하나의 고정된 길이의 벡터로 변환하여 출력합니다.


## Embedding of Transformer
Implementing weight tying by sharing the same weight matrix between the two embedding layers(input and output embeddings) and the pre-softmax linear transformation. So the same weight matrix is used in three different places.

## Positional Encoding
Since the model has no recurrence and convolution, in order for the model to make use of the order of the sequence, must inject some information about the relative or absolute position of the
tokens in the sequence. 
$$
PE(pos, 2i) = \sin\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right),
\quad
PE(pos, 2i+1) = \cos\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)
$$
- the reason for using $\sin, \cos$ function is to represent the positional information of the word. Since both functions give a continuous, smooth way to encode position.
- the reason dimension of model matters is that because you need to fill the dimension of positional encoding vector (which is same size as model) and make each positional encoding vector unique.

For example, when $\text{d}_{\text{model}} = 4$, if the sequence is [the, cat, sat, ...],  
(Note that length of that vector (number of components) is called the model dimension $\text{d}_{\text{model}} = 4$)
$$
\text{"the" (position 0)} = PE(0) = [0, \; 1, \; 0, \; 1] \\[5pt]
\text{"cat" (position 1)} = PE(1) \approx [0.8415, \; 0.5403, \; 0.01, \; 0.99995] \\[5pt]
\text{"sat" (position 2)} = PE(2) \approx [0.9093, \; -0.4161, \; 0.02, \; 0.9998]
$$
These position vectors are then added to the word embeddings of "the", "cat", "sat", etc., So that the Transformer can distinguish not only which word it’s seeing, but also where in the sentence it appears.

## Transformer Network

## Mixture of Experts
<img src="images/blog16_mixture_of_experts.png" alt="Mixture of Experts" width="500"/>  

MoE consists of two main elements.

<b>Sparse MoE layers </b>  
Sparse MoE layers are used instead of dense feed-forward network (FFN) layers. MoE layers have a certain number of “experts”, where each expert is a neural network. In practice, the experts are FFNs, but they can also be more complex networks or even a MoE itself, leading to hierarchical MoEs!  

<b> Gate Network (or Router) </b>
A gate network or router, that determines which tokens are sent to which expert. For example, in the image above, the token “More” is sent to the second expert, and the token "Parameters” is sent to the first network. As we’ll explore later, we can send a token to more than one expert. How to route a token to an expert is one of the big decisions when working with MoEs - the router is composed of learned parameters and is pretrained at the same time as the rest of the network.

A learned gating network (G) decides which experts (E) to send a part of the input.
$$
y = \sum_{i=1}^{n} G(x)_i \, E_i(x), \quad G_{\sigma}(x) = \mathrm{Softmax}(x \cdot W_g)
$$

References
- https://huggingface.co/blog/moe#tldr
- https://arxiv.org/pdf/2006.16668
- https://arxiv.org/pdf/1701.06538
- https://arxiv.org/pdf/2101.03961

### MegaBlocks
https://arxiv.org/pdf/2211.15841

A light-weight library for mixture-of-experts (MoE) training. The core of the system is efficient "dropless-MoE" and standard MoE layers.


## Gated Attention (Qwen)
Gated Attention에서는 Y가 일반적인 Attention의 결과물일 때 입력값 (주로 히든 임베딩) X를 학습 가능한 파라미터 $W_\theta$로 선형변환한 후 시그모이드를 통과한 값과 내적합니다.

$$ \text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V \\[5pt]
 Y' = Y \odot \sigma(XW_\theta) $$

- $Y=O_{SDPA}$: Scaled Dot-Product Attention(SDPA)의 출력값(Attention Output) 입니다.
- $X$: 게이팅 점수를 계산하기 위한 입력입니다 (주로 현재 레이어의 hidden states).
- $W_\theta$: 학습 가능한 게이트의 가중치 파라미터입니다.
- $\sigma$: 활성화 함수로, 0~1 사 값으로 변ㅏ하는 Sigmoid($\frac{1}{1+e^{-x}}$) 함ㅜ를 사용합니다. 
- $\odot$: Element-wise multiplication 입니다.

<b> 알고리즘 작동 원리 </b>  
1. 어텐션 계산: $O_{SDPA} = \text{softmax}(\dots)V$를 계산합니다.
2. 게이트 점수 계산: 입력 $X$를 선형 변환($W_\theta$)하고 시그모이드를 통과시켜 게이트 값 $Gate = \sigma(X W_\theta)$를 구합니다.
3. 최종 출력: 어텐션 출력($O_{SDPA}$)에 게이트 값($Gate$)을 곱합니다.
$$ Y_{final} = O_{SDPA} \odot Gate $$

이를 통해 쿼리(X)에 유의미한 정보가 없다면 게이트 값(시그모이드)이 0에 가깝게 닫히면서, 불필요한 노이즈 정보를 제거할 수 있도록 학습됩니다.

## FlashAttention
https://arxiv.org/pdf/2205.14135

## Operator Fusion
https://medium.com/@enerzai/optimium-%ED%83%90%EA%B5%AC-3-optimium%EC%9D%80-operator-fusion%EC%9D%84-%EC%8D%BC%EB%8B%A4-%ED%9A%A8%EA%B3%BC%EB%8A%94-%EA%B5%89%EC%9E%A5%ED%96%88%EB%8B%A4-e3792ed252e5

## LLM 범용 최적화 기법 (General Optimization on LLM)
대규모 언어 모델(LLM)을 효율적으로 서빙(추론)하기 위해 널리 쓰이는 표준 기술들입니다.

### 반정밀도(Half-precision) 연산
전통적인 인공지능은 매우 정밀한 32비트 소수점(FP32)을 사용하여 계산했습니다. 하지만 이를 16비트(FP16 또는 BF16)로 절반으로 줄여도 모델의 정확도는 거의 떨어지지 않습니다. 대신 GPU의 메모리 사용량이 절반으로 줄고 계산 속도는 2배 이상 빨라지는 엄청난 이점이 있습니다.

### KV 캐싱 (KV Caching)
트랜스포머가 단어나 토큰을 순차적으로 처리할 때, 이전 토큰들의 연산 결과물인 Key(K)와 Value(V) 벡터를 버리지 않고 메모리에 저장(캐싱)해 두는 기술입니다. 새로운 토큰을 처리할 때 과거의 값을 다시 계산할 필요 없이 캐시에서 꺼내 쓰기만 하면 되므로 응답 속도가 획기적으로 빨라집니다.

### 다중 컨텍스트 및 다중 스트림 실행 (Multi-context and multi-stream execution)
GPU라는 거대한 공장이 쉬는 시간 없이 돌아가게 만드는 기술입니다.

- 다중 컨텍스트: 여러 사용자의 추천 요청(Context)을 한 번에 묶어서(배치 처리) GPU에 밀어 넣는 것입니다.
- 다중 스트림: GPU 내에서 서로 의존성이 없는 독립적인 여러 연산 흐름(Stream)을 동시에 병렬로 실행하는 것입니다. 이를 통해 하드웨어의 활용률(Utilization)을 극한까지 끌어올립니다.

## Transformer 메모리 절감 기법
### 기본
트랜스포머의 어텐션은 여러 개의 '헤드(Head)'가 병렬로 정보를 처리하는 Multi-Head Attention (MHA) 구조를 사용합니다.

MHA: Query 헤드가 16개 있다면, Key 헤드도 16개, Value 헤드도 16개가 1:1:1로 각각 존재합니다. 문장이 길어질수록 16개 헤드의 Key와 Value 데이터를 모두 GPU 메모리(KV 캐시)에 저장해 두어야 하므로 메모리가 소모가 큽니다.

### 헤드 공유 방식 (Head Sharing)
헤드의 개수는 그대로 유지하여 질문 능력(표현력)을 지키되, Key와 Value 헤드의 개수를 줄여서 여러 Query 헤드가 하나의 Key/Value 헤드를 함께 공유하게 만드는 구조
- MQA (Multi-Query Attention): 모든 Query 헤드가 단 1개의 Key/Value 헤드만 공유하는 극단적인 방식.
- GQA (Grouped Query Attention)개념: MHA와 MQA의 중간 형태로, Query 헤드들을 몇 개 그룹으로 묶은 뒤 그룹당 1개의 Key/Value 헤드를 공유하게 만드는 방식

### 투영 공유 방식 (Projection Sharing)
헤드 개수를 줄이는 것이 아니라, Key와 Value에 적용되는 투영 행렬(Projection Matrix) 자체를 통일($K=V$) 하는 방식입니다. 즉, Key를 만드는 투영 행렬($W_k$)과 Value를 만드는 투영 행렬($W_v$)을 따로 두지 않고 하나의 동일한 행렬($W_{kv}$)로 통일 ($W_k = W_v$) 하는 것입니다.

반면에 헤드 공유 방식은 Key-Value 헤드의 개수를 줄여 공유하는 것으로 $W_k$와 $W_v$라는 투영 행렬은 여전히 서로 다르게 각각 유지하지만, Query 헤드가 $H$개일 때 Key/Value 헤드는 $H$개가 아니라 $g$개(또는 1개)만 생성하는 것입니다.

### From "Do Transformers Need Three Projections? Systematic Study of QKV Variants"
논문에서는 GQA 기반이지만 $g$개 그룹 각각의 내부에서 Key와 Value 투영 행렬을 $K=V$로 통일하는 $Q\text{-}GQA\text{-}g$ 방식과 MQA 기반이지만 단일 KV 헤드에 $K=V$ 제약을 추가 적용한 $Q\text{-}MQA$ 방식을 제안합니다.

#### 벤치마크

##### 300M 파라미터 모델 실험 결과
- Q-GQA-4 (결합): PPL 5.32 (+3.9%) / KV 캐시 절감 87.5%
- Q-MQA (결합): PPL 5.36 (+4.8%) / KV 캐시 절감 96.9%

##### 1.2B 파라미터 모델 & 다운스트림 과제
동일한 순위와 경향성이 유지되었습니다.

Q-GQA-8은 88% 캐시 절감과 함께 PPL 증가가 3.08%에 불과했습니다.

특히 5가지 표준 벤치마크(ARC, HellaSwag, PIQA 등) 5-shot 다운스트림 과제 평가에서 Q-GQA-8은 평균 정확도 36.72%를 기록하여, Baseline QKV(36.40%)와 거의 대등하거나 미세하게 우수한 실성능을 보여주었습니다

## Foundation–Expert Paradigm
https://arxiv.org/pdf/2508.02929

## Cross-Attention Pooling
가변 길이 시퀀스나 공간 특징 맵(예: 이미지 패치, 토큰, 다중 레이어 hidden state)을 학습 가능한 쿼리(Learnable Query) 또는 다른 모달리티/시퀀스의 쿼리를 이용해 고정 길이 표현으로 압축·집계하는 어텐션 기반 풀링 기법

$$\alpha = \text{softmax}\left(\frac{qE^\top}{\sqrt{d}}\right), \quad h_{\text{fm}} = \alpha E$$
- $\alpha$: $(1 \times \cancel{d}) \times (\cancel{d} \times L) \xrightarrow{\text{softmax}} (1 \times L)$
- $h_{\text{fm}}$ 계산: $(1 \times \cancel{L}) \times (\cancel{L} \times d) \longrightarrow \mathbf{(1 \times d)}$  

결과적으로 입력 시퀀스 길이 $L$이 5든 500이든 1~3단계에서 $L$ 크기의 가중치 $\alpha$를 유동적으로 만든 뒤, 4단계에서 $L$을 깔끔하게 소거하기 때문에 항상 동일한 $(1 \times d)$ 고정 벡터를 출력할 수 있다.




