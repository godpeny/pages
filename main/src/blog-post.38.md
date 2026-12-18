# Clustering
Clustering is an unsupervised machine learning technique designed to group unlabeled examples based on their similarity to each other. 
If the examples are labeled, this kind of grouping is called "classification".

<img src="images/blog38_clustering.png" alt="Clustering" width="600"/>   

As you can see  the data forms three clusters, even without a formal definition of similarity between data points. In real-world applications, however, you need to explicitly define a similarity measure, or the metric used to compare samples, in terms of the dataset's features. As the number of features increases, combining and comparing features becomes less intuitive and more complex.

After clustering, each group is assigned a unique label called a cluster ID. Clustering is powerful because it can simplify large, complex datasets with many features to a single cluster ID.

## Clustering Algorithms
### Centroid-based clustering
The centroid of a cluster is the arithmetic mean of all the points in the cluster. 

Centroid-based clustering organizes the data into non-hierarchical clusters. Centroid-based clustering algorithms are efficient but sensitive to initial conditions and outliers. Of these, <b>k-means</b> is the most widely used. It requires users to define the number of centroids, k, and works well with clusters of roughly equal size.

### Density-based Clustering
Density-based clustering connects contiguous areas of high example density into clusters. This allows for the discovery of any number of clusters of any shape. Outliers are not assigned to clusters. These algorithms have difficulty with clusters of different density and data with high dimensions.

### Distribution-based Clustering
This clustering approach assumes data is composed of probabilistic distributions, such as Gaussian distributions. As distance from the distribution's center increases, the probability that a point belongs to the distribution decreases. 

### Hierarchical Clustering
Hierarchical clustering creates a tree of clusters. Hierarchical clustering, not surprisingly, is well suited to hierarchical data, such as taxonomies.

## Clustering Workflows
Introduce steps to cluster data.

1. Prepare data
As with any ML problem, you must normalize, scale, and transform feature data before training or fine-tuning a model on that data. In addition, before clustering, check that the prepared data lets you accurately calculate similarity between examples.

2. Create similarity metric
Before a clustering algorithm can group data, it needs to know how similar pairs of examples are. You can quantify the similarity between examples by creating a similarity metric, which requires a careful understanding of your data. (Euclidean distance, Cosine, Dot Product)

3. Run clustering algorithm
A clustering algorithm uses the similarity metric to cluster data. For example, k-means.

4. Interpret results and adjust
Because clustering doesn't produce or include a ground "truth" against which you can verify the output, it's important to check the result against your expectations at both the cluster level and the example level. If the result looks odd or low-quality, experiment with the previous three steps. Continue iterating until the quality of the output meets your needs.

## Data preparation
### Z-score
 Whenever you see a dataset roughly shaped like a Gaussian distribution, you should calculate z-scores for the data. 
Z-scores are the number of standard deviations a value is from the mean. 

$$
z = X / W
$$

- X: 실험에서 관측한 효과 (실험군과 대조군의 차이, 예: 상대 리프트)
- W: X의 표준오차 (같은 실험을 반복했을 때 X가 우연히 흔들리는 폭)
- z: 관측한 효과가 흔들림 폭의 몇 배인지 나타내는 값

통계학에서는 z 통계량 또는 검정 통계량이라고 부릅니다.

### Z-score 의미
효과의 확실함을 나타냅니다. 실제 효과가 0이면 z는 표준정규분포(평균 0, 표준편차 1)를 따릅니다. 그래서 z가 0에서 멀수록 "우연히 이렇게 나왔다"고 보기 어렵습니다.
단위가 없습니다. X를 W로 나누었기 때문에 지표나 표본 크기가 다른 실험끼리도 같은 잣대로 비교할 수 있습니다.

- Normalizing data: You can transform data for multiple features to the same scale by normalizing the data.

- Log transforms: When a dataset perfectly conforms to a power law distribution, where data is heavily clumped at the lowest values, use a log transform.
- Quantiles: Binning the data into quantiles works well when the dataset does not conform to a known distribution. It means dividing the dataset into intervals that each contain equal numbers of examples, and assigning the quantile index to each example.

### R^2 Score (coefficient of determinatio = 결정계수)

#### 정의

```
R² = 1 − (잔차 제곱합) / (전체 제곱합)
   = 1 − Σ(y − ŷ)² / Σ(y − ȳ)²
```

| 기호 | 뜻 |
|---|---|
| y | 실제 값 |
| ŷ | 모델의 예측값 |
| ȳ | 실제 값의 평균 |
| Σ(y − ŷ)² | 모델 예측의 오차 제곱합 |
| Σ(y − ȳ)² | 평균만으로 예측했을 때의 오차 제곱합 |

회귀 모델의 평가 지표이며, coefficient of determination이라고 부릅니다.

#### 의미

"항상 평균으로 예측하는 모델"에 비해 오차를 얼마나 줄였는가를 나타냅니다.

| R² | 읽는 법 |
|---|---|
| 1 | 모든 값을 정확히 예측 |
| 0.7 | 평균 예측 대비 오차 제곱합을 70% 줄임 |
| 0 | 평균으로 예측하는 것과 같은 수준 |
| 음수 | 평균으로 예측하는 것보다 못함 |

"y의 분산 중 모델이 설명하는 비율"이라고도 말합니다. 이 해석은 절편이 있는 선형회귀를 학습 데이터에서 평가할 때 정확히 성립하고, 그때는 R²가 0과 1 사이에 있습니다. 테스트 데이터나 비선형 모델에서는 음수가 나올 수 있습니다.

#### 계산 예시

실제 값이 1, 2, 3, 4, 5이고 예측값이 1.2, 1.9, 3.1, 3.8, 5.0인 경우:

- 평균 ȳ = 3, 전체 제곱합 = 4 + 1 + 0 + 1 + 4 = 10
- 잔차 제곱합 = 0.04 + 0.01 + 0.01 + 0.04 + 0 = 0.10
- R² = 1 − 0.10 / 10 = 0.99

### 주의할 점

- **오차의 크기는 알려 주지 않습니다.** 실제 오차가 얼마인지는 RMSE나 MAE를 함께 봐야 합니다.
- **데이터의 분산에 따라 달라집니다.** 같은 모델, 같은 오차라도 y의 분산이 큰 데이터에서는 R²가 높게 나옵니다. 서로 다른 데이터셋 사이의 R² 비교는 의미가 약합니다.
- **변수를 추가하면 학습 데이터의 R²는 내려가지 않습니다.** 변수 수가 다른 모델을 비교할 때는 수정 R²(adjusted R²)나 검증 데이터의 R²를 씁니다.
- **R²가 높다고 모델이 옳은 것은 아닙니다.** 인과관계를 뜻하지 않고, 과적합된 모델도 학습 데이터에서는 높게 나옵니다.
- **분류 문제에는 쓰지 않습니다.** CTR·CVR 예측 같은 확률 예측에는 log loss, AUC, calibration 지표를 씁니다.

### z-score와의 차이

| | z-score | R² |
|---|---|---|
| 재는 대상 | 실험에서 추정한 효과 하나 | 모델의 예측 전체 |
| 뜻 | 효과가 얼마나 확실한가 | 예측이 실제 값에 얼마나 잘 맞는가 |
| 식 | X / W | 1 − Σ(y − ŷ)² / Σ(y − ȳ)² |
| 쓰는 곳 | A/B 테스트 유의성 판정 | 회귀 모델 평가 |

## K-Means Clustering
See SubTopic "K-means Clustering" in Topic "EM Algorithm"

## Neural nets for clustering
Instead of comparing manually-combined feature data, you can reduce the feature data to representations called embeddings, then compare the embeddings. Embeddings are generated by training a supervised deep neural network (DNN) on the feature data itself. The embeddings map the feature data to a vector in an embedding space with typically fewer dimensions than the feature data. 

### Supervised Similarity Measure
Embedding vectors for similar examples, such as YouTube videos on similar topics watched by the same users, end up close together in the embedding space. A supervised similarity measure uses this "closeness" to quantify the similarity for pairs of examples.

#### Creating Supervised Similarity Measure
1. Input Feature data
2. Choose DNN (Autoencoder, predictor)
3. Extract Embeddings
4. Choose measurement (dot prdoduct, cosine, euclidean distance)

#### Choose DNN based on training labels
Note that Autoencoder is trying to reconstruct the input (copy input to output), while Predictor is trying to Predict a target variable from input (Regression/Classification)

##### Autoencoder
A DNN that learns embeddings of input data by predicting the input data itself is called an autoencoder. Because an autoencoder's hidden layers are smaller than the input and output layers, the autoencoder is forced to learn a compressed representation of the input feature data. Once the DNN is trained, extract the embeddings from the smallest hidden layer to calculate similarity.

##### Predictor
An autoencoder is the simplest choice to generate embeddings. However, an autoencoder isn't the optimal choice when certain features could be more important than others in determining similarity. For example, in house data, assume price is more important than postal code. In such cases, use only the important feature as the training label for the DNN. Since this DNN predicts a specific input feature instead of predicting all input features, it is called a predictor DNN. Embeddings should usually be extracted from the last embedding layer.

### Measuring similarity from embeddings
1. Euclidean distance: Distance between ends of vectors. $\sqrt{(a_1-b_1)^2+(a_2-b_2)^2+...+(a_N-b_N)^2}$		
2. Cosine: Cosine of angle  between vectors. $\frac{a^T b}{|a| \cdot |b|}$
3. Dot product: Cosine multiplied by lengths of both vectors. $a_1b_1+a_2b_2+...+a_nb_n =|a||b|cos(\theta)$

In contrast to the cosine, the dot product is proportional to the vector length. This is important because examples that appear very frequently in the training set (for example, popular YouTube videos) tend to have embedding vectors with large lengths. If you want to capture popularity, then choose dot product. However, the risk is that popular examples may skew the similarity metric.  To balance this skew, you can raise the length to an exponent $\alpha <1$  to calculate the dot product as $|a|^{\alpha}|b|^{\alpha}\cos(\theta)$.


## References
- https://developers.google.com/machine-learning/clustering
