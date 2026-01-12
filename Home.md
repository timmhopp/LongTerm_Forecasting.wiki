# Background

The repository contains code to my Master Thesis project on predicting long-term traffic. The model combines a Graph Attention Network (GAT) with a two branch temporal learning structure, splitting Short- and Long-Term predictions between multiple Graph Recurrent Units (GRUs) and a Long Short-Term Memory (LSTM) RNN. Temporal Attention modules are used for refined learning of patterns over time. The model takes windows of data up to $t$ and predicts a single matrix $OD_{t+h}$ at horizon length $h$. This is a novel approach, as predictions of similarly long time spans are absent from literature.

Spatio-temporal patterns are learned on a graph structure. Traffic is modeled as weighted edges between fixed graph verteces derived from geographic structure of the area of interest. The graph is then processed as $G = (V,E_t,A)$, where $V$ are the verteces, $E_t$ the amount of traffic, and $A$ the adjacency matrix for the verteces.
# Model Structure

The model consists of 

- a GAT for spatial attention from graph, adjacency, and distance
- a Long-Term Branch, featuring an LSTM and a Temporal Attention Mechanism
- a Short-Term Branch, with multiple GRUs and Temporal Attention Mechanisms

OD matrices are loaded from the tensor, each representing network traffic within fixed 10-minute timeframes. These are subsequently processed by the GAT and spatial attention is encoded. Temporal modules learn traffic over time from outputs of the GAT. GRUs receive subsets of the data procesed by the LSTM, each training on repeating daily segments. 

![](https://github.com/timmhopp/LongTerm_Forecasting/blob/main/figures/model_structure.drawio.png)

## Temporal Learning

![](https://github.com/timmhopp/LongTerm_Forecasting/blob/main/figures/long_term_module.png)

The Long-Term Branch receives the spatial encodings from the GAT and aggregates them, and transforms them into a single vector for each time step through mean pooling. A LSTM is trained to learn daily patterns by processing a full day's data. The temporal embeddings are then forwarded for temporal attention learning.

![](https://github.com/timmhopp/LongTerm_Forecasting/blob/main/figures/short_term_module.png)

## Temporal Attention

After processing the data windows, both the LSTM and GRU return temporal sequences $ \{h_\tau\}_\tau^T $ containing hidden states for $ h_\tau \in \mathbb{R}^H $ with $\tau = t-W_{long/short+1},\ldots,t$. To identify the most relevant information on temporal changes and reduce noise, temporal attention is calculated by assigning learnable weights to hidden states. Each $h_\tau$ is projected into attention space via


$u_\tau = \tanh(W_h h_\tau + b_h) \in \mathbb{R}^H$


where $W_h$ are the learnable weights to identify importance. Bias is denoted as $b_h$. Hidden state relevance is then measured by calculating a temporal attention score by multiplying $u_{\tau}$ with a transposed learnable attention vector $v^\top$

$e_\tau = v^\top u_\tau \in \mathbb{R}$

Attention scores are then normalized by 


$\alpha_\tau = \frac{\exp(e_\tau)}{\sum_{k=1}^{T}\exp(e_k)}\in \mathbb{R}$

and context vectors calculated and returned as 

$c=\sum_{\tau = 1}^{T} \alpha_\tau h_\tau \in \mathbb{R}^H$

If $n$-many short-term modules are used, the context vectors are additionally concatenated as $c^{short} = [c^{short_0},\ldots,c^{short_n}] \in \mathbb{R}^{nH}$.  
Before passing the learned spatio-temporal patterns from hidden states to the decoder, long-term and short-term contexts are fused into a single vector $c^{fuse}=[c^{long},c^{short}]\in \mathbb{R}^{(n+1)H}$.


## Decoder


![](https://github.com/timmhopp/LongTerm_Forecasting/blob/main/figures/decoder.png)


In a first linear projection, $c^{fuse}$ is projected into $\mathbb{R}^{2H}$ by 

$z_1 = \boldsymbol{W}_1 c^{fuse} + b_1 \in \mathbb{R}^{2H}$

with learnable weights $\boldsymbol{W}_1 \in \mathbb{R}^{(2H)\times (n+1)H}$ and bias $b_1 \in \mathbb{R}^{2H}$. Non-linearity is introduced by applying ReLU. The resulting $z_1^{\text{ReLU}} = ReLU(z_1)
\in \mathbb{R}^{2H}$ is then passed into a second linear layer

$z_2 = \boldsymbol{W}_2 z_1^{\text{ReLU}} + b_2$

With learnable weights $ \boldsymbol{W}_2 $ of shape $ \mathbb{R}^{(N\cdot N) \times (2H)} $ and bias $ b_2 \in \mathbb{R}^{N\cdot N} $, the result is a flattened $ N \times N $ -shaped OD matrix. By applying reshape, the resulting $ Z_{OD}=reshape(z_2) \in \mathbb{R}^{N \times N} $ is transformed into the original matrix shape.  
To capture local spatial interactions and apply smoothness, a 3x3 convolution kernel is applied on the derived matrix. This helps to capture additional local spatial correlations and smoother OD predictions. A 3x3 kernel is the minimal possible kernel size to capture spatial information on a local level. It was started with a padding factor of $1$ to retain the structure of the matrix $N\times N$. Applying the kernel returns a prediction matrix $ \hat{Y}^{conv}\in \mathbb{R}^{N\times N} $.\newline
To enforce non-negative values, $ Softplus(x) = \log(1+e^x) $ was applied to $\hat{Y}^{conv}$. The resulting $ \hat{Y} \in \mathbb{R}^{N \times N} $ is the predicted $ OD_{t+1} $ and final output of the model.

## Loss Function


To train the model for accurate OD traffic flow prediction, the Negative Binomial negative log-likelihood (NB-NLL) loss function was chosen. As OD traffic is represented as non-negative integer counts and naturally show strong levels of overdispersion from different traffic peak times, Negative Binomial distribution can be used to model this behavior. For an observed traffic count $y$ between an origin and a destination node, the NB-NLL is computed as 

$\mathcal{L}_{NB} = -\log \Gamma(y+r) + \log \Gamma(r)+ \log \Gamma(y+1)-r\log(\frac{r}{r+\mu})-y\log(\frac{\mu}{r+\mu})$

for a traffic prediction $\mu >0$ and a fixed dispersion parameter $r>0$. Gamma ($\Gamma$) terms originate from the combinatorial normalization of the distribution, while the terms $r\log(\cdot)$ and $y\log(\cdot)$ directly involve the model’s prediction and determine how well the predicted mean explains the observed count.
For  backpropagation, the gradient is calculated via automatic differentiation and flows backwards through the model to refine learned weights and biases, enforcing statistical consistency and improving traffic predictions. 

The dispersion parameter is adapted to progressively reduce variance and remove noise in predictions. The loss function directly models overdispersion and trains the model on matching the true value as well as uncertainty. Gradually, the distribution is smoothened:


![](https://github.com/timmhopp/LongTerm_Forecasting/blob/main/figures/distribution.png)


# Experiments


The model was tested on [TLC Taxi Data for NYC](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) for the year 2024. Data was filtered to contain only trips within the Borough of Manhattan. To further decrease complexity, zones were grouped based on total trip counts, adjacency, and distance between zones. 

<p float="left">
  <img src="https://github.com/timmhopp/LongTerm_Forecasting/blob/main/figures/manhattan.png" width="49%" />
  <img src="https://github.com/timmhopp/LongTerm_Forecasting/blob/main/figures/supernodes.png" width="49%" /> 
</p>

Adjacency and distance matrices were first calculated based on the provided Shapefile, then refactored using the clusters. Trips in OD matrices were summed per time step. The result was a 10x10 Tensor.

## Results

| Model                   | Horizon (10‑min) | MAE      | MSE      | RMSE     |
|-------------------------|------------------|----------|----------|----------|
| Single-Step Model (raw) | 1                | 2.6880   | 24.0513  | 4.9042   |
| **Multi-Step Model**    | 36               | **2.5266** | **20.6940** | **4.5491** |
|                         | 144              | **2.5499** | **18.5864** | **4.3112** |
|                         | 432              | **2.7268** | **22.6039** | **4.7544** |
|                         | 1008             | **2.7651** | **22.6454** | **4.7587** |


The model showed small errors and limited degredation over all horizons, showing it learned spatio-temporal patterns and generalized them over time. Traffic volumes were predicted at high accuracy, even across several days distance.

![](https://github.com/timmhopp/LongTerm_Forecasting/blob/main/figures/vol_1008.png)

Similarly, cosine similarities remain very high through all horizons, showing consistency in predicting flows.

| Horizon | Avg Cosine per Matrix |
|---------|------------------------|
| 36      | 0.901426               |
| 144     | 0.894814               |
| 432     | 0.882047               |
| 1008    | 0.879097               |
