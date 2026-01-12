# Background

The repository contains code to my Master Thesis project on predicting long-term traffic. The model combines a Graph Attention Network (GAT) with a two branch temporal learning structure, splitting Short- and Long-Term predictions between multiple Graph Recurrent Units (GRUs) and a Long Short-Term Memory (LSTM) RNN. Temporal Attention modules are used for refined learning of patterns over time. The model takes windows of data up to $t$ and predicts a single matrix $OD_{t+h}$ at horizon length $h$. This is a novel approach, as predictions of similarly long time spans are absent from literature.

# Model Structure
<img src="https://github.com/timmhopp/LongTerm_Forecasting/blob/main/figures/long_term_module.png" width="100" />
