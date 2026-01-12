# Background

The repository contains code to my Master Thesis project on predicting long-term traffic. The model combines a Graph Attention Network (GAT) with a two branch temporal learning structure, splitting Short- and Long-Term predictions between multiple Graph Recurrent Units (GRUs) and a Long Short-Term Memory (LSTM) RNN. Temporal Attention modules are used for refined learning of patterns over time. The model takes windows of data up to $t$ and predicts a single matrix $OD_{t+h}$ at horizon length $h$. This is a novel approach, as predictions of similarly long time spans are absent from literature.

# Model Structure

The model consists of 

- a GAT for spatial attention from graph, adjacency, and distance
- a Long-Term Branch, featuring an LSTM and a Temporal Attention Mechanism
- a Short-Term Branch, with multiple GRUs and Temporal Attention Mechanisms

OD matrices are loaded from the tensor, each representing network traffic within fixed 10-minute timeframes. These are subsequently processed by the GAT and spatial attention is encoded. Temporal modules learn traffic over time from outputs of the GAT. GRUs receive subsets of the data procesed by the LSTM, each training on repeating daily segments. 

![](https://github.com/timmhopp/LongTerm_Forecasting/blob/main/figures/model_structure.drawio.png)

