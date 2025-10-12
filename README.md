**Status:** Archive (code is provided as-is, no updates expected)

# Complementary-Patents-Dataset

Code and data from the paper “Complementary Patent Recommendations Based on Transaction Relationships and Temporal Graph Attention”

This article proposes a method for obtaining complementary patent datasets by extracting transaction relationships between patents, and incorporates a temporal attention mechanism into graph neural networks for link prediction to achieve complementary patent recommendations. There are multiple transfer categories in patent transfer records. This article delves into direct transactions and joint research records, and constructs a complementary patent identification index through transfer frequency and technical distance. It can quantify the score of complementary patents and thus construct a complementary patent dataset. This article combines various text representation learning and graph neural network algorithms to select the optimal model combination for complementary patent recommendation.

## Requirements

To run this code you need the following:

| Libraries     | version |
| ------------- | ------- |
| numpy         | 1.26.4  |
| pandas        | 2.2.3   |
| requests      | 2.32.3  |
| scikit-learn  | 1.5.2   |
| gensim        | 4.3.3   |
| tensorflow    | 2.18.0  |
| torch         | 2.4.1+cu118   |

The environment configuration of the code may vary, please modify it according to the specific situation. The above content is for reference only.

## Usage

The comments in the code have been changed from Chinese to English. Part of the data is published by USPTO, and the data in Data/Complementary patents is the final complementary patent dataset.

### Process

- Perform data preprocessing on patent transfer data and patent authorization data separately using the files in 'Data_preprocessing'.
- Merge patent transfer data and patent grant data together using the files in 'Dataset_comstruction', extract corresponding transaction relationships, and ultimately construct a complementary patent dataset. The file code also includes some visual analysis of the dataset.
