# VibeScan: tweet sentiment analysis

**Upload a file of tweets and see whether people are positive, neutral or negative.**

**[Try the live app](https://nlp-twitter-sentiment-analysis.streamlit.app/)**. If it is asleep, click the wake-up button and allow a few minutes.

![Word cloud of the most common words in the training tweets](assets/word-cloud.png)

## The problem

Airlines get thousands of tweets, far too many to read one by one. VibeScan labels each one automatically, so a team can see the overall mood and the words behind it.

## Result

The final model reaches **73% accuracy** on 3,660 tweets it had never seen. Always guessing "negative", the most common label, would score 63%.

| Model | Accuracy | Macro F1 |
|---|---|---|
| Random forest | 0.66 | 0.37 |
| Decision tree | 0.68 | 0.48 |
| **XGBoost (final)** | **0.73** | **0.64** |

Macro F1 counts all three moods equally. It matters here because most tweets are negative, and the simpler models reached their accuracy by mostly predicting "negative".

**Where it struggles:** it finds 86% of negative tweets but only 48% of neutral ones. It was trained on airline tweets, so expect lower accuracy on other topics.

## Approach

1. Cleaned 14,640 airline tweets by removing links, mentions, hashtags and symbols
2. Removed common filler words and reduced words to their base form
3. Turned the text into numbers with TF-IDF
4. Compared three models, tuning XGBoost with a grid search
5. Built a Streamlit app that labels tweets from a CSV file

**Built with** Python, NLTK, scikit-learn, XGBoost, WordCloud and Streamlit. The full analysis is in [the notebook](model.ipynb).

## Run it locally

```bash
git clone https://github.com/rahulbohra57/VibeScan-Twitter-Sentiment-Engine-NLP.git
cd VibeScan-Twitter-Sentiment-Engine-NLP
pip install -r requirements.txt
streamlit run app.py
```

## Next steps

- Balance the classes to improve results on neutral tweets
- Compare against a pretrained transformer model
