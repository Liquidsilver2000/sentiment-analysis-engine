# Sentiment Analysis Methodology

This project is a synthetic, local sentiment-routing experiment. The corpus is generated
deterministically from fictional review templates. Sixty phrase families are split 42/9/9
for train, validation, and test sets, with no family crossing partitions.

The TF-IDF classifier uses word unigram and bigram features, then class-balanced logistic
regression. The logistic regularization value is selected by validation macro F1. The test
partition is used only for final reporting. Confidence routing accepts a raw class prediction
at a chosen threshold or routes it to review when confidence is below the threshold.

True neutral predictions remain distinct from low-confidence review abstentions. Coverage is
the accepted fraction of test predictions. Accepted-only macro F1 excludes review rows and
must be interpreted together with coverage.
