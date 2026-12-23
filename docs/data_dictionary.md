# Sentiment Review Data Dictionary

| Field | Type | Meaning |
|---|---|---|
| review_id | string | Synthetic review identifier |
| timestamp | datetime | Deterministic demonstration timestamp |
| text | string | Fictional review text |
| topic | string | One of six demonstration topics |
| true_label | string | Ground-truth negative, neutral, or positive sentiment |
| phrase_family | string | Source template family used for leakage-safe splitting |
| typo_noise | boolean | Whether a typographical variation was generated |
| negation | boolean | Whether explicit negation text is present |
| mixed | boolean | Whether the review contains mixed-clause contrast |
| split | string | train, validation, or test family partition |
