# Phishing URL Detector

A machine learning project that classifies a URL as **safe** or **phishing** using **logistic regression**, trained on a real dataset of about 450,000 URLs. The website runs entirely in the browser (plain HTML, CSS and JavaScript, no backend).

## Problem
Phishing links trick people into giving away passwords and money. Spotting them early is a real-life classification problem.

## Dataset
`URL dataset.csv`: 450,176 unique URLs with a label (345,738 legitimate, 104,438 phishing). It is not included in this repo because of its size. `train.py` expects it as input.

## Approach
1. **Features (23):** URL, domain and path length, dots and hyphens in the domain, digit ratio, `@` symbol, IP address instead of a domain name, HTTPS, slashes and query symbols, percent-encoded characters, risky keywords (login, verify...), risky domain endings, port number, file types like `.php`, URL shorteners, and more.
2. **Word features:** words from the domain and path, hashed into 4,096 buckets.
3. **Model:** logistic regression (scikit-learn, class-balanced, L2-regularised) trained on 80% of the data and evaluated on the other 20%.
4. **Website:** `train.py` writes the learned weights to `model.js`. `script.js` computes the same features in the browser and shows the phishing probability and the main reasons.

## Results (held-out test set of 90,036 URLs)
| Metric | Value |
|---|---|
| Accuracy | 99.8% |
| Precision | 99.4% |
| Recall | 99.6% |
| F1 | 99.5% |
| Confusion matrix | TP 20,802, TN 69,029, FP 119, FN 86 |

## Run locally
Open `index.html` in a browser. To retrain: `python train.py "URL dataset.csv"` (needs numpy, pandas, scikit-learn, scipy).

## Deploy on GitHub Pages
Settings, then Pages, choose branch `main` and folder `/ (root)`, and save.

## SML concepts used
Supervised learning, binary classification, feature engineering, feature hashing, logistic regression, regularisation, class imbalance (class weights), train/test split, accuracy, precision, recall, F1, confusion matrix.

## Limitations
- The dataset is biased: most legitimate URLs in it are short home pages, so some legitimate URLs with long paths or sign-in pages (for example a Google sign-in link) can be wrongly flagged as phishing.
- The model only looks at the URL text, not the page content, domain age or reputation.
- Educational project, not a real security tool.
