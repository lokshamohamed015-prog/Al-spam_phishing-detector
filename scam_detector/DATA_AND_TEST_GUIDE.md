# Dataset expansion and realistic testing

## 1) Expand training data
Run:

```bash
pip install -r requirements.txt
python download_datasets.py
```

The script merges the existing seed examples with two public corpora:
- UCI SMS Spam Collection: 5,574 English SMS messages (ham/spam).
- Arabic-SMS-Spam-Data: an Arabic corpus whose repository metadata reports 494 SMS examples (0=not spam, 1=spam).

It removes exact/whitespace-normalized duplicates and writes:
- `data/messages.csv` — training input used by `train.py`.
- `data/messages_with_sources.csv` — same records with source attribution.

If a source cannot be downloaded, the script keeps the available data and reports the failure. Check the printed source/class counts before training.

## 2) Train and test

```bash
python train.py
python evaluate_realistic.py
```

`data/realistic_test.csv` is a separate, manually curated challenge set with Arabic and English messages. It includes difficult legitimate examples (for example, a genuine OTP or transaction alert) and scams. It is deliberately not merged into training data. Results are written to `realistic_test_results.csv`.

Important: this challenge set is hand-curated for realistic scenarios; it is not a live, independently collected sample of current attacks. For a formal real-world claim, collect consented and anonymized messages, have at least two people label them, resolve disagreements, and keep that set untouched until final evaluation.

## 3) Scope limitation
The current model is binary (`ham` vs `spam`). It does not yet distinguish ordinary spam from phishing as separate classes. The public UCI corpus is English and older; the Arabic corpus is small. Report results separately by language/source where possible, and do not present performance on these datasets as proof of detecting every current phishing campaign.

## Sources
- UCI SMS Spam Collection: https://archive.ics.uci.edu/dataset/228/sms
- Arabic SMS Spam Data repository: https://github.com/KhalidAlsantali/Arabic-SMS-Spam-Data
