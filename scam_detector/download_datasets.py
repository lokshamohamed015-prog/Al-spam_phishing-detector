"""Download public SMS spam corpora and merge them with the project's seed data.
Run: python download_datasets.py
Sources: UCI SMS Spam Collection (English), Arabic-SMS-Spam-Data (Arabic).
"""
from pathlib import Path
import io, zipfile, requests, pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
DATA.mkdir(exist_ok=True)
SOURCES = [
    ('UCI SMS Spam Collection', 'https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip'),
    ('Arabic SMS Spam Dataset', 'https://raw.githubusercontent.com/KhalidAlsantali/Arabic-SMS-Spam-Data/main/dataset/Arabic_Spam.csv'),
]

def get(url):
    r = requests.get(url, timeout=60); r.raise_for_status(); return r.content

frames = []
seed = pd.read_csv(DATA / 'messages.csv')
seed = seed[['text','label']].copy(); seed['source'] = 'project_seed'
frames.append(seed)

# UCI: tab-separated label + message, 5,574 English SMS messages.
try:
    raw = get(SOURCES[0][1])
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        name = next(n for n in z.namelist() if 'SMSSpamCollection' in n)
        uci = pd.read_csv(z.open(name), sep='\t', header=None, names=['label','text'], quoting=3, on_bad_lines='skip')
    uci['label'] = uci.label.map({'ham':'ham','spam':'spam'})
    uci['source'] = 'UCI_SMS_Spam_Collection'
    frames.append(uci[['text','label','source']].dropna())
    print('Downloaded UCI:', len(uci))
except Exception as e:
    print('UCI download failed:', e)

# Arabic public corpus: metadata documents 494 SMS rows, 1=spam and 0=not spam.
try:
    ar = pd.read_csv(io.BytesIO(get(SOURCES[1][1])))
    text_col = next(c for c in ar.columns if c.strip().lower() in ('sms','message','text'))
    label_col = next(c for c in ar.columns if c.strip().lower() in ('sentiment','label','class'))
    ar = ar[[text_col,label_col]].rename(columns={text_col:'text', label_col:'raw_label'})
    ar['label'] = pd.to_numeric(ar.raw_label, errors='coerce').map({0:'ham',1:'spam'})
    ar['source'] = 'Arabic_SMS_Spam_Dataset'
    frames.append(ar[['text','label','source']].dropna())
    print('Downloaded Arabic:', len(ar))
except Exception as e:
    print('Arabic dataset download failed:', e)

all_data = pd.concat(frames, ignore_index=True)
all_data['text'] = all_data.text.astype(str).str.strip()
all_data = all_data[(all_data.text.str.len() > 2) & all_data.label.isin(['ham','spam'])]
all_data['dedupe'] = all_data.text.str.lower().str.replace(r'\s+',' ',regex=True)
all_data = all_data.drop_duplicates('dedupe').drop(columns='dedupe')
all_data[['text','label']].to_csv(DATA/'messages.csv', index=False, encoding='utf-8-sig')
all_data[['text','label','source']].to_csv(DATA/'messages_with_sources.csv', index=False, encoding='utf-8-sig')
print('\nMerged dataset:', len(all_data))
print(all_data.groupby(['source','label']).size().to_string())
print('\nSaved data/messages.csv and data/messages_with_sources.csv')
