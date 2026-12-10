# Egyptian Scam Message Detector
pip install -r requirements.txt
python make_seed_data.py   # بيانات مبدئية (استبدلوها/كبّروها برسائل حقيقية)
python train.py            # مقارنة النماذج + confusion_matrices.png
streamlit run app.py       # الواجهة
