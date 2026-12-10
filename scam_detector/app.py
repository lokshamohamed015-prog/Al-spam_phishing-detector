import joblib, numpy as np, streamlit as st
from pathlib import Path
from train import build, extra_features, normalize, URL
st.set_page_config(page_title="كاشف رسائل النصب", page_icon="🛡️")
st.title("🛡️ كاشف رسائل النصب (عربي/مصري)")
BASE_DIR = Path(__file__).resolve().parent
vec, model = joblib.load(BASE_DIR / "model.joblib")
msg = st.text_area("الصق الرسالة هنا", height=150)
if st.button("افحص") and msg.strip():
    X = build(vec, [msg]); p = model.predict_proba(X)[0, 1]
    if p >= 0.5: st.error(f"⚠️ رسالة مشبوهة (نسبة الثقة {p:.0%})")
    else: st.success(f"✅ تبدو آمنة (احتمال النصب {p:.0%})")
    st.progress(float(p))
    f = extra_features([msg])[0]
    reasons = []
    if f[0]: reasons.append("فيها رابط")
    if f[1]: reasons.append("الرابط دومينه مشبوه (.top / .xyz / رابط مختصر)")
    if f[2]: reasons.append("لغة استعجال وتهديد")
    if f[3]: reasons.append("بتطلب بيانات حساسة (OTP / رقم قومي / بطاقة)")
    st.subheader("ليه؟")
    st.write("• " + "\n• ".join(reasons) if reasons else "مفيش مؤشرات واضحة من الـ features الإضافية")
    names = vec.get_feature_names_out(); coef = model.coef_[0][:len(names)]
    idx = vec.transform([normalize(msg)]).nonzero()[1]
    top = sorted(idx, key=lambda i: -coef[i])[:5]
    st.caption("أكتر أجزاء نص أثرت ناحية 'نصب': " + " | ".join(names[i] for i in top))
