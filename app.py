import streamlit as st
import pickle
import requests

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered"
)

# ---------------- LOAD MODEL ----------------
model = pickle.load(open('model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

# ---------------- API KEY ----------------
API_KEY = "77ba07f29da0482bb688449b45b75043"   

# ---------------- UI ----------------
st.title("📰 Fake News Detection System")
st.markdown("### 🔍 Check whether a news article is **Real or Fake**")

st.write("This system uses Machine Learning + Online Verification")

# Input
input_text = st.text_area("📝 Enter News Text Here", height=150)

# ---------------- BUTTONS ----------------
col1, col2 = st.columns(2)

with col1:
    ml_button = st.button("🤖 Check using ML")

with col2:
    verify_button = st.button("🌐 Verify Online")
# ---------------- ML PREDICTION ----------------
if ml_button:
    if input_text:
        vec = vectorizer.transform([input_text])
        prediction = model.predict(vec)

        # 🔥 NEW (confidence score)
        prob = model.predict_proba(vec)[0]
        confidence = max(prob) * 100

        if prediction[0] == 1:
            st.success("✅ ML Prediction: This news is REAL")
        else:
            st.error("❌ ML Prediction: This news is FAKE")

        st.write(f"📊 Confidence: {confidence:.2f}%")

    else:
        st.warning("⚠️ Please enter some text")
# ---------------- ONLINE VERIFICATION ----------------
if verify_button:
    if input_text:
        query = " ".join(input_text.split()[:8])

        url = f"https://newsapi.org/v2/everything?q={query}&apiKey={API_KEY}"
        response = requests.get(url)
        data = response.json()

        if data["status"] == "ok":
            total = data["totalResults"]

            st.subheader("🌐 Online Verification Result")

            if total > 5:
                st.success("✅ Likely REAL (multiple sources found)")
            elif total > 0:
                st.info("🟡 Partially Verified (few sources found)")
            else:
                st.error("❌ No reliable sources found")

            st.subheader("📰 Related Articles")

            for article in data["articles"][:5]:
                st.markdown(f"**📰 {article['title']}**")
                st.markdown(f"[Read Article]({article['url']})")
                st.caption(f"Source: {article['source']['name']}")
                st.write("---")

        else:
            st.error("❌ API Error. Check your API key.")

    else:
        st.warning("⚠️ Please enter some text")

# ---------------- FOOTER ----------------
st.markdown("---")
st.caption("Developed using Machine Learning & Streamlit")