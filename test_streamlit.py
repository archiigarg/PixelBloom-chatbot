import streamlit as st
import warnings
warnings.filterwarnings('ignore')

st.title("🤖 Test Chatbot")
st.write("This is a minimal test to see if Streamlit works")

if st.button("Test Button"):
    st.write("Button clicked! ✅")

st.write("If you can see this, Streamlit is working correctly.")