
import streamlit as st
import numpy as np
import torch
import torch.nn as nn
import pickle

# Load saved scaler
with open("scaler.pkl", "rb") as f:
    x_scaler = pickle.load(f)

# Rebuild model — same architecture as notebook
model = nn.Sequential(
    nn.Linear(2, 32),
    nn.ReLU(),
    nn.Linear(32, 1)
)
model.load_state_dict(torch.load("Placement.pth", map_location="cpu"))
model.eval()

def predict_placement(cgpa, iq):
    # ✅ Simple — just 2 features, no encoding needed
    new_np     = np.array([[cgpa, iq]])
    new_scaled = x_scaler.transform(new_np)
    tensor     = torch.from_numpy(new_scaled).float()

    with torch.no_grad():
        logit = model(tensor)
        prob  = torch.sigmoid(logit).item()
        perd  = 1 if prob > 0.5 else 0

    return perd, round(prob * 100, 2)

# Streamlit UI
st.title("🎓 Placement Checker")
st.markdown("Enter your details to check placement chances.")

col1, col2 = st.columns(2)

with col1:
    cgpa = st.slider("CGPA", 0.0, 10.0, 7.0, step=0.1)  # ✅ was labeled Bathrooms

with col2:
    iq = st.number_input("IQ", min_value=50, max_value=200, value=120)  # ✅ realistic IQ range

if st.button("Check Placement"):
    result, prob = predict_placement(cgpa, iq)

    if result == 1:
        st.success(f"✅ Likely to be Placed! (Confidence: {prob}%)")
    else:
        st.error(f"❌ Not Likely to be Placed. (Confidence: {100 - prob}%)")
