# 🎓 Student Placement Prediction — ANN

My second ANN project. A college practice problem that I went back 
and built fully on my own to understand binary classification better.

## About
Predicts whether a student gets placed or not based on CGPA and IQ.
Simple dataset — 100 students, 2 features, binary output (0 or 1).

## Results
Accuracy: 85%

## Tech Stack
Python, PyTorch, Pandas, Scikit-learn, Streamlit

## What I Learned
- BCEWithLogitsLoss — for binary classification (0 or 1 output)
- Never scale a binary target
- sigmoid — converts model output into probability between 0 and 1
- If probability above 0.5 → Placed, below 0.5 → Not Placed

## Project Structure
- Placement.csv — Dataset
- Placements.ipynb — Main notebook
- app.py — Streamlit app (run locally)
- Placement.pth — Saved model weights
- scaler.pkl — Saved scaler

## How to Run
1. Clone the repo
2. Install dependencies
```
pip install torch pandas scikit-learn streamlit
```
3. Run the notebook first to generate Placement.pth and scaler.pkl
4. Launch the app
```
streamlit run app.py
```

> Note: Placement.pth and scaler.pkl are not included.
> Run the notebook first to generate them.

## Honest Note
This was a college practice problem. I went back and built it 
fully on my own to understand binary classification properly.
Took AI help for Streamlit and a few small bug fixes.
Predictions are not perfect yet — but that is okay. Still learning.

## Author
Vishnu
Hyderabad, India# student-placement-prediction
