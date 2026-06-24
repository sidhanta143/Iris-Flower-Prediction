import streamlit as st
from PIL.ImageChops import hard_light

st.title(" Iris Flower prediction")
import pickle

st.image("iris.jpg", caption="My Image", use_container_width=True)

model=pickle.load(open('knn_model.pkl','rb'))
# with open("knn_model.pkl", "rb") as f:
    # model = pickle.load(f)
SepalLengthCm = st.slider("Sepal Length (cm)", 0.0, 8.0, 5.0)
SepalWidthCm = st.slider("Sepal Width (cm)", 0.0, 8.0, 3.0)
PetalLengthCm = st.slider("Petal Length (cm)", 0.0, 8.0, 4.0)
PetalWidthCm = st.slider("Petal Width (cm)", 0.0, 8.0, 1.0)

st.write("Selected values:",
         SepalLengthCm, SepalWidthCm, PetalLengthCm, PetalWidthCm)

if st.button("Predict"):
    input_data = [[SepalLengthCm, SepalWidthCm, PetalLengthCm, PetalWidthCm]]

    prediction = model.predict(input_data)

    st.success(f"Prediction: {prediction[0]}")

