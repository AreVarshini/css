import gradio as gr
import numpy as np
import joblib

model = joblib.load("model/plant_model.pkl")

def predict(temp, humidity, usage):
    x = np.array([[temp, humidity, usage]])
    pred = model.predict(x)[0]
    prob = model.predict_proba(x)[0][1] * 100

    if pred == 1:
        return round(prob, 2), "🌿 Snake Plant", "This room is great for plants! Just water weekly."
    else:
        return round(prob, 2), "🌵 Cactus", "Dry and rough? Get a cactus. Low maintenance."

demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Slider(15, 40, label="🌡️ Temperature (°C)"),
        gr.Slider(20, 100, label="💧 Humidity (%)"),
        gr.Slider(0.0, 5.0, step=0.1, label="⚙️ Appliance Usage")
    ],
    outputs=[
        gr.Number(label="Plant-Friendly Score"),
        gr.Text(label="Suggested Plant"),
        gr.Text(label="Care Tip")
    ],
    title="🌿 PlantPal AI",
    description="Can your room keep a plant alive? Test it below!"
)

if __name__ == "__main__":
    demo.launch()
