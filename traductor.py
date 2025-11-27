import os
import time
import mlflow
from openai import OpenAI
import gradio as gr
from dotenv import load_dotenv

mlflow_url = os.getenv("MLFLOW_TRACKING_URI")

if mlflow_url is None:
    load_dotenv()
    mlflow_url = os.getenv("mlflow_uri")

#API_key
api_key = os.getenv("gemini_api_key")

mlflow.set_tracking_uri(mlflow_url)
mlflow.set_experiment("App-Traductor")
client = OpenAI(
  base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
  api_key=api_key,
)

def traductor(text, target_language):
      with mlflow.start_run():
        start_time = time.time()

        prompt = f"Traduce el siguiente texto al {target_language}:\n\n{text}\n\nResponde solo con la traducción."
        
        mlflow.log_param("idioma_objetivo", target_language)
        mlflow.log_param("longitud_original", len(text))
        mlflow.log_param("modelo_usado", "gemini-2.5-flash")

        try:
            response = client.chat.completions.create(
                model="gemini-2.5-flash",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=800
            )
            translation = response.choices[0].message.content.strip()

            end_time = time.time()
            latency_ms = (end_time - start_time) * 1000

            mlflow.log_metric("latencia_ms", round(latency_ms, 2))
            mlflow.log_metric("longitud_respuesta", len(translation))

            mlflow.log_text(text, "input_text.txt")
            mlflow.log_text(translation, "output_translation.txt")

            return translation
            
        except Exception as e:
            mlflow.log_param("error", str(e))
            return f"Error: {e}"
        
LANGUAGES = [
    "English", "Spanish", "French", "German", "Italian",
    "Portuguese", "Dutch", "Russian", "Japanese", "Chinese (Simplified)"
]

with gr.Blocks() as demo:
    gr.Markdown("# App traductor")
    with gr.Row():
        with gr.Column():
            text = gr.Textbox(label="Texto", lines=5)
            lang = gr.Dropdown(choices=LANGUAGES, label= "Elige un lenguaje",value="English")
            translate = gr.Button("Traducir")
            output = gr.Textbox(label="Traducción", lines=5)
            translate.click(fn=traductor, inputs=[text, lang], outputs=output)

demo.launch(server_name="0.0.0.0", server_port=7860)