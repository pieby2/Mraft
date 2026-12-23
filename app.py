import gradio as gr
import spaces
from api.server import app as backend_app
import threading

@spaces.GPU
def dummy():
    return "GPU active"

demo = gr.Blocks()
with demo:
    gr.Markdown("Dummy Gradio App")
    btn = gr.Button("Initialize GPU")
    out = gr.Textbox()
    btn.click(fn=dummy, inputs=None, outputs=out)

app = demo

def custom_launch(*args, **kwargs):
    import uvicorn
    import time
    
    print("LOADING MODEL SYNCHRONOUSLY...")
    try:
        from api.inference import inference_pipeline
        inference_pipeline.load_model()
        print("MODEL LOADED OK!")
    except Exception as e:
        import traceback
        err = traceback.format_exc()
        print("FAILED TO LOAD MODEL:", err)
        with open("load_error.txt", "w") as err_f:
            err_f.write(err)
            
    # Run Gradio in the background on port 7861 to satisfy Hugging Face ZeroGPU startup
    gradio_kwargs = kwargs.copy()
    gradio_kwargs["server_port"] = 7861
    gradio_kwargs["prevent_thread_lock"] = True
    
    def run_gradio():
        # Call the original class method which is monkey-patched by `spaces`
        type(demo).launch(demo, *args, **gradio_kwargs)
        
    t = threading.Thread(target=run_gradio)
    t.daemon = True
    t.start()
    
    # Wait a tiny bit to ensure Gradio starts
    time.sleep(2)
    
    # Start our actual FastAPI backend on port 7860 (the one HF exposes to the user)
    port = kwargs.get("server_port", 7860)
    print(f"Starting MRAFT FastAPI on port {port}...")
    uvicorn.run(backend_app, host="0.0.0.0", port=port)

# Override the instance method
app.launch = custom_launch

if __name__ == "__main__":
    app.launch()