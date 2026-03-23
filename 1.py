from inference_sdk import InferenceHTTPClient

# Initialize Roboflow client
CLIENT = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key="1GStBufTAyeFs1WazV8g"
)

# Image path
image_path = r"test13.jpg"

# Run inference
result = CLIENT.infer(
    image_path,
    model_id="thermal_detection-quqfu/1"
)

# Extract prediction
prediction = result["predictions"][0]

print(f"Class: {prediction['class']}")
print(f"Confidence: {prediction['confidence']:.2f}")