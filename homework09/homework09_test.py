import numpy as np
import onnxruntime as ort
from PIL import Image

# Load image
image = Image.open("sample.jpeg").convert("RGB")

# Preprocessing
def prepare_image(image):
    image = image.resize((200, 200), Image.Resampling.BILINEAR)

    array = np.asarray(image, dtype=np.float32) / 255.0

    array = (
        array - np.array([0.485, 0.456, 0.406], dtype=np.float32)
    ) / np.array([0.229, 0.224, 0.225], dtype=np.float32)

    return np.transpose(array, (2, 0, 1))[None, ...]

tensor = prepare_image(image)

# Question 3
q3 = tensor[0, 0, 0, 0]
print("Q3:", round(float(q3), 3))

# Load reference ONNX model
session = ort.InferenceSession(
    "hair_classifier_v1.onnx",
    providers=["CPUExecutionProvider"]
)

# Inspect model
print("Input:", session.get_inputs()[0].name)
print("Output:", session.get_outputs()[0].name)

# Question 4
output = session.run(
    ["output"],
    {"input": tensor}
)[0]

q4 = float(output.flatten()[0])

print("Q4:", round(q4, 3))