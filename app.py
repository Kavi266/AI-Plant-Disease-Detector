import tensorflow as tf
import cv2
import numpy as np

print("Loading AI model...")
model = tf.keras.models.load_model("plant_model.h5")
print("Model Loaded ✅")

# Read image
img = cv2.imread("leaf.jpg")

if img is None:
    print("❌ Image not found. Put leaf.jpg in project folder")
    exit()

img = cv2.resize(img, (224,224))
img = img / 255.0
img = np.reshape(img, (1,224,224,3))

prediction = model.predict(img)
predicted_index = np.argmax(prediction)

# All disease classes
classes = [
'Pepper__bell___Bacterial_spot',
'Pepper__bell___healthy',
'Potato___Early_blight',
'Potato___Late_blight',
'Potato___healthy',
'Tomato_Bacterial_spot',
'Tomato_Early_blight',
'Tomato_Late_blight',
'Tomato_Leaf_Mold',
'Tomato_Septoria_leaf_spot',
'Tomato_Spider_mites_Two_spotted_spider_mite',
'Tomato_Target_Spot',
'Tomato_Tomato_YellowLeaf_Curl_Virus',
'Tomato_Tomato_mosaic_virus',
'Tomato_healthy'
]

disease = classes[predicted_index]

# Solutions dictionary
solutions = {

"Pepper__bell___Bacterial_spot":("Use copper fungicide","செம்பு மருந்து தெளிக்கவும்"),
"Pepper__bell___healthy":("Plant is healthy","செடி ஆரோக்கியமாக உள்ளது"),

"Potato___Early_blight":("Use fungicide spray","பூஞ்சை மருந்து தெளிக்கவும்"),
"Potato___Late_blight":("Remove infected leaves","பாதிக்கப்பட்ட இலைகளை நீக்கவும்"),
"Potato___healthy":("Plant is healthy","செடி ஆரோக்கியமாக உள்ளது"),

"Tomato_Bacterial_spot":("Use copper fungicide","செம்பு மருந்து தெளிக்கவும்"),
"Tomato_Early_blight":("Use fungicide","பூஞ்சை மருந்து தெளிக்கவும்"),
"Tomato_Late_blight":("Use copper fungicide","செம்பு மருந்து தெளிக்கவும்"),
"Tomato_Leaf_Mold":("Improve air circulation & use fungicide","காற்றோட்டம் அதிகரித்து மருந்து தெளிக்கவும்"),
"Tomato_Septoria_leaf_spot":("Remove infected leaves","பாதிக்கப்பட்ட இலைகளை நீக்கவும்"),
"Tomato_Spider_mites_Two_spotted_spider_mite":("Use neem oil spray","வேப்பெண்ணெய் தெளிக்கவும்"),
"Tomato_Target_Spot":("Apply recommended fungicide","பரிந்துரைக்கப்பட்ட பூஞ்சை மருந்து தெளிக்கவும்"),
"Tomato_Tomato_YellowLeaf_Curl_Virus":("Control whiteflies","வெள்ளை ஈக்களை கட்டுப்படுத்தவும்"),
"Tomato_Tomato_mosaic_virus":("Remove infected plants","பாதிக்கப்பட்ட செடிகளை நீக்கவும்"),
"Tomato_healthy":("Plant is healthy","செடி ஆரோக்கியமாக உள்ளது"),
}

solution = solutions.get(disease,("Please try another image","மற்றொரு படத்தை முயற்சிக்கவும்"))

print("\n🌿 Disease Detected:", disease)
print("💊 Solution:", solution[0])
print("🇮🇳 தமிழ்:", solution[1])