from tensorflow.keras.models import load_model
import cv2, numpy as np

def preprocess(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (220,150))
    img = img.astype('float32')/255.0
    return np.expand_dims(img, axis=(0,-1))

classifier = load_model('signature_classifier.h5')
pred = classifier.predict(preprocess('new_signature.png'))[0][0]
print("✅ Genuine" if pred>0.5 else "🚨 Forged", "Confidence:", round(pred if pred>0.5 else 1-pred,2))
