import cv2
from keras.models import load_model
from PIL import Image
import numpy as np

model=load_model('BrainTumor10Epochs.h5')

img = cv2.imread(r"C:\Users\TEMP\OneDrive\Desktop\Brain-tumor-detection\pred\pred0.jpg")

img=Image.fromarray(img)

img=img.resize((64,64))

img=np.array(img)

input_img=np.expand_dims(img, axis=0)

result = model.predict(input_img)
result = (result > 0.5).astype(int)
print(result)




