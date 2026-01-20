from keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os, random, cv2
import matplotlib.pyplot as plt
import numpy as np

# 加载模型
model = load_model('C:/Users/11589/PycharmProjects/PythonProject1/main/Animals-2.h5')

# 打印加载的模型结构
#print (model.summary())
BASE_IMG_DIR = "C:/Users/11589/PycharmProjects/PythonProject1/datasets/Animals-10/raw-img"

def predict_on_sample_image(input_img_file,model,class_labels):
    image = cv2.imread(input_img_file)
    image = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    image = cv2.resize(image,(128,128))
    image = image / 255.
    image = np.expand_dims(image,axis=0)

    prediction = model.predict(image,verbose=0)
    predicted_class = np.argmax(prediction,axis=-1)[0]
    class_name = class_labels[predicted_class]

    plt.imshow(image[0])
    plt.axis('off')
    plt.title(f"Prediction: {class_name} Confidence Score: {np.max(prediction):.2f}",fontsize=18,fontweight='bold',color='magenta',pad=20)
    plt.show();
classes = list(os.listdir(BASE_IMG_DIR))
image_label_mapping = {idx: value for idx, value in enumerate(classes)}

random_class = random.choice(os.listdir(BASE_IMG_DIR))
class_path = os.path.join(BASE_IMG_DIR, random_class)
random_img = random.choice(os.listdir(class_path))
#sample_test_image = os.path.join(class_path, random_img)
sample_test_image="C:/Users/11589/PycharmProjects/PythonProject1/datasets/Animals-10/raw-img/cane/OIP-_6Rc2FXOSBnWvJHlGQX2EwHaE8.jpeg"
predict_on_sample_image(sample_test_image, model, image_label_mapping)