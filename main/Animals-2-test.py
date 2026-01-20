from datetime import datetime
from keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# 加载模型
model = load_model('C:/Users/11589/PycharmProjects/PythonProject1/main/Animals-2.h5')

# 打印加载的模型结构
#print (model.summary())
BASE_IMG_DIR = "C:/Users/11589/PycharmProjects/PythonProject1/datasets/Animals-10/raw-img"

test_datagen = ImageDataGenerator(rescale=1/255.,validation_split=0.2)
test_data = test_datagen.flow_from_directory(directory=BASE_IMG_DIR,
                                            target_size=(128,128),
                                            color_mode='rgb',
                                            class_mode='categorical',
                                            shuffle=False)
loss, acc = model.evaluate(test_data)
print(f"Test Loss: {loss:.3f}")
print(f"Test Accuracy: {acc:.2f}")