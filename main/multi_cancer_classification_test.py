from keras.models import load_model
import tensorflow as tf

# 加载模型
model = load_model('C:/Users/11589/PycharmProjects/PythonProject1/main/Cancer_Classification.keras')

batch_size = 32
img_height = 224
img_width = 224

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    directory="C:/Users/11589/PycharmProjects/PythonProject1/datasets/Cancer_Dataset//val",
    image_size=(img_height, img_width),
    batch_size=batch_size,
    label_mode='categorical'
)
loss, acc = model.evaluate(val_ds)
print(f"Test Loss: {loss:.3f}")
print(f"Test Accuracy: {acc:.2f}")

