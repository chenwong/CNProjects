import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings, os, random, cv2
warnings.filterwarnings('ignore')
#import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
from PIL import Image
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Dropout, BatchNormalization, GlobalAveragePooling2D, Input
from tensorflow.keras.callbacks import EarlyStopping, LearningRateScheduler, TensorBoard, ModelCheckpoint
from tensorflow.keras.optimizers import AdamW
from tensorflow.keras.utils import plot_model, to_categorical
from tqdm.notebook import tqdm
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.regularizers import l2
from sklearn.utils import compute_class_weight

#loading data
BASE_IMG_DIR = "C:/Users/11589/PycharmProjects/PythonProject1/datasets/Animals-10/raw-img"

train_datagen = ImageDataGenerator(rescale=1/255.,validation_split=0.2)
test_datagen = ImageDataGenerator(rescale=1/255.,validation_split=0.2)

train_data = train_datagen.flow_from_directory(directory=BASE_IMG_DIR,
                                              target_size=(128,128),
                                              color_mode='rgb',
                                              class_mode='categorical',
                                              shuffle=True)

test_data = test_datagen.flow_from_directory(directory=BASE_IMG_DIR,
                                            target_size=(128,128),
                                            color_mode='rgb',
                                            class_mode='categorical',
                                            shuffle=False)


def visualize_sample_images(data_generator, class_names=None, sample_size=25):
    images, labels = next(data_generator)  # Get one batch
    plt.figure(figsize=(12, 12))

    for i in range(min(sample_size, len(images))):
        plt.subplot(5, 5, i + 1)
        plt.imshow(images[i])
        if class_names is not None:
            label_index = int(labels[i]) if labels.ndim == 1 else labels[i].argmax()
            plt.title(class_names[label_index], color='blue', fontsize=10)
        else:
            plt.title(f"Label: {labels[i]}", fontsize=9)
        plt.axis('off')

    plt.tight_layout()
    plt.show()

classes = list(os.listdir(BASE_IMG_DIR))
print(classes)

'''
visualize_sample_images(data_generator=train_data,
                       class_names=classes,
                       sample_size=25)
'''
#define model
def create_cnn_model(input_shape, num_classes):
    model = Sequential(name='simplified_animal_detector')

    # Input layer
    model.add(Input(shape=input_shape))

    # Block 1
    model.add(Conv2D(32, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(1e-4)))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(BatchNormalization())

    # Block 2
    model.add(Conv2D(64, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(1e-4)))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(BatchNormalization())

    # Global average pooling
    model.add(GlobalAveragePooling2D())

    # Dense block
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.2))

    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.3))

    # Output layer
    model.add(Dense(num_classes, activation='softmax'))
    return model

input_shape = (128,128,3)

model = create_cnn_model(input_shape,len(classes))
model.summary()

#Model Training & Evaluation
model.compile(loss='categorical_crossentropy',optimizer='adam',metrics=['accuracy'])
def gradual_decay_schedule(epoch, lr):
    return max(lr * 0.97, 1e-4)
callbacks = [
    EarlyStopping(monitor='val_accuracy',mode='max',patience=12,start_from_epoch=5,verbose=1,restore_best_weights=True),
    LearningRateScheduler(schedule=gradual_decay_schedule,verbose=1),
    TensorBoard(log_dir='./',histogram_freq=1,write_graph=True,embeddings_freq=1,update_freq='epoch'),
    ModelCheckpoint(filepath='animal_classifier.keras',monitor='val_accuracy',mode='max',save_best_only=True,save_freq='epoch',verbose=1)
]

r = model.fit(
    train_data,
    epochs=100,
    callbacks=callbacks,
    validation_data=test_data,
    verbose=1
)
model.save('C:/Users/11589/PycharmProjects/PythonProject1/main/Animals-2.h5')




