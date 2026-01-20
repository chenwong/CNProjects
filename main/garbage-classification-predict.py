import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from keras.models import load_model

# Settings
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32

# Data paths
data_dir = "C:/Users/11589/PycharmProjects/PythonProject1/datasets/Garbage_Dataset_Classification/images"
classes = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

#加载模型
model = load_model('C:/Users/11589/PycharmProjects/PythonProject1/main/garbage_classification_model.h5')

# Function for predicting new images
def predict_image(image_path, model, class_names):
    img = Image.open(image_path)
    img = img.resize((IMG_HEIGHT, IMG_WIDTH))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    predicted_class = np.argmax(prediction)
    confidence = np.max(prediction)

    plt.figure(figsize=(8, 6))
    plt.imshow(img)
    plt.title(f'Predicted: {class_names[predicted_class]}\nConfidence: {confidence:.2f}')
    plt.axis('off')
    plt.show()

    return class_names[predicted_class], confidence


# Function to predict multiple images
def predict_multiple_images(image_paths, model, class_names):
    """
    Predict classes for multiple images

    Args:
        image_paths: list of paths to images
        model: trained model
        class_names: list of class names
    """
    results = []

    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.ravel()

    for i, image_path in enumerate(image_paths):
        if i >= 10:  # Limit to 10 images
            break

        try:
            img = Image.open(image_path)
            img = img.resize((IMG_HEIGHT, IMG_WIDTH))
            img_array = np.array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            prediction = model.predict(img_array, verbose=0)
            predicted_class_idx = np.argmax(prediction)
            confidence = np.max(prediction)
            predicted_class = class_names[predicted_class_idx]

            # Display image with prediction
            axes[i].imshow(img)
            axes[i].set_title(f'{predicted_class}\nConf: {confidence:.2f}')
            axes[i].axis('off')

            results.append({
                'image_path': image_path,
                'predicted_class': predicted_class,
                'confidence': confidence,
                'all_predictions': prediction[0]
            })

            print(f"Image {i + 1}: {os.path.basename(image_path)}")
            print(f"  Predicted: {predicted_class}")
            print(f"  Confidence: {confidence:.4f}")
            print("-" * 50)

        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            results.append({
                'image_path': image_path,
                'error': str(e)
            })

    plt.tight_layout()
    plt.savefig('multiple_predictions.png')
    plt.show()

    return results


# Example usage for multiple images
def predict_10_random_test_images():
    """
    Predict 10 random images from the test dataset
    """
    print("\n" + "=" * 60)
    print("PREDICTING 10 RANDOM IMAGES FROM TEST SET")
    print("=" * 60)

    # Collect 10 random images from each class
    test_images = []
    for class_name in classes:
        class_path = os.path.join(data_dir, class_name)
        if os.path.exists(class_path):
            images = [os.path.join(class_path, img) for img in os.listdir(class_path)[:2]]  # 2 from each class
            test_images.extend(images)

    # Shuffle and take 10
    np.random.shuffle(test_images)
    selected_images = test_images[:10]

    # Predict
    results = predict_multiple_images(selected_images, model, classes)

    return results


# Function to predict images from a specific folder
def predict_images_from_folder(folder_path, model, class_names, num_images=10):
    """
    Predict images from a specific folder

    Args:
        folder_path: path to folder containing images
        model: trained model
        class_names: list of class names
        num_images: number of images to predict
    """
    if not os.path.exists(folder_path):
        print(f"Folder {folder_path} does not exist!")
        return []

    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    image_paths = []

    for file in os.listdir(folder_path):
        if any(file.lower().endswith(ext) for ext in image_extensions):
            image_paths.append(os.path.join(folder_path, file))

    if not image_paths:
        print("No images found in the folder!")
        return []

    # Take up to num_images
    selected_images = image_paths[:min(num_images, len(image_paths))]

    print(f"\nPredicting {len(selected_images)} images from {folder_path}:")
    results = predict_multiple_images(selected_images, model, class_names)

    return results


# Additional data information
print("\nAdditional information:")
total_images = sum([len(os.listdir(os.path.join(data_dir, cls))) for cls in classes])
print(f"Total images: {total_images}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Image size: {IMG_HEIGHT}x{IMG_WIDTH}")

# ===== PREDICTION SECTION =====
print("\n" + "=" * 60)
print("RUNNING PREDICTIONS ON 10 IMAGES")
print("=" * 60)

# Option 1: Predict 10 random images from test set
#test_results = predict_10_random_test_images()

# Option 2: Uncomment below to predict images from a specific folder
# folder_to_predict = "path/to/your/test/images"
# folder_results = predict_images_from_folder(folder_to_predict, model, classes, 10)

folder_to_predict = "C:/Users/11589/PycharmProjects/PythonProject1/datasets/Garbage_Dataset_Classification/images/glass"
folder_results = predict_images_from_folder(folder_to_predict, model, classes, 10)

# Option 3: Uncomment below to predict specific image paths
#specific_images = [
#     "path/to/image1.jpg",
#     "path/to/image2.jpg",
#     # ... add up to 10 images
 #]
#specific_results = predict_multiple_images(specific_images, model, classes)

print("\nPrediction completed!")
print("Results saved in 'multiple_predictions.png'")