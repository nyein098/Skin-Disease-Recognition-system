import os
import cv2
import numpy as np
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from tkinter import Tk, Button, Label
from tkinter.filedialog import askopenfilename
from PIL import Image, ImageTk
import webbrowser

# ==========================
# SETTINGS
# ==========================
IMG_SIZE = 224
MODEL_PATH = "skin_model_transfer.h5"
EPOCHS = 15
BATCH_SIZE = 8
CONFIDENCE_THRESHOLD = 0.60
RESULT_FOLDER = "results"
classes = ['Acne', 'Ringworm', 'Normal Skin', 'Basal Cell Carcinoma']

os.makedirs(RESULT_FOLDER, exist_ok=True)

# ==========================
# Resize with Padding
# ==========================
def resize_with_padding(img, target_size=IMG_SIZE):
    h, w = img.shape[:2]
    scale = target_size / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)
    resized = cv2.resize(img, (new_w, new_h))
    canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    x_offset = (target_size - new_w) // 2
    y_offset = (target_size - new_h) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
    return canvas

# ==========================
# Load Dataset
# ==========================
def load_dataset(dataset_path="dataset"):
    X, y = [], []
    class_indices = {cls.lower(): idx for idx, cls in enumerate(classes)}

    if not os.path.exists(dataset_path):
        return np.array(X, dtype=np.float32), np.array(y)

    for cls in classes:
        cls_path = os.path.join(dataset_path, cls)
        if not os.path.exists(cls_path):
            cls_path = os.path.join(dataset_path, cls.lower())
            if not os.path.exists(cls_path):
                continue

        for file in os.listdir(cls_path):
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(cls_path, file)
                img = cv2.imread(img_path)
                if img is None:
                    continue
                img = resize_with_padding(img)
                X.append(img)
                y.append(class_indices[cls.lower()])

    X = np.array(X, dtype=np.float32)
    y = to_categorical(y, num_classes=len(classes))
    return X, y

# ==========================
# Build Model
# ==========================
def build_model():
    base_model = MobileNetV2(weights='imagenet',
                             include_top=False,
                             input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    output = Dense(len(classes), activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=output)
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

# ==========================
# Overlay Prediction
# ==========================
def overlay_results(img, prediction_probs):
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.3
    thickness = 1

    top_idx = np.argmax(prediction_probs)
    top_conf = prediction_probs[top_idx]

    if top_conf >= CONFIDENCE_THRESHOLD:
        text = f"Prediction: {classes[top_idx]} ({top_conf*100:.2f}%)"
        color = (0, 255, 0)
        cv2.putText(img, text, (10, 20), font, font_scale, color, thickness)
    else:
        text1 = "This disease is not included in"
        text2 = "our dataset, so the system"
        text3 = "cannot identify it yet!"
        color = (0, 0, 255)
        cv2.putText(img, text1, (15, 25), font, font_scale, color, thickness)
        cv2.putText(img, text2, (15, 40), font, font_scale, color, thickness)
        cv2.putText(img, text3, (15, 55), font, font_scale, color, thickness)

    return img

# ==========================
# GUI Show Result
# ==========================
def show_result_gui(root, img_path, prediction):
    img = cv2.imread(img_path)
    img_resized = resize_with_padding(img)
    result_img = overlay_results(img_resized, prediction)

    result_img = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)
    im_pil = Image.fromarray(result_img)
    im_pil = im_pil.resize((400, 400))

    root.title("Skin Disease Prediction Result")
    imgtk = ImageTk.PhotoImage(im_pil)

    lbl_img = Label(root, image=imgtk)
    lbl_img.image = imgtk
    lbl_img.pack(pady=10)

    def open_link():
        webbrowser.open("https://www.mayoclinic.org/search/search-results?q=Skin%20disease")

    btn_link = Button(root,
                      text="Mayo Clinic source",
                      command=open_link)
    btn_link.pack(pady=5)

# ==========================
# MAIN
# ==========================
if __name__ == "__main__":
    print("🔹 Skin Disease Detection (Transfer Learning CNN)")

    if os.path.exists(MODEL_PATH):
        model = load_model(MODEL_PATH)
        print("✅ Model loaded!")

    else:
        X, y = load_dataset("dataset")
        if X.size == 0:
            print("❌ No dataset found!")
            exit()

        X = preprocess_input(X)
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = build_model()

        datagen = ImageDataGenerator(
            rotation_range=20,
            zoom_range=0.2,
            horizontal_flip=True,
            brightness_range=[0.8, 1.2]
        )

        # Train model (no pandas needed)
        model.fit(
            datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
            validation_data=(X_val, y_val),
            epochs=EPOCHS
        )

        model.save(MODEL_PATH)
        print("✅ Model saved!")

    # GUI for selecting image
    root = Tk()
    root.withdraw()

    img_path = askopenfilename(
        title="Select Image",
        filetypes=[("Images", "*.jpg *.png *.jpeg")]
    )

    if img_path:
        img = cv2.imread(img_path)
        img_resized = resize_with_padding(img)
        img_input = preprocess_input(
            np.expand_dims(img_resized.astype(np.float32), axis=0)
        )

        prediction = model.predict(img_input)[0]

        # Save result image
        result_img = overlay_results(img_resized, prediction)
        result_img_path = os.path.join(RESULT_FOLDER, os.path.basename(img_path))
        cv2.imwrite(result_img_path, result_img)
        print(f"✅ Result image saved at: {result_img_path}")

        # Show GUI
        root.deiconify()
        show_result_gui(root, img_path, prediction)
        root.mainloop()

    print("🔹 Finished")