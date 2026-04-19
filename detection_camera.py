
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras # type: ignore
from tensorflow.keras import layers # type: ignore
import cv2
import serial
import time
import shutil

img_size = (96, 96)
PERSONNES = ["Asma", "Hind", "Safae"]

COULEURS = {
    "Asma":    (0, 255, 255),  
    "Hind":    (0, 255, 0),   
    "Safae":   (0, 165, 255),  
    "Inconnu": (0, 0, 255)    
}

PORT_ARDUINO = 'COM12'
BAUD_RATE = 9600
SEUIL_CONFIANCE = 80

DOSSIER = r"C:\Users\KAKASHI\Desktop\projet ia"
DOSSIER_AUGMENTE = r"C:\Users\KAKASHI\Desktop\projet ia_augmente"

def augmenter_images():
    print("\n=== AUGMENTATION DES IMAGES ===")
    
    if os.path.exists(DOSSIER_AUGMENTE):
        shutil.rmtree(DOSSIER_AUGMENTE)
    os.makedirs(DOSSIER_AUGMENTE)
    
    total_original = 0
    total_augmente = 0
    
    for person in PERSONNES:
        source = os.path.join(DOSSIER, person)
        if not os.path.exists(source):
            print(f"[ERREUR] Dossier non trouve: {source}")
            continue
        
        dest = os.path.join(DOSSIER_AUGMENTE, person)
        os.makedirs(dest)
        
        images = [f for f in os.listdir(source) if f.endswith(('.jpg', '.png', '.jpeg'))]
        total_original += len(images)
        print(f"\n[+] {person}: {len(images)} images originales")
        
        for img_name in images:
            img_path = os.path.join(source, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue
            
            base_name = os.path.splitext(img_name)[0]
            h, w = img.shape[:2]
            
            cv2.imwrite(os.path.join(dest, f"{base_name}_original.jpg"), img)
            total_augmente += 1
            
            cv2.imwrite(os.path.join(dest, f"{base_name}_flip.jpg"), cv2.flip(img, 1))
            total_augmente += 1
            
            M = cv2.getRotationMatrix2D((w/2, h/2), 5, 1)
            cv2.imwrite(os.path.join(dest, f"{base_name}_rot5.jpg"), cv2.warpAffine(img, M, (w, h)))
            total_augmente += 1
            
            M = cv2.getRotationMatrix2D((w/2, h/2), -5, 1)
            cv2.imwrite(os.path.join(dest, f"{base_name}_rot-5.jpg"), cv2.warpAffine(img, M, (w, h)))
            total_augmente += 1
            
            cv2.imwrite(os.path.join(dest, f"{base_name}_bright.jpg"),
                        cv2.convertScaleAbs(img, alpha=1.1, beta=10))
            total_augmente += 1
            
            zoom = img[int(h*0.1):int(h*0.9), int(w*0.1):int(w*0.9)]
            cv2.imwrite(os.path.join(dest, f"{base_name}_zoom.jpg"), cv2.resize(zoom, (w, h)))
            total_augmente += 1
        
        print(f"   [OK] {person}: {len(images)} -> {len(images)*6} images")
    
    print(f"\n[OK] Total: {total_original} -> {total_augmente} images")
    return total_augmente > 0


arduino_ok = False
ser = None
try:
    ser = serial.Serial(PORT_ARDUINO, BAUD_RATE)
    time.sleep(2)
    print(f"[OK] Arduino connecte sur {PORT_ARDUINO}")
    arduino_ok = True
except:
    print("[WARNING] Arduino non connecte (mode demo)")

def load_data(dossier):
    images, labels = [], []
    for idx, person in enumerate(PERSONNES):
        path = os.path.join(dossier, person)
        if not os.path.exists(path):
            print(f"[ERREUR] Dossier non trouve: {path}")
            continue
        fichiers = [f for f in os.listdir(path) if f.endswith(('.jpg', '.png', '.jpeg'))]
        for file in fichiers:
            img = cv2.imread(os.path.join(path, file))
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, img_size)
                img = img.astype(np.float32) / 255.0
                images.append(img)
                labels.append(idx)
    return np.array(images), np.array(labels)

print("\n" + "="*50)
print("AUGMENTATION AUTOMATIQUE DES IMAGES")
print("="*50)

if not augmenter_images():
    print(f"\n[ERREUR] Verifiez le dossier: {DOSSIER}")
    exit()

print("\n=== CHARGEMENT DES IMAGES AUGMENTEES ===")
X, y = load_data(DOSSIER_AUGMENTE)

if len(X) == 0:
    print("[ERREUR] Aucune image chargee!")
    exit()

print(f"[OK] Total images chargees: {len(X)}")

indices = np.arange(len(X))
np.random.shuffle(indices)
X, y = X[indices], y[indices]

split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

print(f"[DATA] Train: {len(X_train)} | Test: {len(X_test)}")

print("\n=== CREATION DU MODELE ===")

model = keras.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(96,96,3)),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(3, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\n=== ENTRAINEMENT (40 epochs) ===")

model.fit(
    X_train, y_train,
    epochs=40,
    validation_data=(X_test, y_test),
    batch_size=32,
    verbose=1,
    callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)]
)

print("\n=== EVALUATION ===")
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"[OK] Precision: {test_acc*100:.1f}%")

for i, person in enumerate(PERSONNES):
    idx_p = np.where(y_test == i)[0]
    if len(idx_p) > 0:
        _, acc_p = model.evaluate(X_test[idx_p], y_test[idx_p], verbose=0)
        print(f"  {person}: {acc_p*100:.1f}% ({len(idx_p)} images)")

model.save("modele_visage.h5")
print("\n[SAUVEGARDE] modele_visage.h5")

print("\n=== DEMARRAGE CAMERA ===")
print("ESC pour quitter")
print("Asma=VIOLET | Hind=VERT | Safae=ORANGE | Inconnu=ROUGE")

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("[ERREUR] Camera inaccessible")
    exit()

buffer_pred = []
BUFFER_SIZE = 5
dernier_envoi = -1

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.05, 6, minSize=(80, 80))

    if len(faces) == 0:
        buffer_pred.clear()

    for (x, y, w, h) in faces:
      
        face = frame[y:y+h, x:x+w]
        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face_resized = cv2.resize(face_rgb, img_size)
        face_normalized = face_resized.astype(np.float32) / 255.0

        pred = model.predict(np.expand_dims(face_normalized, 0), verbose=0)[0]

        buffer_pred.append(pred)
        if len(buffer_pred) > BUFFER_SIZE:
            buffer_pred.pop(0)

        pred_moy = np.mean(buffer_pred, axis=0)
        classe = np.argmax(pred_moy)
        confiance = np.max(pred_moy) * 100

        if confiance > SEUIL_CONFIANCE:
            nom = PERSONNES[classe]
            couleur = COULEURS[nom]
            led = classe
        else:
            nom = "Inconnu"
            couleur = COULEURS["Inconnu"]
            led = 3

        if arduino_ok and led != dernier_envoi:
            try:
                ser.write(str(led).encode())
                dernier_envoi = led
                print(f"[ARDUINO] {led} - {nom}")
            except:
                pass

        cv2.rectangle(frame, (x, y), (x+w, y+h), couleur, 3)
        label = f"{nom} ({confiance:.0f}%)"
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(frame, (x, y - text_h - 12), (x + text_w + 10, y), couleur, -1)
        cv2.putText(frame, label, (x + 5, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # Barre de confiance sous le cadre
        barre_w = int((w - 20) * confiance / 100)
        cv2.rectangle(frame, (x+10, y+h+5), (x+w-10, y+h+20), (50, 50, 50), -1)
        cv2.rectangle(frame, (x+10, y+h+5), (x+10+barre_w, y+h+20), couleur, -1)
        cv2.rectangle(frame, (x+10, y+h+5), (x+w-10, y+h+20), (200, 200, 200), 1)

    # ====================================================
    # LEGENDE EN HAUT A GAUCHE
    # ====================================================
    legende = [("Asma", "JAUNE"), ("Hind", "VERT"), ("Safae", "ORANGE"), ("Inconnu", "ROUGE")]
    y_off = 20
    for nom_leg, couleur_txt in legende:
        col = COULEURS[nom_leg]
        cv2.rectangle(frame, (10, y_off), (30, y_off+16), col, -1)
        cv2.rectangle(frame, (10, y_off), (30, y_off+16), (255,255,255), 1)
        cv2.putText(frame, f"{nom_leg} ({couleur_txt})", (36, y_off+13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        y_off += 22

    # Instructions
    cv2.putText(frame, "ESC = Quitter", (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
    cv2.putText(frame, f"Modele: {test_acc*100:.1f}%", (frame.shape[1]-150, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    cv2.imshow("Reconnaissance Faciale - Asma(JAUNE) Hind(VERT) Safae(ORANGE)", frame)

    if cv2.waitKey(1) == 27:
        break


cap.release()
cv2.destroyAllWindows()
if arduino_ok and ser is not None and ser.is_open:
    ser.close()
    print("[ARDUINO] Deconnecte")

print(f"\n[FIN] Precision finale: {test_acc*100:.1f}%")