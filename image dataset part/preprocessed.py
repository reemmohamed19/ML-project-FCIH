import os
import numpy as np
from skimage.io import imread
from skimage.transform import resize
from skimage.feature import hog
from skimage.color import rgb2gray
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import warnings

#to avoid numpy & skimage 
warnings.filterwarnings("ignore")

def load_and_preprocess_images(
    data_dir="C:\\Users\\Reem\\Documents\\GAM3A\\MACHINE\\ML project final\\ml project syada\\datasets\\image\\fruits_5_classes",
    img_size=(100, 100),#size of image
    color=True,
    flatten=False,
    use_hog=False,
    hog_params=None,
    max_per_class=None,
    verbose=True
):
    
    if hog_params is None:
      #kol cell hatkon 8*8 b3daha llnormalizataion kol block=2*2 cells 
        hog_params = dict(pixels_per_cell=(8,8), cells_per_block=(2,2), feature_vector=True)

    if not os.path.exists(data_dir):
        print(f"Error: Data directory not found at {data_dir}")
        print("Please verify the path and ensure you have placed the 5 fruit classes there.")
        return np.array([]), np.array([]), []

    #bne3raf asma2 el classes w nratebhom
    class_names = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    
    if not class_names:
        print(f"Error: No subfolders (classes) found in {data_dir}. Check the directory structure.")
        return np.array([]), np.array([]), []
    
    #mhtagen 5 classess bs
    if len(class_names) > 5:
        print(f"Warning: Detected {len(class_names)} classes. Only the first 5 classes will be processed based on project requirements.")
   
        class_names = class_names[:5] 

    X_list = []
    y_list = []

    for cls in class_names:
        folder = os.path.join(data_dir, cls)
        files = sorted(os.listdir(folder))#bnekra2 esm el file ele gowa el folder lkol class
        if max_per_class is not None:#lw mhadden no.mo3ayan lkol class
            files = files[:max_per_class]
        if verbose:
            print(f"Processing class '{cls}' — {len(files)} files")
        for fname in files:#loop 3la kol image fe kol class
            path = os.path.join(folder, fname)
            try:
                img = imread(path)
                
                # Handling Color Channels (4-channel to 3-channel) and Grayscale conversion
                if color:
                    if img.ndim == 2:
                        img = np.stack([img]*3, axis=-1)
                    if img.shape[-1] == 4: 
                        img = img[..., :3]
                else:
                    if img.ndim == 3: 
                        img = rgb2gray(img)
                        
                img_resized = resize(img, img_size, anti_aliasing=True)
                img_resized = img_resized.astype(np.float32)

                # Feature Extraction (HOG)
                if use_hog:
                    if img_resized.ndim == 3:
                        # HOG for color images (channel_axis=-1)
                        fd = hog(img_resized, channel_axis=-1, **hog_params)
                    else:
                        # HOG for grayscale
                        fd = hog(img_resized, **hog_params)
                    X_list.append(fd)
                else:
                    if flatten:
                        X_list.append(img_resized.ravel())
                    else:
                        X_list.append(img_resized) 
                
                y_list.append(cls)
                
            except Exception as e:
                if verbose:
                    print(f"Skipped file (error): {path} -> {e}")
                continue

    # Convert X_list to a single numpy array
    if not use_hog and not flatten:
        shapes = [x.shape for x in X_list]
        if len(set(shapes)) == 1:
            X = np.stack(X_list, axis=0)
        else:
            X = np.array([x.ravel() for x in X_list])
    else:
        X = np.array(X_list)

    y = np.array(y_list)
    if verbose:
        print("\nFinished loading.")
        print("X.shape (Feature Matrix) =", X.shape)
        print("y.shape (Labels) =", y.shape)
        print(f"Number of classes processed: {len(class_names)}")
    return X, y, class_names

def split_and_save(X, y, class_names, out_dir="preprocessed", test_size=0.2, val_size=0.15, random_state=42, save=True):
    """ Split into train/val/test (stratified). """
    os.makedirs(out_dir, exist_ok=True)

    # First split test
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)
    # Now split temp into train and val
    val_relative = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=val_relative, stratify=y_temp, random_state=random_state)

    if save:
        np.save(os.path.join(out_dir, "X_train.npy"), X_train)
        np.save(os.path.join(out_dir, "y_train.npy"), y_train)
        np.save(os.path.join(out_dir, "X_val.npy"), X_val)
        np.save(os.path.join(out_dir, "y_val.npy"), y_val)
        np.save(os.path.join(out_dir, "X_test.npy"), X_test)
        np.save(os.path.join(out_dir, "y_test.npy"), y_test)
        np.save(os.path.join(out_dir, "class_names.npy"), np.array(class_names))
        print(f"\nSaved preprocessed arrays to '{out_dir}/'")

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)

def encode_labels(y_train, y_val, y_test):
    numeric_label = LabelEncoder()#byhawel el tasmeya l rakam
    y_all = np.concatenate([y_train, y_val, y_test])
    numeric_label.fit(y_all) 
    y_train_enc = numeric_label.transform(y_train)
    y_val_enc = numeric_label.transform(y_val)
    y_test_enc = numeric_label.transform(y_test)
    return y_train_enc, y_val_enc, y_test_enc, numeric_label

if __name__ == "__main__":

  
   
    
    IMG_SIZE = (100, 100)

    print("\n==================================================")
    print("      [INFO] Loading and Preprocessing Images...    ")
    print("==================================================\n")
    
    # 

    X, y, classes = load_and_preprocess_images(
        
        img_size=IMG_SIZE,
        color=True,
        # *استخلاص ميزات HOG* هو الأفضل لـ Logistic Regression و k-means
        use_hog=True, 
        max_per_class= None ,   #msh hnhaded sewar mo3ayana yakhodha mn kol class
        verbose=True
    )

    if X.size == 0:
        print("\n[ERROR] Data loading failed. Check your DATA_DIR path and folder structure.")
    else:
        print("\n==================================================")
        print("    [INFO] Splitting Data into Train / Val / Test   ")
        print("==================================================\n")

  
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_and_save(
            X, y, classes,
            out_dir="preprocessed",
            test_size=0.2, 
            val_size=0.15, 
            random_state=42,
            save=True
        )

        print("\n==================================================")
        print("             [INFO] Encoding Labels...              ")
        print("==================================================\n")

        y_train_enc, y_val_enc, y_test_enc, label_encoder = encode_labels(y_train, y_val, y_test)

        print("[INFO] DONE! Preprocessing complete.")
        print("-" * 35)
        print(f"Features Extracted (HOG) per image: {X_train.shape[1]} features")
        print(f"Train size (Total features): {X_train.shape}")
        print(f"Test size (Total features): {X_test.shape}")
        print(f"Total processed classes: {len(classes)}")
        print("-" * 35)
