import os, shutil, random

# paths
img_dir = "dataset/images"
lbl_dir = "dataset/labels"

train_img = "dataset/images/train"
val_img   = "dataset/images/val"
train_lbl = "dataset/labels/train"
val_lbl   = "dataset/labels/val"

# create folders if not exist
os.makedirs(train_img, exist_ok=True)
os.makedirs(val_img, exist_ok=True)
os.makedirs(train_lbl, exist_ok=True)
os.makedirs(val_lbl, exist_ok=True)

# fetch all images
images = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

random.shuffle(images)

val_percent = 0.2
val_count = int(len(images) * val_percent)

val_files = images[:val_count]
train_files = images[val_count:]

def move_file(img_name, target_img_dir, target_lbl_dir):
    base = os.path.splitext(img_name)[0]
    lbl_file = base + ".txt"

    img_path = os.path.join(img_dir, img_name)
    lbl_path = os.path.join(lbl_dir, lbl_file)

    # If label doesn't exist → skip this image
    if not os.path.exists(lbl_path):
        print(f"[WARNING] Missing label for image: {img_name}")
        return

    shutil.move(img_path, os.path.join(target_img_dir, img_name))
    shutil.move(lbl_path, os.path.join(target_lbl_dir, lbl_file))


# move training files
for img in train_files:
    move_file(img, train_img, train_lbl)

# move validation files
for img in val_files:
    move_file(img, val_img, val_lbl)

print("\nSplit complete!")
print("Train images:", len(os.listdir(train_img)))
print("Val images:", len(os.listdir(val_img)))
