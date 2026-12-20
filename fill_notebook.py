import json

cells = {
    2: """# 3
train_image_generator = ImageDataGenerator(rescale=1./255)
validation_image_generator = ImageDataGenerator(rescale=1./255)
test_image_generator = ImageDataGenerator(rescale=1./255)

train_data_gen = train_image_generator.flow_from_directory(
    batch_size=batch_size,
    directory=train_dir,
    shuffle=True,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    class_mode='binary')

val_data_gen = validation_image_generator.flow_from_directory(
    batch_size=batch_size,
    directory=validation_dir,
    shuffle=True,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    class_mode='binary')

# The test images are not in class subdirectories, so point the
# generator at the parent directory and treat 'test' as the class.
test_data_gen = test_image_generator.flow_from_directory(
    batch_size=batch_size,
    directory=os.path.dirname(test_dir),
    shuffle=False,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    class_mode=None,
    classes=['test'])
""",
    4: """# 5
train_image_generator = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest')
""",
    6: """# 7
tf.random.set_seed(42)
np.random.seed(42)

epochs = 12

model = Sequential([
    Conv2D(32, (3, 3), activation='relu',
           input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.summary()
""",
    7: """# 8
history = model.fit(
    train_data_gen,
    steps_per_epoch=total_train // batch_size,
    epochs=epochs,
    validation_data=val_data_gen,
    validation_steps=total_val // batch_size)
""",
    9: """# 10
test_images = next(test_data_gen)
probabilities = model.predict(test_images)[:, 0].tolist()
plotImages(test_images, probabilities)
""",
}

with open('fcc_cat_dog.ipynb') as f:
    nb = json.load(f)

# Extract the dataset with Python so the notebook also runs outside
# Colab, where the unzip command may not be available.
src1 = ''.join(nb['cells'][1]['source'])
src1 = src1.replace(
    '!unzip cats_and_dogs.zip',
    "import zipfile\\n"
    "with zipfile.ZipFile('cats_and_dogs.zip') as z:\\n"
    "    z.extractall('.')")
nb['cells'][1]['source'] = src1.splitlines(keepends=True)

for index, source in cells.items():
    nb['cells'][index]['source'] = source.splitlines(keepends=True)
    nb['cells'][index]['outputs'] = []
    nb['cells'][index]['execution_count'] = None

with open('fcc_cat_dog.ipynb', 'w') as f:
    json.dump(nb, f, indent=1)

print('notebook updated')
