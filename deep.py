import tensorflow as tf
from tensorflow.keras.layers import Dense,Dropout,BatchNormalization,Conv2D,MaxPool2D,Flatten,RandomFlip,RandomRotation,RandomZoom,InputLayer
from tensorflow.keras.models import Sequential
from tensorflow.keras.callbacks import EarlyStopping,ModelCheckpoint

train_data = tf.keras.utils.image_dataset_from_directory(
    "Plant Village Dataset/Test",
    label_mode = "int",
    batch_size = None
)

test_data = tf.keras.utils.image_dataset_from_directory(
    "Plant Village Dataset/Train",
    label_mode = "int",
    batch_size = None
)
val_data = tf.keras.utils.image_dataset_from_directory(
    "Plant Village Dataset/Val",
    label_mode = "int",
    batch_size = None
)

def pre(image,label):
    image = tf.cast(image,dtype = tf.float32)
    image = tf.image.resize(image,(128,128)) / 255.0
    return image,label

def preproc(image,label):
    image,label = pre(image,label)
    image_data = image
    image_sat = tf.image.adjust_saturation(image,1.5)
    image_bri = tf.image.adjust_brightness(image,delta = 0.1)
    images = tf.stack([image_sat,image_bri,image_data])
    labels = tf.stack([label,label,label])
    return tf.data.Dataset.from_tensor_slices((images,labels))

train = train_data.flat_map(preproc).shuffle(100).batch(32,drop_remainder = True).prefetch(tf.data.AUTOTUNE)
test = test_data.flat_map(preproc).shuffle(100).batch(32,drop_remainder = True).prefetch(tf.data.AUTOTUNE)
val = val_data.flat_map(preproc).shuffle(100).batch(32,drop_remainder = True).prefetch(tf.data.AUTOTUNE)
model = Sequential([
    RandomFlip(mode = "horizontal"),
    RandomRotation(0.2),
    RandomZoom(0.2)
])

models = Sequential([
    model,
    InputLayer(input_shape = (128,128,3)),
    Conv2D(filters = 60,kernel_size = (3,3),strides = 2,padding = "valid",activation = "relu"),
    BatchNormalization(),
    MaxPool2D(2,strides = 2),
    
    Conv2D(filters = 120,kernel_size = (2,2),strides = 2,padding = "valid",activation = "relu"),
    BatchNormalization(),
    MaxPool2D(2,strides = 2),

    Conv2D(filters = 180,kernel_size = (2,2),strides = 1,padding = "valid",activation = "relu"),
    BatchNormalization(),
    MaxPool2D(2,strides = 1),

    Flatten(),

    Dense(100,activation = "relu"),
    BatchNormalization(),
    Dense(60,activation = "relu"),
    BatchNormalization(),
    Dense(29,activation = "softmax")
])

models.compile(
    optimizer = tf.keras.optimizers.Adam(learning_rate = 0.01),
    loss = "sparse_categorical_crossentropy",
    metrics = ["accuracy"]
    )

checkpoint = ModelCheckpoint(
    filepath="akash_weights.h5",
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)

models.fit(train,validation_data = val,callbacks = checkpoint,epochs = 50)

models.save("deep_data.keras")