import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import argparse
from pickle import load
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Lambda
from tensorflow.keras.utils import custom_object_scope
import tensorflow as tf
from tensorflow.keras.layers import Layer
import h5py
from keras.applications.xception import Xception, preprocess_input
from keras.preprocessing.sequence import pad_sequences


class NotEqualLayer(Layer):
    def call(self, inputs):
        return tf.not_equal(inputs[0], inputs[1])




ap = argparse.ArgumentParser()
ap.add_argument('-i', '--image', required=True, help="Image Path")
args = vars(ap.parse_args())
img_path = args['image']

def extract_features(filename, model):
        try:
            image = Image.open(filename)

        except:
            print("ERROR: Couldn't open image! Make sure the image path and extension is correct")
        image = image.resize((299,299))
        image = np.array(image)
        # for images that has 4 channels, we convert them into 3 channels
        if image.shape[2] == 4: 
            image = image[..., :3]
        image = np.expand_dims(image, axis=0)
        image = image/127.5
        image = image - 1.0
        feature = model.predict(image)
        return feature

def word_for_id(integer, tokenizer):
    for word, index in tokenizer.word_index.items():
        if index == integer:
            return word
    return None


def generate_desc(model, tokenizer, photo, max_length):
    in_text = 'start'
    for i in range(max_length):
        sequence = tokenizer.texts_to_sequences([in_text])[0]
        sequence = pad_sequences([sequence], maxlen=max_length)
        pred = model.predict([photo,sequence], verbose=0)
        pred = np.argmax(pred)
        word = word_for_id(pred, tokenizer)
        if word is None:
            break
        in_text += ' ' + word
        if word == 'end':
            break
    return in_text


#path = 'Flicker8k_Dataset/111537222_07e56d5a30.jpg'
max_length = 32
tokenizer = load(open("tokenizer.p","rb"))
#model = load_model('models/model_9.h5')
#NotEqual = Lambda(lambda inputs: tf.math.not_equal(inputs[0], inputs[1]))

#model = load_model('models/model_9.h5', custom_objects={'NotEqual': NotEqual})

model = load_model('models/model_revised.keras', custom_objects={'NotEqualLayer': NotEqualLayer})



xception_model = Xception(include_top=False, pooling="avg")

photo = extract_features(img_path, xception_model)
img = Image.open(img_path)

description = generate_desc(model, tokenizer, photo, max_length)
print("\n\n")
print(description)
plt.imshow(img)