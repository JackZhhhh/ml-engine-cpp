from PIL import Image
import numpy as np

img_array = np.zeros((28, 28), dtype=np.uint8)
img_array[5, 5:20] = 255      # top bar
img_array[6:20, 18] = 255     # diagonal down
img = Image.fromarray(img_array)
img.save("models/digit.png")
print("Saved fake digit.png")