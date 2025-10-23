# Author: Arwin Sepahram 
#Date last edited: August 1

import matplotlib.pyplot as plt

classes = ["ham", "smishing", "spam"]
counts  = [4829, 567, 475]          # update if needed

plt.figure(figsize=(10, 5))         # very wide, low height
plt.barh(classes, counts)           # horizontal bars
plt.xlabel("Number of Messages")
plt.title("Class Distribution")
plt.tight_layout()
plt.show()