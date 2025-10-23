# Author: Arwin Sepahram 
#Date last edited: August 1


import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt



def main():
    phish_data = pd.read_csv("Updated_phish_data.csv")
    #phish_count = phish_data[phish_data["LABEL"] == 'Smishing']
    phish_count = phish_data[phish_data["LABEL"] == 'smishing']
    spam_count = phish_data[phish_data["LABEL"] == 'spam']
    #spam_count2 = phish_data[phish_data["LABEL"] == 'Spam']
    legit_count = phish_data[phish_data["LABEL"] == 'ham']
    x = len(phish_count)
    y = len(spam_count) 
    z = len(legit_count)
    
    labels = ['Smishing', 'Spam', 'Ham']
    counts = [x, y, z]


    bars = plt.bar(labels, counts, color=['red', 'orange', 'green'])

    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, height + 5, f'{height}', 
                 ha='center', va='bottom')


    plt.bar(labels, counts, color=['red', 'orange', 'green'])
    plt.title("Message Type Counts")
    plt.ylabel("Number of Messages")
    plt.xlabel("Message Type")
    plt.show()

    phish_data['LABEL'] = phish_data['LABEL'].str.capitalize()
    print(phish_data['LABEL'].value_counts(normalize = True))


if __name__ == "__main__":
    main()