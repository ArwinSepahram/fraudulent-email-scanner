# Author: Arwin Sepahram 
#Date last edited: August 1

import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import re


def data_cleanser(text):
    text = text.lower()
    import re
    #text = re.sub(r"[^\w\s\$€£¥]", "", text)
    text = re.sub(r'\s+', ' ', text).strip() 
    return text

def main():


    phish_data = pd.read_csv("Dataset_5971.csv")
    mod_phish_data = phish_data.copy()

    nacount = phish_data.isna().sum(axis = 1)
    nacount2 = phish_data.isna().sum()
    #print(nacount)
    #print(nacount2)
    mod_phish_data['TEXT'] = phish_data['TEXT'].apply(data_cleanser)
    mod_phish_data['LABEL'] = mod_phish_data['LABEL'].str.lower()

    dupcheck = mod_phish_data.duplicated()
    dupcheck2 = mod_phish_data["TEXT"].duplicated()

    dup_indexes = dupcheck[dupcheck].index
    dup_indexes2 = dupcheck2[dupcheck2].index
    count = 0 

    '''for idx in dup_indexes:
        count += 1
        print(idx)

    print("recount:")
    print(count)


    print(mod_phish_data.iloc[432,1])'''

    mod_phish_data = mod_phish_data.drop_duplicates()
    updated_dupe = mod_phish_data["TEXT"].duplicated()
    updu_index = updated_dupe[updated_dupe].index

    count2 = 0
    index_list = []
    for idx in updu_index:
        count2 += 1
        index_list.append(idx)
        
    print(index_list)


    mod_phish_data.loc[mod_phish_data['EMAIL'].astype(str).str.lower() == 'yes','EMAIL' ] = 1
    mod_phish_data.loc[mod_phish_data['EMAIL'] != 1,'EMAIL'] = 0
    
    mod_phish_data.loc[mod_phish_data['URL'].astype(str).str.lower() == 'yes','URL' ] = 1
    mod_phish_data.loc[mod_phish_data['URL'] != 1,'URL'] = 0

    mod_phish_data.loc[mod_phish_data['PHONE'].astype(str).str.lower() == 'yes','PHONE' ] = 1
    mod_phish_data.loc[mod_phish_data['PHONE'] != 1,'PHONE'] = 0

    #mod_phish_data.to_csv('Updated_phish_data_punc.csv', index= False)


    print('Email',mod_phish_data['EMAIL'].sum())
    print('Phone', mod_phish_data['PHONE'].sum())
    print('URL',mod_phish_data['URL'].sum())


    













if __name__ == "__main__":
    main()