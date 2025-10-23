# Fraud Email Scanner

Fraudulent Message Detection System (FMDS)
Classifies messages as ham, spam, or smishing using TF-IDF features and Logistic Regression. Includes data prep, training, evaluation, and a Streamlit demo app.


Libraries to download:

Pandas
Numpy 
Sklearn
Streamlit
Matplotlib
Pathlib
joblib

install with: pip install pandas numpy scikit-learn streamlit matplotlib pathlib joblib


Data set:

Please use the updated_phish_data.csv which is included. The original dataset and the code for cleaing it requires some manual manipluation in order to run properly.

If you wish to use the original dataset you can download it via https://data.mendeley.com/datasets/f45bkkt8pr/1

Make sure to download "Dataset_5971.zip". You can try to run the code through the cleaners "analyze_clean.py" and "analyze_clean2.py" but they may not work. So again, we recommand using the already cleaned data "Updated_phish_data.csv" 


Training:
In order to train the model, please make sure you have the dataset under the name "Updated_phish_data.csv". Then you can simply choose the "Baseline_FINAL.py" click the play button on your desired IDE and train it.


Demo and result:
After doing so, open your terminal and run the "baseline_final.py, stearmlit run demo_ui.py" command. 
This will run the Demo_ui.py and you can enter your desired message to check whether it is Spam,Phishing or HAM. 




